#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark an explicit Gluon RDNA4-WMMA block-FP8 prototype.

The ordinary Triton production kernel leaves WMMA fragment distribution and
operand-layout conversion to the matmul accelerator pass.  Gluon exposes the
RDNA4 layout directly, which makes it possible to test a fixed eight-wave
128x128 CTA without changing the exact 128x128 checkpoint-scale arithmetic.

This file is benchmark-only and intentionally starts with the production
large-prefill geometry.  It does not register a vLLM operator or change model
weights.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Callable

import torch
from triton.experimental import gluon
import triton.experimental.gluon.language as ttgl

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
    select_w8a8_block_fp8_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton

BLOCK = 128
SHAPES = {
    "gate": (17408, 5120),
    "down": (5120, 8704),
    "gdn-qkvz": (8192, 5120),
    "attn-qkv": (7168, 5120),
    "out": (5120, 3072),
}


@gluon.jit
def _block_fp8_wmma_128x128(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
    N: ttgl.constexpr,
    K: ttgl.constexpr,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_bsk,
    stride_bsn,
    GROUP_SIZE_M: ttgl.constexpr,
):
    blocked: ttgl.constexpr = ttgl.BlockedLayout(
        [1, 8], [4, 8], [4, 2], [1, 0]
    )
    wmma: ttgl.constexpr = ttgl.amd.AMDWMMALayout(
        version=2,
        transposed=True,
        warps_per_cta=[4, 2],
        instr_shape=[16, 16, 16],
    )
    slice_m_blocked: ttgl.constexpr = ttgl.SliceLayout(1, blocked)
    slice_n_blocked: ttgl.constexpr = ttgl.SliceLayout(0, blocked)
    slice_m_wmma: ttgl.constexpr = ttgl.SliceLayout(1, wmma)

    pid = ttgl.program_id(0)
    num_pid_m = ttgl.cdiv(M, 128)
    num_pid_n = ttgl.cdiv(N, 128)
    num_pid_group = GROUP_SIZE_M * num_pid_n
    group = pid // num_pid_group
    first_m = group * GROUP_SIZE_M
    group_m = min(num_pid_m - first_m, GROUP_SIZE_M)
    pid_m = first_m + pid % group_m
    pid_n = (pid % num_pid_group) // group_m

    offs_m = pid_m * 128 + ttgl.arange(0, 128, layout=slice_m_blocked)
    offs_n = pid_n * 128 + ttgl.arange(0, 128, layout=slice_n_blocked)
    offs_ka = ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, blocked))
    offs_kb = ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, blocked))
    a_offsets = offs_m[:, None] * stride_am + offs_ka[None, :] * stride_ak
    b_offsets = offs_kb[:, None] * stride_bk + offs_n[None, :] * stride_bn

    accumulator = ttgl.zeros((128, 128), ttgl.float32, layout=wmma)
    for block_k in range(0, K // 128):
        a = ttgl.load(a_ptr + a_offsets)
        b = ttgl.load(b_ptr + b_offsets)
        a = ttgl.convert_layout(a, ttgl.DotOperandLayout(0, wmma, 8))
        b = ttgl.convert_layout(b, ttgl.DotOperandLayout(1, wmma, 8))
        dot = ttgl.zeros((128, 128), ttgl.float32, layout=wmma)
        dot = ttgl.amd.rdna4.wmma(a, b, dot)

        a_scale = ttgl.load(as_ptr + offs_m * stride_asm + block_k * stride_ask)
        a_scale = ttgl.convert_layout(a_scale, slice_m_wmma)
        b_scale = ttgl.load(
            bs_ptr
            + (pid_n * 128 // 128) * stride_bsn
            + block_k * stride_bsk
        )
        accumulator += dot * (a_scale * b_scale)[:, None]
        a_offsets += 128 * stride_ak
        b_offsets += 128 * stride_bk

    out_m = pid_m * 128 + ttgl.arange(0, 128, layout=ttgl.SliceLayout(1, wmma))
    out_n = pid_n * 128 + ttgl.arange(0, 128, layout=ttgl.SliceLayout(0, wmma))
    out = c_ptr + out_m[:, None] * stride_cm + out_n[None, :] * stride_cn
    ttgl.store(out, accumulator.to(c_ptr.dtype.element_ty))


def _config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(select_w8a8_block_fp8_config(configs, m))


def _production(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_M"])
        * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
    )
    scalar_b = (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= BLOCK
        and BLOCK % config["BLOCK_SIZE_N"] == 0
    )
    return _w8a8_triton_block_scaled_mm[grid](
        a,
        b,
        output,
        a_scale,
        b_scale,
        m,
        n,
        k,
        BLOCK,
        BLOCK,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        output.stride(0),
        output.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        EVEN_M=True,
        EVEN_N=True,
        EVEN_K=True,
        CONTIGUOUS_FAST_PATH=True,
        SCALAR_B_SCALE=scalar_b,
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )


def _candidate(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    group_size_m: int,
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    grid = (triton.cdiv(m, 128) * triton.cdiv(n, 128),)
    return _block_fp8_wmma_128x128[grid](
        a,
        b,
        output,
        a_scale,
        b_scale,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        output.stride(0),
        output.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        GROUP_SIZE_M=group_size_m,
        num_warps=8,
        num_stages=1,
    )


def _once(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _resources(compiled: Any) -> dict[str, Any]:
    asm = compiled.asm.get("amdgcn", "")
    find = lambda pattern: (
        int(match.group(1)) if (match := re.search(pattern, asm)) else None
    )
    return {
        "vgpr": find(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": find(r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds": find(r"\.amdhsa_group_segment_fixed_size (\d+)"),
        "wmma": len(re.findall(r"\bv_wmma_", asm)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=4608)
    parser.add_argument("--shape", choices=SHAPES, default="gate")
    parser.add_argument("--group-size-m", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx1201" not in arch:
        raise RuntimeError(f"requires gfx1201, got {arch!r}")
    n, k = SHAPES[args.shape]
    if args.m % 128 or n % 128 or k % 128:
        raise RuntimeError("initial Gluon prototype requires M/N/K multiples of 128")
    config = _config(n, k, args.m)
    fp8 = current_platform.fp8_dtype()
    a = torch.randint(-8, 9, (args.m, k), device="cuda", dtype=torch.int8).to(fp8)
    b = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8).to(fp8)
    a_scale = torch.empty((args.m, k // 128), device="cuda").uniform_(0.005, 0.02)
    b_scale = torch.empty((n // 128, k // 128), device="cuda").uniform_(0.005, 0.02)
    baseline_out = torch.empty((args.m, n), device="cuda", dtype=torch.bfloat16)
    candidate_out = torch.empty_like(baseline_out)
    baseline = lambda: _production(a, b, a_scale, b_scale, baseline_out, config)
    candidate = lambda: _candidate(a, b, a_scale, b_scale, candidate_out, args.group_size_m)
    baseline_compiled = baseline()
    candidate_compiled = candidate()
    torch.cuda.synchronize()
    diff = (candidate_out.float() - baseline_out.float()).abs()
    for _ in range(5):
        baseline()
        candidate()
    torch.cuda.synchronize()
    baseline_raw = []
    candidate_raw = []
    for repeat in range(args.repeats):
        if repeat % 2:
            candidate_raw.append(_once(candidate, args.iterations))
            baseline_raw.append(_once(baseline, args.iterations))
        else:
            baseline_raw.append(_once(baseline, args.iterations))
            candidate_raw.append(_once(candidate, args.iterations))
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    flops = 2.0 * args.m * n * k
    result = {
        "arch": arch,
        "shape": args.shape,
        "M": args.m,
        "N": n,
        "K": k,
        "production_config": config,
        "correctness": {
            "max_abs": diff.max().item(),
            "mean_abs": diff.mean().item(),
            "exact": bool(torch.equal(candidate_out, baseline_out)),
            "allclose": bool(torch.allclose(candidate_out.float(), baseline_out.float(), rtol=0.03, atol=2e-3)),
        },
        "production_resources": _resources(baseline_compiled),
        "candidate_resources": _resources(candidate_compiled),
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "speedup": baseline_ms / candidate_ms,
        "baseline_tflops": flops / (baseline_ms * 1e9),
        "candidate_tflops": flops / (candidate_ms * 1e9),
    }
    print(json.dumps(result, indent=2))
    if args.json_output:
        args.json_output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
