#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Probe Triton's scale-less ``dot_scaled`` lowering on gfx1201.

The production kernel applies arbitrary FP32/BF16 checkpoint scales after
each exact 128-element K block.  Those scales cannot be represented by the
E8M0 microscale input accepted by ``tl.dot_scaled``.  This benchmark therefore
passes no microscale operands and changes only the FP8 dot lowering; the exact
128x128 scale arithmetic stays identical to production.

This is deliberately benchmark-only.  A candidate must be bitwise-equivalent
to the production output and clear the usual repeated 3% gate before it can be
considered for runtime dispatch.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
    select_w8a8_block_fp8_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

BLOCK = 128
SHAPES = {
    "gate": (17408, 5120),
    "down": (5120, 8704),
    "gdn-qkvz": (8192, 5120),
    "attn-qkv": (7168, 5120),
    "out": (5120, 3072),
}


@triton.jit
def _block_fp8_dot_scaled_probe(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_As_m: tl.constexpr,
    stride_As_k: tl.constexpr,
    stride_Bs_k: tl.constexpr,
    stride_Bs_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    as_ptrs = As + offs_m * stride_As_m
    bs_group = (pid_n * BLOCK_SIZE_N) // 128
    bs_ptr = Bs + bs_group * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
    for block_k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        # With both microscale operands absent, this has exactly the same
        # mathematical input as tl.dot(a, b).  It probes only whether RDNA4's
        # alternative scaled-WMMA compiler path schedules the dot differently.
        dot = tl.dot_scaled(a, None, "e4m3", b, None, "e4m3")
        scale_k = (block_k * BLOCK_SIZE_K) // 128
        a_scale = tl.load(as_ptrs + scale_k * stride_As_k)
        b_scale = tl.load(bs_ptr + scale_k * stride_Bs_k)
        accumulator += dot * (a_scale * b_scale)[:, None]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    out_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    out_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    out = C + out_m[:, None] * stride_cm + out_n[None, :] * stride_cn
    tl.store(out, accumulator.to(tl.bfloat16))


def _config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(select_w8a8_block_fp8_config(configs, m))


def _production_launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_M"])
        * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
    )
    scalar_b_scale = (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= BLOCK
        and BLOCK % config["BLOCK_SIZE_N"] == 0
    )
    return _w8a8_triton_block_scaled_mm[grid](
        a,
        b,
        out,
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
        out.stride(0),
        out.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        EVEN_M=True,
        EVEN_N=True,
        EVEN_K=True,
        CONTIGUOUS_FAST_PATH=True,
        SCALAR_B_SCALE=scalar_b_scale,
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )


def _candidate_launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    if config["BLOCK_SIZE_N"] > BLOCK or BLOCK % config["BLOCK_SIZE_N"]:
        raise RuntimeError("probe requires a tile contained in one N scale block")
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_M"])
        * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
    )
    compiler = {
        key: config[key]
        for key in (
            "num_warps",
            "num_stages",
            "waves_per_eu",
            "matrix_instr_nonkdim",
            "kpack",
            "num_ctas",
        )
        if key in config
    }
    return _block_fp8_dot_scaled_probe[grid](
        a,
        b,
        out,
        a_scale,
        b_scale,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        out.stride(0),
        out.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        **compiler,
    )


def _time(fn: Callable[[], Any], iterations: int, repeats: int) -> list[float]:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return samples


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
        "scaled_wmma": len(re.findall(r"\bv_wmma_scale_", asm)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", type=int, default=4608)
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=["gate", "down"])
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    arch = torch.cuda.get_device_properties(0).gcnArchName
    if "gfx1201" not in arch:
        raise RuntimeError(f"requires gfx1201, got {arch!r}")
    fp8_dtype = current_platform.fp8_dtype()
    results = []
    for name in args.shapes:
        n, k = SHAPES[name]
        config = _config(n, k, args.m)
        a = torch.randint(-8, 9, (args.m, k), device="cuda", dtype=torch.int8).to(fp8_dtype)
        b = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8).to(fp8_dtype)
        a_scale = torch.empty((args.m, k // BLOCK), device="cuda").uniform_(0.005, 0.02)
        b_scale = torch.empty((n // BLOCK, k // BLOCK), device="cuda").uniform_(0.005, 0.02)
        baseline_out = torch.empty((args.m, n), device="cuda", dtype=torch.bfloat16)
        candidate_out = torch.empty_like(baseline_out)
        baseline = lambda: _production_launch(a, b, a_scale, b_scale, baseline_out, config)
        candidate = lambda: _candidate_launch(a, b, a_scale, b_scale, candidate_out, config)
        baseline_compiled = baseline()
        candidate_compiled = candidate()
        torch.cuda.synchronize()
        diff = (baseline_out.float() - candidate_out.float()).abs()

        baseline_samples = []
        candidate_samples = []
        for repeat in range(args.repeats):
            first, second = (baseline, candidate) if repeat % 2 == 0 else (candidate, baseline)
            first_sample = _time(first, args.iterations, 1)[0]
            second_sample = _time(second, args.iterations, 1)[0]
            if repeat % 2 == 0:
                baseline_samples.append(first_sample)
                candidate_samples.append(second_sample)
            else:
                candidate_samples.append(first_sample)
                baseline_samples.append(second_sample)
        baseline_ms = statistics.median(baseline_samples)
        candidate_ms = statistics.median(candidate_samples)
        flops = 2.0 * args.m * n * k
        row = {
            "shape": name,
            "M": args.m,
            "N": n,
            "K": k,
            "config": config,
            "correctness": {
                "max_abs": diff.max().item(),
                "mean_abs": diff.mean().item(),
                "exact": bool(torch.equal(baseline_out, candidate_out)),
                "allclose": bool(torch.allclose(baseline_out.float(), candidate_out.float(), rtol=0.03, atol=2e-3)),
            },
            "production_resources": _resources(baseline_compiled),
            "candidate_resources": _resources(candidate_compiled),
            "baseline_raw_ms": baseline_samples,
            "candidate_raw_ms": candidate_samples,
            "baseline_ms": baseline_ms,
            "candidate_ms": candidate_ms,
            "speedup": baseline_ms / candidate_ms,
            "baseline_tflops": flops / (baseline_ms * 1e9),
            "candidate_tflops": flops / (candidate_ms * 1e9),
        }
        results.append(row)
        print(json.dumps(row, indent=2))

    payload = {"arch": arch, "results": results}
    if args.json_output:
        args.json_output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
