#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Benchmark sub-tiling one exact 128-wide block-FP8 scale group.

The production kernel loads a complete BK=128 operand pair before each dot.
This benchmark instead forms the same unscaled 128-wide partial product from
two BK=64 dots, then applies the activation/weight block scale exactly once.
It therefore preserves the checkpoint's 1x128/128x128 quantization semantics;
unlike a generic BK=64 kernel it does not perform two output-fragment scale
operations per quantization group.

This is benchmark-only.  A candidate must pass full-output comparison and an
alternating paired >=3% speedup before it can be considered for production.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Callable

import torch

from benchmark_gfx1201_block_fp8_low_risk import (
    BLOCK,
    SHAPE_COUNTS,
    _full_correctness,
    _launch as _production_launch,
    _make_fp8,
    _paired_time,
    _production_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _w8a8_block_fp8_grouped_k64(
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
    GROUP_SIZE_M: tl.constexpr,
):
    GROUP_K: tl.constexpr = 128
    SUB_K: tl.constexpr = 64

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    programs_per_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // programs_per_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_m)
    pid_n = (pid % programs_per_group) // group_m

    offs_m = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, SUB_K)
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    as_ptrs = As + offs_m * stride_As_m
    # All production prefill configs use BN=128, exactly one weight-scale
    # group, so the scale remains scalar for the whole output tile.
    bs_ptr = Bs + pid_n * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), tl.float32)
    for k_group in range(0, K // GROUP_K):
        a0 = tl.load(a_ptrs)
        b0 = tl.load(b_ptrs)
        group_dot = tl.dot(a0, b0)

        a1 = tl.load(a_ptrs + SUB_K * stride_ak)
        b1 = tl.load(b_ptrs + SUB_K * stride_bk)
        group_dot = tl.dot(a1, b1, acc=group_dot)

        a_scale = tl.load(as_ptrs + k_group * stride_As_k).to(tl.float32)
        b_scale = tl.load(bs_ptr + k_group * stride_Bs_k).to(tl.float32)
        accumulator += group_dot * (a_scale * b_scale)[:, None]

        a_ptrs += GROUP_K * stride_ak
        b_ptrs += GROUP_K * stride_bk

    c_ptrs = (
        C
        + offs_m[:, None] * stride_cm
        + offs_n[None, :] * stride_cn
    )
    tl.store(c_ptrs, accumulator.to(tl.bfloat16))


def _launch_grouped_k64(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    if config["BLOCK_SIZE_N"] != BLOCK:
        raise ValueError("grouped-K prototype requires BLOCK_SIZE_N=128")

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(m, meta["BLOCK_SIZE_M"])
            * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
        )

    launch_config = dict(config)
    launch_config.pop("BLOCK_SIZE_K", None)
    return _w8a8_block_fp8_grouped_k64[grid](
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
        **launch_config,
    )


def _resources(compiled: Any) -> dict[str, Any]:
    asm = compiled.asm.get("amdgcn", "")

    def value(pattern: str) -> int | None:
        match = re.search(pattern, asm)
        return int(match.group(1)) if match else None

    return {
        "vgpr": value(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": value(r"\.amdhsa_next_free_sgpr (\d+)"),
        "scratch_bytes": value(r"\.amdhsa_private_segment_fixed_size (\d+)"),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
    }


def _iterations(m: int) -> int:
    return 8 if m <= 512 else 3


def _run_point(m: int, n: int, k: int, count: int) -> dict[str, Any]:
    fp8_dtype = current_platform.fp8_dtype()
    a = _make_fp8((m, k), fp8_dtype)
    b = _make_fp8((n, k), fp8_dtype)
    a_scale = torch.empty((m, k // BLOCK), device="cuda").uniform_(0.005, 0.02)
    b_scale = (
        torch.empty((n // BLOCK, k // BLOCK), device="cuda")
        .uniform_(0.005, 0.02)
        .to(torch.bfloat16)
    )
    production_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    candidate_output = torch.empty_like(production_output)
    config = _production_config(n, k, m)
    production: Callable[[], Any] = lambda: _production_launch(
        a,
        b,
        a_scale,
        b_scale,
        production_output,
        config,
        False,
    )
    candidate: Callable[[], Any] = lambda: _launch_grouped_k64(
        a, b, a_scale, b_scale, candidate_output, config
    )

    production_compiled = production()
    candidate_compiled = candidate()
    torch.cuda.synchronize()
    correctness = _full_correctness(candidate_output, production_output)
    timing = _paired_time(production, candidate, _iterations(m), 21)
    flops = 2.0 * m * n * k
    result = {
        "M": m,
        "N": n,
        "K": k,
        "count": count,
        "config": config,
        "correctness": correctness,
        "production_resources": _resources(production_compiled),
        "candidate_resources": _resources(candidate_compiled),
        "timing": timing,
        "production_tflops": flops / (timing["baseline_median_ms"] * 1e9),
        "candidate_tflops": flops / (timing["candidate_median_ms"] * 1e9),
        "accepted": correctness["allclose"] and timing["speedup"] >= 1.03,
    }
    print(
        f"M={m} N={n} K={k} speedup={timing['speedup']:.4f} "
        f"candidate={result['candidate_tflops']:.2f} TFLOP/s "
        f"vgpr={result['candidate_resources']['vgpr']} "
        f"scratch={result['candidate_resources']['scratch_bytes']} "
        f"correct={correctness['allclose']}"
    )
    del a, b, a_scale, b_scale, production_output, candidate_output
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", nargs="+", type=int, default=[4608, 8192])
    parser.add_argument(
        "--shape", nargs=2, type=int, action="append", metavar=("N", "K")
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(args.device_index)
    if "gfx1201" not in torch.cuda.get_device_properties(args.device_index).gcnArchName:
        raise RuntimeError("requires gfx1201")
    torch.manual_seed(args.seed)
    shapes = (
        [(tuple(shape), SHAPE_COUNTS.get(tuple(shape), 1)) for shape in args.shape]
        if args.shape
        else list(SHAPE_COUNTS.items())
    )
    results = [
        _run_point(m, n, k, count)
        for m in args.m
        for (n, k), count in shapes
    ]
    report = {"results": results}
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
