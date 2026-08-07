#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark an explicit ``tl.range`` pipeline for gfx1201 block FP8.

This is a benchmark-only copy of the production Triton kernel.  It changes
only the K-loop iterator: the candidate uses an explicit two-stage
``tl.range`` and independently controls accumulator multi-buffering and LICM.
Disabling LICM is worth screening on RDNA4 because an aggressively hoisted
scale/pointer expression can lengthen VGPR live ranges across the complete K
loop.  No runtime dispatch or production source is modified by this
experiment.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from benchmark_gfx1201_block_fp8_low_risk import (
    BLOCK,
    _full_correctness,
    _launch as _production_launch,
    _make_fp8,
    _paired_time,
    _production_config,
    _resources,
    _stress_scale_correctness,
    _time,
    _uses_scalar_b_scale,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _w8a8_triton_block_scaled_mm_tl_range(
    A,
    B,
    C,
    As,
    Bs,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    group_n: tl.constexpr,
    group_k: tl.constexpr,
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
    EVEN_M: tl.constexpr,
    EVEN_N: tl.constexpr,
    EVEN_K: tl.constexpr,
    CONTIGUOUS_FAST_PATH: tl.constexpr,
    SCALAR_B_SCALE: tl.constexpr,
    OPAQUE_COMBINED_SCALE: tl.constexpr,
    LOOP_NUM_STAGES: tl.constexpr,
    DISALLOW_ACC_MULTI_BUFFER: tl.constexpr,
    DISABLE_LICM: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    if CONTIGUOUS_FAST_PATH:
        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    else:
        offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
        offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn

    As_ptrs = As + offs_am * stride_As_m
    if SCALAR_B_SCALE:
        offs_bsn = (pid_n * BLOCK_SIZE_N) // group_n
    else:
        offs_bsn = offs_bn // group_n
    Bs_ptrs = Bs + offs_bsn * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in tl.range(
        0,
        tl.cdiv(K, BLOCK_SIZE_K),
        num_stages=LOOP_NUM_STAGES,
        disallow_acc_multi_buffer=DISALLOW_ACC_MULTI_BUFFER,
        disable_licm=DISABLE_LICM,
    ):
        if CONTIGUOUS_FAST_PATH:
            if EVEN_M and EVEN_K:
                a = tl.load(a_ptrs)
            else:
                a_mask = (offs_am[:, None] < M) & (
                    offs_k[None, :] < K - k * BLOCK_SIZE_K
                )
                a = tl.load(a_ptrs, mask=a_mask, other=0.0)
            if EVEN_N and EVEN_K:
                b = tl.load(b_ptrs)
            else:
                b_mask = (offs_bn[None, :] < N) & (
                    offs_k[:, None] < K - k * BLOCK_SIZE_K
                )
                b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        else:
            a = tl.load(
                a_ptrs,
                mask=offs_k[None, :] < K - k * BLOCK_SIZE_K,
                other=0.0,
            )
            b = tl.load(
                b_ptrs,
                mask=offs_k[:, None] < K - k * BLOCK_SIZE_K,
                other=0.0,
            )

        offs_ks = (k * BLOCK_SIZE_K) // group_k
        if CONTIGUOUS_FAST_PATH:
            if EVEN_M:
                a_s = tl.load(As_ptrs + offs_ks * stride_As_k)
            else:
                a_s = tl.load(
                    As_ptrs + offs_ks * stride_As_k,
                    mask=offs_am < M,
                    other=0.0,
                )
            if SCALAR_B_SCALE or EVEN_N:
                b_s = tl.load(Bs_ptrs + offs_ks * stride_Bs_k)
            else:
                b_s = tl.load(
                    Bs_ptrs + offs_ks * stride_Bs_k,
                    mask=offs_bn < N,
                    other=0.0,
                )
        else:
            a_s = tl.load(As_ptrs + offs_ks * stride_As_k)
            b_s = tl.load(Bs_ptrs + offs_ks * stride_Bs_k)

        if SCALAR_B_SCALE:
            dot = tl.dot(a, b)
            if OPAQUE_COMBINED_SCALE:
                row_scale = tl.inline_asm_elementwise(
                    asm="v_mul_f32_e32 $0, $1, $2",
                    constraints="=v,v,v",
                    args=[a_s.to(tl.float32), b_s.to(tl.float32)],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
            else:
                row_scale = a_s * b_s
            accumulator += dot * row_scale[:, None]
        else:
            accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if C.dtype.element_ty == tl.bfloat16:
        c = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        c = accumulator.to(tl.float16)
    else:
        c = accumulator.to(tl.float32)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
    c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
    tl.store(c_ptrs, c, mask=c_mask)


def _candidate_launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
    loop_num_stages: int,
    disallow_acc_multi_buffer: bool,
    disable_licm: bool,
) -> Any:
    m, k = a.shape
    n = b.shape[0]

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(m, meta["BLOCK_SIZE_M"])
            * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
        )

    return _w8a8_triton_block_scaled_mm_tl_range[grid](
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
        EVEN_M=m % config["BLOCK_SIZE_M"] == 0,
        EVEN_N=n % config["BLOCK_SIZE_N"] == 0,
        EVEN_K=k % config["BLOCK_SIZE_K"] == 0,
        CONTIGUOUS_FAST_PATH=True,
        SCALAR_B_SCALE=_uses_scalar_b_scale(config),
        OPAQUE_COMBINED_SCALE=False,
        LOOP_NUM_STAGES=loop_num_stages,
        DISALLOW_ACC_MULTI_BUFFER=disallow_acc_multi_buffer,
        DISABLE_LICM=disable_licm,
        **config,
    )


def _run_point(
    m: int,
    n: int,
    k: int,
    args: argparse.Namespace,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    a = _make_fp8((m, k), fp8_dtype)
    b = _make_fp8((n, k), fp8_dtype)
    a_scale = torch.empty((m, k // BLOCK), device="cuda").uniform_(0.005, 0.02)
    b_scale = (
        torch.empty((n // BLOCK, k // BLOCK), device="cuda")
        .uniform_(0.005, 0.02)
        .to(torch.bfloat16)
    )
    baseline_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    candidate_output = torch.empty_like(baseline_output)
    config = _production_config(n, k, m)
    baseline: Callable[[], Any] = lambda: _production_launch(
        a, b, a_scale, b_scale, baseline_output, config, False
    )
    baseline_compiled = baseline()
    torch.accelerator.synchronize()
    iterations = args.iterations
    baseline_before = _time(baseline, iterations, args.screen_repeats, warmup=5)
    rows = []
    for loop_num_stages in (1, 2):
        for disallow in (False, True):
            for disable_licm in (False, True):
                candidate: Callable[[], Any] = (
                    lambda loop_num_stages=loop_num_stages,
                    disallow=disallow,
                    disable_licm=disable_licm: _candidate_launch(
                        a,
                        b,
                        a_scale,
                        b_scale,
                        candidate_output,
                        config,
                        loop_num_stages,
                        disallow,
                        disable_licm,
                    )
                )
                entry: dict[str, Any] = {
                    "loop_num_stages": loop_num_stages,
                    "disallow_acc_multi_buffer": disallow,
                    "disable_licm": disable_licm,
                }
                try:
                    compiled = candidate()
                    torch.accelerator.synchronize()
                    baseline()
                    candidate()
                    torch.accelerator.synchronize()
                    entry["full_correctness"] = _full_correctness(
                        candidate_output, baseline_output
                    )
                    entry["resources"] = _resources(compiled)
                    entry["screen"] = _time(
                        candidate, iterations, args.screen_repeats, warmup=3
                    )
                except Exception as exc:
                    entry["rejected"] = f"{type(exc).__name__}: {exc}"
                rows.append(entry)
    baseline_after = _time(baseline, iterations, args.screen_repeats, warmup=1)
    baseline_reference = statistics.median(
        (baseline_before["median_ms"], baseline_after["median_ms"])
    )

    for entry in rows:
        if "screen" not in entry or not entry["full_correctness"]["allclose"]:
            continue
        entry["screen_speedup"] = baseline_reference / entry["screen"]["median_ms"]
        # Correctness is cheap relative to compiling these very large shapes;
        # retain special-value evidence even when a candidate misses the
        # performance gate and therefore does not receive a long ABBA run.
        loop_num_stages = entry["loop_num_stages"]
        disallow = entry["disallow_acc_multi_buffer"]
        disable_licm = entry["disable_licm"]
        candidate = (
            lambda loop_num_stages=loop_num_stages,
            disallow=disallow,
            disable_licm=disable_licm: _candidate_launch(
                a,
                b,
                a_scale,
                b_scale,
                candidate_output,
                config,
                loop_num_stages,
                disallow,
                disable_licm,
            )
        )
        entry["stress_correctness"] = _stress_scale_correctness(
            baseline,
            candidate,
            a_scale,
            b_scale,
            baseline_output,
            candidate_output,
        )
        if not all(row["allclose"] for row in entry["stress_correctness"].values()):
            entry["rejected"] = "scale-stress correctness"
            continue
        if entry["screen_speedup"] < args.screen_speedup:
            continue
        entry["paired"] = _paired_time(
            baseline, candidate, iterations, args.verify_repeats
        )
        entry["accepted"] = entry["paired"]["speedup"] >= args.min_speedup

    best = max(
        (entry for entry in rows if "paired" in entry),
        key=lambda entry: entry["paired"]["speedup"],
        default=None,
    )
    flops = 2.0 * m * n * k
    result = {
        "M": m,
        "N": n,
        "K": k,
        "production_config": config,
        "production_resources": _resources(baseline_compiled),
        "baseline_before": baseline_before,
        "baseline_after": baseline_after,
        "baseline_reference_ms": baseline_reference,
        "baseline_tflops": flops / (baseline_reference * 1e9),
        "candidates": rows,
    }
    best_speedup = best["paired"]["speedup"] if best else 1.0
    print(
        f"M={m} N={n} K={k} baseline={result['baseline_tflops']:.2f} "
        f"TFLOP/s best={best_speedup:.4f}x"
    )
    del a, b, a_scale, b_scale, baseline_output, candidate_output
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m", nargs="+", type=int, default=[4608, 8192])
    parser.add_argument(
        "--shape", nargs=2, type=int, action="append", metavar=("N", "K")
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--screen-repeats", type=int, default=7)
    parser.add_argument("--verify-repeats", type=int, default=31)
    parser.add_argument("--screen-speedup", type=float, default=1.015)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--seed", type=int, default=2026072103)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    shapes = (
        [tuple(shape) for shape in args.shape]
        if args.shape
        else [(17408, 5120), (5120, 8704), (5120, 3072)]
    )
    torch.cuda.set_device(args.device_index)
    props = torch.cuda.get_device_properties(args.device_index)
    if "gfx1201" not in getattr(props, "gcnArchName", ""):
        raise RuntimeError(f"requires gfx1201, got {props.gcnArchName}")
    fp8_dtype = current_platform.fp8_dtype()
    if fp8_dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"requires E4M3FN, got {fp8_dtype}")
    torch.manual_seed(args.seed)
    results = [
        _run_point(m, n, k, args, fp8_dtype)
        for n, k in shapes
        for m in sorted(set(args.m))
    ]
    report = {"args": {**vars(args), "json_output": str(args.json_output)}, "results": results}
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
