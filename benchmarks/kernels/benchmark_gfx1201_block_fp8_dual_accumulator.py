#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark a dual-accumulator block-FP8 K-pair unroll on gfx1201.

This is a benchmark-only prototype.  It does not change the production kernel
or the R9700 tuning table.  For every pair of 128-wide K blocks, the candidate
accumulates the even and odd block into two independent FP32 fragments and
adds the fragments once after the K loop.  The intent is to split the loop-
carried accumulator dependency chain without changing block-FP8 semantics.

The experiment deliberately uses the Qwen3.6 checkpoint's exact scale types
and layout:

* one FP32 activation scale per row and 128-wide K block;
* one BF16 weight scale per 128x128 (N, K) block;
* an independent scale product for every 128-wide K block.

Each geometry also runs a single-accumulator K-pair-unrolled control kernel.
Alternating paired timings therefore report both ``dual / single`` (the effect
of the dependency-chain split) and ``dual / production`` (the deployable
effect).  Sampled output is checked against the production Triton kernel before
any candidate is timed.

The default run covers M=4608 and all five Qwen3.6-27B TP2 linear shapes with
BM64/BN128 at 4 and 8 warps, plus BM128/BN128 at 8 warps.  A candidate should
not be integrated unless correctness passes, there is no scratch spill, and
the alternating paired median is at least 3% faster on every important shape.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

BLOCK = 128
SHAPE_COUNTS = {
    (17408, 5120): 64,
    (5120, 8704): 64,
    (8192, 5120): 48,
    (7168, 5120): 16,
    (5120, 3072): 64,
}
GEOMETRIES = {
    "bm64_bn128_w4": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "num_warps": 4,
    },
    "bm64_bn128_w8": {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 128,
        "num_warps": 8,
    },
    "bm128_bn128_w8": {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "num_warps": 8,
    },
}


@triton.jit
def _gfx1201_block_fp8_kpair_kernel(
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
    DUAL_ACCUMULATOR: tl.constexpr,
):
    BLOCK_SIZE_K: tl.constexpr = 128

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
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    as_ptrs = As + offs_m * stride_As_m

    # BN is exactly the checkpoint's 128-column scale group.  Loading one BF16
    # scalar per K block avoids materializing a repeated weight-scale vector.
    bs_ptr = Bs + pid_n * stride_Bs_n

    accumulator_even = tl.zeros(
        (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32
    )
    if DUAL_ACCUMULATOR:
        accumulator_odd = tl.zeros(
            (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32
        )

    # All target K dimensions contain an even number of exact 128-wide scale
    # blocks.  Both control and candidate use the same explicit K-pair unroll;
    # only the destination accumulator differs.
    for k_pair in range(0, K // (2 * BLOCK_SIZE_K)):
        k_even = 2 * k_pair
        k_odd = k_even + 1

        a_even = tl.load(a_ptrs)
        b_even = tl.load(b_ptrs)
        a_scale_even = tl.load(
            as_ptrs + k_even * stride_As_k
        ).to(tl.float32)
        b_scale_even = tl.load(
            bs_ptr + k_even * stride_Bs_k
        ).to(tl.float32)
        row_scale_even = tl.inline_asm_elementwise(
            asm="v_mul_f32_e32 $0, $1, $2",
            constraints="=v,v,v",
            args=[a_scale_even, b_scale_even],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        dot_even = tl.dot(a_even, b_even)
        accumulator_even += dot_even * row_scale_even[:, None]

        a_odd_ptrs = a_ptrs + BLOCK_SIZE_K * stride_ak
        b_odd_ptrs = b_ptrs + BLOCK_SIZE_K * stride_bk
        a_odd = tl.load(a_odd_ptrs)
        b_odd = tl.load(b_odd_ptrs)
        a_scale_odd = tl.load(
            as_ptrs + k_odd * stride_As_k
        ).to(tl.float32)
        b_scale_odd = tl.load(
            bs_ptr + k_odd * stride_Bs_k
        ).to(tl.float32)
        row_scale_odd = tl.inline_asm_elementwise(
            asm="v_mul_f32_e32 $0, $1, $2",
            constraints="=v,v,v",
            args=[a_scale_odd, b_scale_odd],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        dot_odd = tl.dot(a_odd, b_odd)
        if DUAL_ACCUMULATOR:
            accumulator_odd += dot_odd * row_scale_odd[:, None]
        else:
            accumulator_even += dot_odd * row_scale_odd[:, None]

        a_ptrs += 2 * BLOCK_SIZE_K * stride_ak
        b_ptrs += 2 * BLOCK_SIZE_K * stride_bk

    if DUAL_ACCUMULATOR:
        accumulator = accumulator_even + accumulator_odd
    else:
        accumulator = accumulator_even

    c_ptrs = (
        C
        + offs_m[:, None] * stride_cm
        + offs_n[None, :] * stride_cn
    )
    tl.store(c_ptrs, accumulator.to(tl.bfloat16))


def _production_config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(configs[min(configs, key=lambda anchor: abs(anchor - m))])


def _production_scalar(config: dict[str, Any]) -> bool:
    return (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= BLOCK
        and BLOCK % config["BLOCK_SIZE_N"] == 0
    )


def _launch_production(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(m, meta["BLOCK_SIZE_M"])
            * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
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
        EVEN_M=m % config["BLOCK_SIZE_M"] == 0,
        EVEN_N=n % config["BLOCK_SIZE_N"] == 0,
        EVEN_K=k % config["BLOCK_SIZE_K"] == 0,
        CONTIGUOUS_FAST_PATH=True,
        SCALAR_B_SCALE=_production_scalar(config),
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )


def _launch_candidate(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
    dual_accumulator: bool,
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    if m % config["BLOCK_SIZE_M"] or n % config["BLOCK_SIZE_N"]:
        raise ValueError("candidate requires exact M/N tiles")
    if k % (2 * BLOCK):
        raise ValueError("candidate requires an even number of 128-wide K blocks")
    grid = (
        triton.cdiv(m, config["BLOCK_SIZE_M"])
        * triton.cdiv(n, config["BLOCK_SIZE_N"]),
    )
    return _gfx1201_block_fp8_kpair_kernel[grid](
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
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        DUAL_ACCUMULATOR=dual_accumulator,
        num_warps=config["num_warps"],
        num_stages=1,
        matrix_instr_nonkdim=config["matrix_instr_nonkdim"],
        waves_per_eu=config["waves_per_eu"],
        kpack=config["kpack"],
        num_ctas=1,
    )


def _find_int(asm: str, pattern: str) -> int | None:
    match = re.search(pattern, asm)
    return int(match.group(1)) if match else None


def _resources(compiled: Any) -> dict[str, Any]:
    asm = compiled.asm.get("amdgcn", "")
    metadata = compiled.metadata
    return {
        "vgpr": _find_int(asm, r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": _find_int(asm, r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds_bytes": _find_int(
            asm, r"\.amdhsa_group_segment_fixed_size (\d+)"
        ),
        "private_segment_bytes": _find_int(
            asm, r"\.amdhsa_private_segment_fixed_size (\d+)"
        ),
        "scratch_loads": len(re.findall(r"\bscratch_load_", asm)),
        "scratch_stores": len(re.findall(r"\bscratch_store_", asm)),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
        "fmac_instructions": len(re.findall(r"\bv_fmac_f32\b", asm)),
        "fma_instructions": len(re.findall(r"\bv_fma_f32\b", asm)),
        "num_warps": getattr(metadata, "num_warps", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(
            metadata, "matrix_instr_nonkdim", None
        ),
        "kpack": getattr(metadata, "kpack", None),
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _timed(
    fn: Callable[[], Any], warmup: int, iterations: int, repeats: int
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    raw = []
    for _ in range(repeats):
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        raw.append(start.elapsed_time(end) / iterations)
    return {
        "median_ms": statistics.median(raw),
        "p95_ms": _percentile(raw, 0.95),
        "raw_ms": raw,
    }


def _paired(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()

    def once(fn: Callable[[], Any]) -> float:
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    baseline_raw = []
    candidate_raw = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(once(candidate))
            baseline_raw.append(once(baseline))
        else:
            baseline_raw.append(once(baseline))
            candidate_raw.append(once(candidate))
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_median_ms": baseline_ms,
        "candidate_median_ms": candidate_ms,
        "speedup": baseline_ms / candidate_ms,
    }


def _add_tflops(timing: dict[str, Any], m: int, n: int, k: int) -> None:
    scale = 2.0 * m * n * k / 1.0e9
    if "median_ms" in timing:
        timing["tflops"] = scale / timing["median_ms"]
    else:
        timing["baseline_tflops"] = scale / timing["baseline_median_ms"]
        timing["candidate_tflops"] = scale / timing["candidate_median_ms"]


def _sample_indices(size: int) -> torch.Tensor:
    points = {0, 1, size - 2, size - 1}
    for boundary in range(BLOCK, size, BLOCK):
        if len(points) >= 48:
            break
        points.update((boundary - 1, boundary))
    for value in torch.linspace(0, size - 1, 32).long().tolist():
        points.add(value)
    return torch.tensor(sorted(points), device="cuda", dtype=torch.long)


def _sample_error(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> dict[str, Any]:
    got = actual.index_select(0, rows).index_select(1, cols).float()
    ref = expected.index_select(0, rows).index_select(1, cols).float()
    diff = (got - ref).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "max_rel": (diff / ref.abs().clamp_min(1e-3)).max().item(),
        "allclose_rtol_3pct": bool(
            torch.allclose(got, ref, rtol=0.03, atol=2e-3)
        ),
        "nan_count": int(torch.isnan(got).sum().item()),
        "inf_count": int(torch.isinf(got).sum().item()),
        "finite": bool(torch.isfinite(got).all()),
        "sample_rows": int(rows.numel()),
        "sample_cols": int(cols.numel()),
    }


def _full_correctness(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rows_per_chunk: int = 128,
) -> dict[str, Any]:
    """Compare a large result without materializing a full FP32 diff."""
    max_abs = 0.0
    abs_sum = 0.0
    elements = 0
    nan_count = 0
    expected_nan_count = 0
    inf_count = 0
    expected_inf_count = 0
    special_mask_equal = True
    inf_sign_equal = True
    allclose = True
    for row in range(0, actual.shape[0], rows_per_chunk):
        got = actual[row : row + rows_per_chunk].float()
        ref = expected[row : row + rows_per_chunk].float()
        got_nan = got.isnan()
        ref_nan = ref.isnan()
        got_inf = got.isinf()
        ref_inf = ref.isinf()
        nan_count += int(got_nan.sum().item())
        expected_nan_count += int(ref_nan.sum().item())
        inf_count += int(got_inf.sum().item())
        expected_inf_count += int(ref_inf.sum().item())
        special_mask_equal = special_mask_equal and bool(
            torch.equal(got_nan, ref_nan) and torch.equal(got_inf, ref_inf)
        )
        both_inf = got_inf & ref_inf
        if both_inf.any():
            inf_sign_equal = inf_sign_equal and bool(
                torch.equal(got[both_inf].signbit(), ref[both_inf].signbit())
            )
        finite = got.isfinite() & ref.isfinite()
        if finite.any():
            got_finite = got[finite]
            ref_finite = ref[finite]
            diff = (got_finite - ref_finite).abs()
            max_abs = max(max_abs, diff.max().item())
            abs_sum += diff.sum().item()
            elements += diff.numel()
            allclose = allclose and bool(
                torch.allclose(got_finite, ref_finite, rtol=0.03, atol=2e-3)
            )
        allclose = allclose and bool(
            torch.equal(got.isfinite(), ref.isfinite())
        )
    return {
        "max_abs": max_abs,
        "mean_abs": abs_sum / max(elements, 1),
        "nan_count": nan_count,
        "expected_nan_count": expected_nan_count,
        "inf_count": inf_count,
        "expected_inf_count": expected_inf_count,
        "special_mask_equal": special_mask_equal,
        "inf_sign_equal": inf_sign_equal,
        "allclose": allclose and special_mask_equal and inf_sign_equal,
    }


def _stress_scale_correctness(
    production: Callable[[], Any],
    candidate: Callable[[], Any],
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    production_output: torch.Tensor,
    candidate_output: torch.Tensor,
) -> dict[str, dict[str, Any]]:
    """Exercise finite scale extremes and NaN/Inf propagation."""
    saved_a_scale = a_scale.clone()
    saved_b_scale = b_scale.clone()
    results = {}
    try:
        a_values = torch.tensor(
            [0.0, 2.0**-20, 2.0**-10, 0.005, 0.02, 1.0, 16.0],
            dtype=a_scale.dtype,
            device=a_scale.device,
        )
        b_values = torch.tensor(
            [0.0, 2.0**-10, 0.005, 0.02, 1.0, 16.0],
            dtype=b_scale.dtype,
            device=b_scale.device,
        )
        a_index = torch.arange(a_scale.numel(), device=a_scale.device)
        b_index = torch.arange(b_scale.numel(), device=b_scale.device)
        a_scale.copy_(a_values[a_index % a_values.numel()].view_as(a_scale))
        b_scale.copy_(b_values[b_index % b_values.numel()].view_as(b_scale))
        production()
        candidate()
        torch.accelerator.synchronize()
        results["finite_extremes"] = _full_correctness(
            candidate_output, production_output
        )

        a_scale.fill_(0.01)
        b_scale.fill_(0.01)
        a_scale[::257, 0] = float("inf")
        a_scale[1::257, 1] = float("nan")
        b_scale[0, 0] = float("inf")
        b_scale[1, 1] = float("nan")
        production()
        candidate()
        torch.accelerator.synchronize()
        results["nan_inf"] = _full_correctness(
            candidate_output, production_output
        )
    finally:
        a_scale.copy_(saved_a_scale)
        b_scale.copy_(saved_b_scale)
    return results


def _make_fp8(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(dtype)


def _candidate_configs(
    production: dict[str, Any], args: argparse.Namespace
) -> list[dict[str, Any]]:
    matrix_instr = (
        int(production.get("matrix_instr_nonkdim", 0))
        if args.matrix_instr_nonkdim is None
        else args.matrix_instr_nonkdim
    )
    waves = (
        int(production.get("waves_per_eu", 0))
        if args.waves_per_eu is None
        else args.waves_per_eu
    )
    kpack = (
        int(production.get("kpack", 1))
        if args.kpack is None
        else args.kpack
    )
    group_m = (
        int(production.get("GROUP_SIZE_M", 8))
        if args.group_size_m is None
        else args.group_size_m
    )
    selected = GEOMETRIES if args.geometry is None else {
        name: GEOMETRIES[name] for name in args.geometry
    }
    return [
        {
            "name": name,
            **geometry,
            "GROUP_SIZE_M": group_m,
            "matrix_instr_nonkdim": matrix_instr,
            "waves_per_eu": waves,
            "kpack": kpack,
        }
        for name, geometry in selected.items()
    ]


def _run_shape(
    n: int,
    k: int,
    args: argparse.Namespace,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    m = args.m
    a = _make_fp8((m, k), fp8_dtype)
    b = _make_fp8((n, k), fp8_dtype)
    a_scale = torch.empty(
        (m, triton.cdiv(k, BLOCK)), device="cuda", dtype=torch.float32
    ).uniform_(args.scale_min, args.scale_max)
    b_scale = torch.empty(
        (triton.cdiv(n, BLOCK), triton.cdiv(k, BLOCK)),
        device="cuda",
        dtype=torch.float32,
    ).uniform_(args.scale_min, args.scale_max).to(torch.bfloat16)
    production_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    candidate_output = torch.empty_like(production_output)

    production_config = _production_config(n, k, m)
    production_fn = lambda: _launch_production(
        a,
        b,
        a_scale,
        b_scale,
        production_output,
        production_config,
    )
    production_compiled = production_fn()
    torch.accelerator.synchronize()
    production_timing = _timed(
        production_fn, args.warmup, args.iterations, args.repeats
    )
    _add_tflops(production_timing, m, n, k)

    rows = _sample_indices(m)
    cols = _sample_indices(n)
    candidates = []
    for config in _candidate_configs(production_config, args):
        entry: dict[str, Any] = {"config": config}
        single_fn = lambda config=config: _launch_candidate(
            a,
            b,
            a_scale,
            b_scale,
            candidate_output,
            config,
            False,
        )
        dual_fn = lambda config=config: _launch_candidate(
            a,
            b,
            a_scale,
            b_scale,
            candidate_output,
            config,
            True,
        )
        try:
            single_compiled = single_fn()
            torch.accelerator.synchronize()
            entry["single_resources"] = _resources(single_compiled)
            entry["single_correctness"] = _sample_error(
                candidate_output, production_output, rows, cols
            )

            dual_compiled = dual_fn()
            torch.accelerator.synchronize()
            entry["dual_resources"] = _resources(dual_compiled)
            entry["dual_correctness"] = _sample_error(
                candidate_output, production_output, rows, cols
            )
            if args.full_correctness:
                production_fn()
                single_fn()
                torch.accelerator.synchronize()
                entry["single_full_correctness"] = _full_correctness(
                    candidate_output, production_output
                )
                production_fn()
                dual_fn()
                torch.accelerator.synchronize()
                entry["dual_full_correctness"] = _full_correctness(
                    candidate_output, production_output
                )
            if args.stress_correctness:
                entry["single_stress_correctness"] = (
                    _stress_scale_correctness(
                        production_fn,
                        single_fn,
                        a_scale,
                        b_scale,
                        production_output,
                        candidate_output,
                    )
                )
                entry["dual_stress_correctness"] = (
                    _stress_scale_correctness(
                        production_fn,
                        dual_fn,
                        a_scale,
                        b_scale,
                        production_output,
                        candidate_output,
                    )
                )
            correct = all(
                check["finite"] and check["allclose_rtol_3pct"]
                for check in (
                    entry["single_correctness"],
                    entry["dual_correctness"],
                )
            )
            if args.full_correctness:
                correct = correct and all(
                    entry[name]["allclose"]
                    for name in (
                        "single_full_correctness",
                        "dual_full_correctness",
                    )
                )
            if args.stress_correctness:
                correct = correct and all(
                    check["allclose"]
                    for name in (
                        "single_stress_correctness",
                        "dual_stress_correctness",
                    )
                    for check in entry[name].values()
                )
            if not correct:
                entry["rejected"] = "correctness"
            else:
                entry["dual_vs_single"] = _paired(
                    single_fn,
                    dual_fn,
                    args.warmup,
                    args.iterations,
                    args.repeats,
                )
                _add_tflops(entry["dual_vs_single"], m, n, k)
                entry["dual_vs_production"] = _paired(
                    production_fn,
                    dual_fn,
                    args.warmup,
                    args.iterations,
                    args.repeats,
                )
                _add_tflops(entry["dual_vs_production"], m, n, k)
                dual_resources = entry["dual_resources"]
                entry["spills"] = bool(
                    dual_resources["private_segment_bytes"]
                    or dual_resources["scratch_loads"]
                    or dual_resources["scratch_stores"]
                )
                entry["passes_3pct"] = bool(
                    not entry["spills"]
                    and entry["dual_vs_single"]["speedup"] >= 1.03
                    and entry["dual_vs_production"]["speedup"] >= 1.03
                )
        except Exception as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"
        candidates.append(entry)

    valid = [entry for entry in candidates if "dual_vs_production" in entry]
    best = (
        min(
            valid,
            key=lambda entry: entry["dual_vs_production"][
                "candidate_median_ms"
            ],
        )
        if valid
        else None
    )
    best_summary = None
    if best is not None:
        best_summary = {
            "config": best["config"],
            "single_resources": best["single_resources"],
            "dual_resources": best["dual_resources"],
            "dual_correctness": best["dual_correctness"],
            "dual_vs_single": best["dual_vs_single"],
            "dual_vs_production": best["dual_vs_production"],
            "spills": best["spills"],
            "passes_3pct": best["passes_3pct"],
        }

    result = {
        "M": m,
        "N": n,
        "K": k,
        "shape_count": SHAPE_COUNTS[(n, k)],
        "production": {
            "config": production_config,
            "resources": _resources(production_compiled),
            "timing": production_timing,
        },
        "candidates": candidates,
        "best": best_summary,
    }
    del (
        a,
        b,
        a_scale,
        b_scale,
        production_output,
        candidate_output,
        rows,
        cols,
    )
    torch.accelerator.empty_cache()
    return result


def _weighted_geomean(values: list[tuple[float, int]]) -> float:
    total_weight = sum(weight for _, weight in values)
    return math.exp(
        sum(math.log(value) * weight for value, weight in values)
        / total_weight
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=4608)
    parser.add_argument("--shape", type=int, choices=range(5), nargs="+")
    parser.add_argument(
        "--geometry", choices=tuple(GEOMETRIES), nargs="+"
    )
    parser.add_argument("--group-size-m", type=int)
    parser.add_argument(
        "--matrix-instr-nonkdim", type=int, choices=(0, 16)
    )
    parser.add_argument("--waves-per-eu", type=int)
    parser.add_argument("--kpack", type=int, choices=(1, 2))
    parser.add_argument("--scale-min", type=float, default=0.005)
    parser.add_argument("--scale-max", type=float, default=0.02)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--full-correctness", action="store_true")
    parser.add_argument("--stress-correctness", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.m <= 0 or args.m % 64:
        parser.error("--m must be a positive multiple of 64")
    if args.group_size_m is not None and args.group_size_m <= 0:
        parser.error("--group-size-m must be positive")
    if args.waves_per_eu is not None and args.waves_per_eu < 0:
        parser.error("--waves-per-eu cannot be negative")
    if not 0 < args.scale_min <= args.scale_max:
        parser.error("scale range must be positive and ordered")
    if min(args.warmup, args.iterations, args.repeats) <= 0:
        parser.error("warmup/iterations/repeats must be positive")
    return args


def main() -> None:
    args = parse_args()
    if not current_platform.is_rocm():
        raise RuntimeError("this benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("this benchmark is specialized for Radeon R9700")
    torch.manual_seed(args.seed)
    fp8_dtype = current_platform.fp8_dtype()
    shapes = tuple(SHAPE_COUNTS)
    selected = (
        shapes if args.shape is None else tuple(shapes[i] for i in args.shape)
    )
    report: dict[str, Any] = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "fp8_dtype": str(fp8_dtype),
            "activation_scale_dtype": "torch.float32",
            "weight_scale_dtype": "torch.bfloat16",
            "scale_block": [128, 128],
            "k_unroll": 2,
            "m": args.m,
            "geometries": list(
                GEOMETRIES if args.geometry is None else args.geometry
            ),
            "acceptance": (
                "sampled finite+rtol<=3%; no scratch; dual/single and "
                "dual/production paired speedup >=3% on all five shapes"
            ),
        },
        "results": [],
    }
    for n, k in selected:
        print(f"testing M={args.m} N={n} K={k}", flush=True)
        result = _run_shape(n, k, args, fp8_dtype)
        report["results"].append(result)
        if result["best"] is None:
            print("  no correct candidate", flush=True)
            continue
        best = result["best"]
        print(
            f"  best={best['config']['name']} "
            f"dual/single={best['dual_vs_single']['speedup']:.4f} "
            f"dual/production={best['dual_vs_production']['speedup']:.4f} "
            f"dual={best['dual_vs_production']['candidate_tflops']:.2f} TFLOP/s "
            f"vgpr={best['dual_resources']['vgpr']} "
            f"spills={best['spills']} passes_3pct={best['passes_3pct']}",
            flush=True,
        )

    bests = [result["best"] for result in report["results"]]
    complete = len(bests) == len(SHAPE_COUNTS) and all(
        best is not None for best in bests
    )
    if complete:
        weighted_single = [
            (best["dual_vs_single"]["speedup"], result["shape_count"])
            for result, best in zip(report["results"], bests)
        ]
        weighted_production = [
            (
                best["dual_vs_production"]["speedup"],
                result["shape_count"],
            )
            for result, best in zip(report["results"], bests)
        ]
        report["summary"] = {
            "weighted_dual_vs_single_speedup": _weighted_geomean(
                weighted_single
            ),
            "weighted_dual_vs_production_speedup": _weighted_geomean(
                weighted_production
            ),
        }
    report["recommend_integration"] = bool(
        complete and all(best["passes_3pct"] for best in bests)
    )

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
