#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark-only exact 16x32 packed-B block-FP8 experiment for gfx1201.

This file deliberately does not participate in vLLM's runtime dispatch.  It
compares three weight layouts while keeping the production Triton tile/config
and exact 128x128 block-scale math fixed:

* ``padded``: the current ROCm ``K + 256`` leading-stride layout;
* ``contiguous``: canonical row-major ``[N, K]``;
* ``packed``: AITER-compatible physical ``[N/16,K/32,2,16,16]`` bytes.

The one-time pack reads the padded source by its real strides and writes a
same-size contiguous tensor.  Pack cost is reported separately and is never
included in GEMM timing.  The packed GEMM is a local Triton clone with an exact
packed reader; no production source, tuning JSON, or kernel selector is
modified.

Examples::

    # All five Qwen3.6-27B TP2 shapes and the default prefill M sweep.
    python benchmarks/kernels/benchmark_gfx1201_block_fp8_packed_b.py

    # Selected shapes and an explicit M list.
    python benchmarks/kernels/benchmark_gfx1201_block_fp8_packed_b.py \
      --shape gate down --m 512 2048 4608 8192

    # One arbitrary aligned point.
    python benchmarks/kernels/benchmark_gfx1201_block_fp8_packed_b.py \
      --point 17408 5120 4608
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


GROUP_N = 128
GROUP_K = 128
PACK_N = 16
PACK_K = 32
PACK_ELEMENTS = PACK_N * PACK_K
TARGET_TFLOPS = 220.0

SHAPES: dict[str, tuple[int, int]] = {
    "gate": (17408, 5120),
    "down": (5120, 8704),
    "gdn_qkvz": (8192, 5120),
    "attn_qkv_gate": (7168, 5120),
    "output": (5120, 3072),
}

# Number of projections in one Qwen3.6-27B forward on one TP rank.  These are
# used only for a diagnostic weighted summary; every point is still reported.
SHAPE_COUNTS: dict[tuple[int, int], int] = {
    (17408, 5120): 64,
    (5120, 8704): 64,
    (8192, 5120): 48,
    (7168, 5120): 16,
    (5120, 3072): 64,
}

DEFAULT_M = (32, 512, 2048, 4096, 4608, 8192)


@triton.jit
def _pack_b_16x32_kernel(
    B,
    B_packed,
    K: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bk: tl.constexpr,
):
    """Pack logical [N,K] into [N/16,K/32,2,16(N),16(K)] bytes."""
    tile_id = tl.program_id(0)
    packed_inner = tl.arange(0, 512)

    k_tiles = K // 32
    n_tile = tile_id // k_tiles
    k_tile = tile_id % k_tiles

    k_inner = packed_inner % 16
    n_inner = (packed_inner // 16) % 16
    k_half = packed_inner // 256

    logical_n = n_tile * 16 + n_inner
    logical_k = k_tile * 32 + k_half * 16 + k_inner
    values = tl.load(B + logical_n * stride_bn + logical_k * stride_bk)
    tl.store(B_packed + tile_id * 512 + packed_inner, values)


@triton.jit
def _w8a8_triton_block_scaled_mm_packed_b(
    A,
    B_packed,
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
    SCALAR_B_SCALE: tl.constexpr,
):
    """Production block-FP8 math with an exact packed-B address transform."""
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_n_local = tl.arange(0, BLOCK_SIZE_N)
    offs_bn = pid_n * BLOCK_SIZE_N + offs_n_local
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = A + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak

    # Every production tile begins on a 128-column boundary.  Decomposing the
    # local offsets lets LLVM fold almost all div/mod operations into constants.
    # The packed offset is:
    #   (n//16)*(K*16) + (k//32)*512 + ((k//16)&1)*256
    #       + (n&15)*16 + (k&15).
    packed_n_tile = pid_n * (BLOCK_SIZE_N // 16) + offs_n_local // 16
    b_offsets = (
        packed_n_tile[None, :] * (K * 16)
        + (offs_k[:, None] // 32) * 512
        + ((offs_k[:, None] // 16) % 2) * 256
        + (offs_n_local[None, :] % 16) * 16
        + (offs_k[:, None] % 16)
    )
    b_ptrs = B_packed + b_offsets

    as_ptrs = As + offs_am * stride_As_m
    if SCALAR_B_SCALE:
        offs_bsn = (pid_n * BLOCK_SIZE_N) // group_n
    else:
        offs_bsn = offs_bn // group_n
    bs_ptrs = Bs + offs_bsn * stride_Bs_n

    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k_tile in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        if EVEN_M:
            a = tl.load(a_ptrs)
        else:
            a = tl.load(
                a_ptrs,
                mask=offs_am[:, None] < M,
                other=0.0,
            )
        b = tl.load(b_ptrs)

        scale_k = (k_tile * BLOCK_SIZE_K) // group_k
        if EVEN_M:
            a_scale = tl.load(as_ptrs + scale_k * stride_As_k)
        else:
            a_scale = tl.load(
                as_ptrs + scale_k * stride_As_k,
                mask=offs_am < M,
                other=0.0,
            )
        b_scale = tl.load(bs_ptrs + scale_k * stride_Bs_k)

        dot = tl.dot(a, b)
        if SCALAR_B_SCALE:
            accumulator += dot * (a_scale * b_scale)[:, None]
        else:
            accumulator += dot * a_scale[:, None] * b_scale[None, :]

        a_ptrs += BLOCK_SIZE_K * stride_ak
        # Advancing logical K by one element advances packed storage by 16
        # elements for a fixed 16-row N tile.
        b_ptrs += BLOCK_SIZE_K * 16

    if C.dtype.element_ty == tl.bfloat16:
        output = accumulator.to(tl.bfloat16)
    elif C.dtype.element_ty == tl.float16:
        output = accumulator.to(tl.float16)
    else:
        output = accumulator.to(tl.float32)

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = C + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
    tl.store(
        c_ptrs,
        output,
        mask=(offs_cm[:, None] < M) & (offs_cn[None, :] < N),
    )


def _production_config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, GROUP_N, GROUP_K)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(configs[min(configs, key=lambda anchor: abs(anchor - m))])


def _uses_scalar_b_scale(config: dict[str, Any]) -> bool:
    return (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= GROUP_N
        and GROUP_N % config["BLOCK_SIZE_N"] == 0
    )


def _validate_config(config: dict[str, Any]) -> None:
    block_n = int(config["BLOCK_SIZE_N"])
    block_k = int(config["BLOCK_SIZE_K"])
    if block_n % PACK_N or block_k % PACK_K:
        raise ValueError(
            "packed prototype requires BLOCK_SIZE_N divisible by 16 and "
            f"BLOCK_SIZE_K divisible by 32, got {block_n}x{block_k}"
        )


def _launch_pack(source: torch.Tensor, packed: torch.Tensor) -> Any:
    n, k = source.shape
    grid = (n // PACK_N) * (k // PACK_K)
    return _pack_b_16x32_kernel[(grid,)](
        source,
        packed,
        k,
        source.stride(0),
        source.stride(1),
        num_warps=8,
        num_stages=1,
    )


def _launch_canonical(
    a: torch.Tensor,
    b: torch.Tensor,
    output: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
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
        GROUP_N,
        GROUP_K,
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
        **config,
    )


def _launch_packed(
    a: torch.Tensor,
    b_packed: torch.Tensor,
    output: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b_packed.shape[0]

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(m, meta["BLOCK_SIZE_M"])
            * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
        )

    return _w8a8_triton_block_scaled_mm_packed_b[grid](
        a,
        b_packed,
        output,
        a_scale,
        b_scale,
        m,
        n,
        k,
        GROUP_N,
        GROUP_K,
        a.stride(0),
        a.stride(1),
        output.stride(0),
        output.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        EVEN_M=m % config["BLOCK_SIZE_M"] == 0,
        SCALAR_B_SCALE=_uses_scalar_b_scale(config),
        **config,
    )


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _time_once_ms(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _time_repeated(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    raw_ms = [_time_once_ms(fn, iterations) for _ in range(repeats)]
    return {
        "raw_ms": raw_ms,
        "median_ms": statistics.median(raw_ms),
        "p95_ms": _percentile(raw_ms, 0.95),
    }


def _paired_time(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    """Alternate A/B order for at least five complete timing rounds."""
    for index in range(warmup):
        if index % 2:
            candidate()
            baseline()
        else:
            baseline()
            candidate()
    torch.accelerator.synchronize()

    baseline_raw = []
    candidate_raw = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(_time_once_ms(candidate, iterations))
            baseline_raw.append(_time_once_ms(baseline, iterations))
        else:
            baseline_raw.append(_time_once_ms(baseline, iterations))
            candidate_raw.append(_time_once_ms(candidate, iterations))

    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_median_ms": baseline_ms,
        "candidate_median_ms": candidate_ms,
        "baseline_p95_ms": _percentile(baseline_raw, 0.95),
        "candidate_p95_ms": _percentile(candidate_raw, 0.95),
        "speedup": baseline_ms / candidate_ms,
    }


def _resources(compiled: Any) -> dict[str, Any]:
    metadata = compiled.metadata
    asm = compiled.asm.get("amdgcn", "")

    def find_int(pattern: str) -> int | None:
        match = re.search(pattern, asm)
        return int(match.group(1)) if match else None

    return {
        "vgpr": find_int(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": find_int(r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds_bytes": find_int(r"\.amdhsa_group_segment_fixed_size (\d+)"),
        "triton_shared_bytes": getattr(metadata, "shared", None),
        "num_warps": getattr(metadata, "num_warps", None),
        "num_stages": getattr(metadata, "num_stages", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(
            metadata, "matrix_instr_nonkdim", None
        ),
        "kpack": getattr(metadata, "kpack", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
        "global_load_instructions": len(
            re.findall(r"\bglobal_load|\bglobal_load_lds", asm)
        ),
        "ds_read_instructions": len(re.findall(r"\bds_read", asm)),
        "ds_write_instructions": len(re.findall(r"\bds_write", asm)),
    }


def _sample_error(reference: torch.Tensor, actual: torch.Tensor) -> dict[str, Any]:
    row_count = min(reference.shape[0], 32)
    col_count = min(reference.shape[1], 64)
    rows = torch.linspace(
        0, reference.shape[0] - 1, row_count, device=reference.device
    ).long()
    cols = torch.linspace(
        0, reference.shape[1] - 1, col_count, device=reference.device
    ).long()
    expected = reference.index_select(0, rows).index_select(1, cols).float()
    observed = actual.index_select(0, rows).index_select(1, cols).float()
    finite = torch.isfinite(expected) & torch.isfinite(observed)
    difference = (expected - observed).abs()
    relative_mae = difference.mean() / expected.abs().mean().clamp_min(1.0e-8)
    return {
        "sample_elements": expected.numel(),
        "finite": bool(finite.all().item()),
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
        "relative_mae": float(relative_mae.item()),
        "allclose": bool(
            torch.allclose(observed, expected, rtol=0.03, atol=2.0e-3)
        ),
        "nan_count": int(torch.isnan(observed).sum().item()),
        "inf_count": int(torch.isinf(observed).sum().item()),
    }


def _make_fp8(
    shape: tuple[int, ...], dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device=device, dtype=torch.int8).to(dtype)


def _pack_oracle(weight: torch.Tensor) -> torch.Tensor:
    n, k = weight.shape
    return (
        weight.view(n // PACK_N, PACK_N, k // PACK_K, 2, 16)
        .permute(0, 2, 3, 1, 4)
        .contiguous()
        .view_as(weight)
    )


def _iterations_for_m(m: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    if m <= 512:
        return 10
    if m <= 2048:
        return 4
    return 2


def _tflops(m: int, n: int, k: int, milliseconds: float) -> float:
    return 2.0 * m * n * k / (milliseconds * 1.0e9)


def _run_point(
    n: int,
    k: int,
    m: int,
    args: argparse.Namespace,
    device: torch.device,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    if n % GROUP_N or k % GROUP_K:
        raise ValueError(f"N and K must be divisible by 128, got N={n}, K={k}")
    if m <= 0:
        raise ValueError(f"M must be positive, got {m}")

    torch.manual_seed(args.seed + m + n + k)
    config = _production_config(n, k, m)
    _validate_config(config)

    a = _make_fp8((m, k), fp8_dtype, device)
    b_contiguous = _make_fp8((n, k), fp8_dtype, device)
    b_padded = torch.nn.functional.pad(b_contiguous, (0, 256))[..., :-256]
    if b_padded.stride(0) != k + 256 or b_padded.stride(1) != 1:
        raise AssertionError(
            f"unexpected padded strides: {b_padded.stride()}, expected ({k + 256}, 1)"
        )

    b_packed = torch.empty_like(b_contiguous)
    pack_compiled = _launch_pack(b_padded, b_packed)
    torch.accelerator.synchronize()
    pack_timing = _time_repeated(
        lambda: _launch_pack(b_padded, b_packed),
        warmup=1,
        iterations=1,
        repeats=args.pack_repeats,
    )

    oracle = _pack_oracle(b_contiguous)
    packed_mismatch_count = int(
        torch.count_nonzero(
            b_packed.view(torch.uint8) != oracle.view(torch.uint8)
        ).item()
    )
    del oracle
    if packed_mismatch_count:
        raise AssertionError(
            f"exact 16x32 pack mismatch: {packed_mismatch_count} bytes differ"
        )

    a_scale = torch.empty(
        (m, k // GROUP_K), device=device, dtype=torch.float32
    ).uniform_(0.005, 0.02)
    b_scale_fp32 = torch.empty(
        (n // GROUP_N, k // GROUP_K), device=device, dtype=torch.float32
    ).uniform_(0.005, 0.02)
    b_scale = (
        b_scale_fp32
        if args.weight_scale_dtype == "fp32"
        else b_scale_fp32.to(torch.bfloat16)
    )

    contiguous_output = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    padded_output = torch.empty_like(contiguous_output)
    packed_output = torch.empty_like(contiguous_output)

    contiguous_compiled = _launch_canonical(
        a, b_contiguous, contiguous_output, a_scale, b_scale, config
    )
    padded_compiled = _launch_canonical(
        a, b_padded, padded_output, a_scale, b_scale, config
    )
    packed_compiled = _launch_packed(
        a, b_packed, packed_output, a_scale, b_scale, config
    )
    torch.accelerator.synchronize()

    padded_error = _sample_error(contiguous_output, padded_output)
    packed_error = _sample_error(contiguous_output, packed_output)
    if not padded_error["allclose"] or not packed_error["allclose"]:
        raise AssertionError(
            "GEMM correctness failed: "
            f"padded={padded_error}, packed={packed_error}"
        )

    padded_fn = lambda: _launch_canonical(
        a, b_padded, padded_output, a_scale, b_scale, config
    )
    contiguous_fn = lambda: _launch_canonical(
        a, b_contiguous, contiguous_output, a_scale, b_scale, config
    )
    packed_fn = lambda: _launch_packed(
        a, b_packed, packed_output, a_scale, b_scale, config
    )
    iterations = _iterations_for_m(m, args.iterations)

    # Measure the storage-gap decision directly. Inferring this ratio from the
    # two packed comparisons is unreliable because long GEMM sweeps can drift
    # with clock/thermal state between timing windows.
    padded_vs_contiguous = _paired_time(
        padded_fn,
        contiguous_fn,
        warmup=args.warmup,
        iterations=iterations,
        repeats=args.repeats,
    )
    padded_vs_packed = _paired_time(
        padded_fn,
        packed_fn,
        warmup=args.warmup,
        iterations=iterations,
        repeats=args.repeats,
    )
    contiguous_vs_packed = _paired_time(
        contiguous_fn,
        packed_fn,
        warmup=args.warmup,
        iterations=iterations,
        repeats=args.repeats,
    )

    padded_vs_contiguous["baseline_tflops"] = _tflops(
        m, n, k, padded_vs_contiguous["baseline_median_ms"]
    )
    padded_vs_contiguous["candidate_tflops"] = _tflops(
        m, n, k, padded_vs_contiguous["candidate_median_ms"]
    )
    padded_vs_packed["baseline_tflops"] = _tflops(
        m, n, k, padded_vs_packed["baseline_median_ms"]
    )
    padded_vs_packed["candidate_tflops"] = _tflops(
        m, n, k, padded_vs_packed["candidate_median_ms"]
    )
    contiguous_vs_packed["baseline_tflops"] = _tflops(
        m, n, k, contiguous_vs_packed["baseline_median_ms"]
    )
    contiguous_vs_packed["candidate_tflops"] = _tflops(
        m, n, k, contiguous_vs_packed["candidate_median_ms"]
    )

    return {
        "M": m,
        "N": n,
        "K": k,
        "shape_count": SHAPE_COUNTS.get((n, k), 1),
        "config": config,
        "iterations": iterations,
        "weight_scale_dtype": str(b_scale.dtype),
        "weight_layouts": {
            "logical_bytes": b_contiguous.nbytes,
            "contiguous_storage_bytes": b_contiguous.untyped_storage().nbytes(),
            "padded_storage_bytes": b_padded.untyped_storage().nbytes(),
            "padded_stride": list(b_padded.stride()),
            "packed_storage_bytes": b_packed.untyped_storage().nbytes(),
            "packed_stride": list(b_packed.stride()),
        },
        "one_time_pack": {
            **pack_timing,
            "exact_byte_mismatches": packed_mismatch_count,
            "resources": _resources(pack_compiled),
        },
        "correctness": {
            "padded_vs_contiguous": padded_error,
            "packed_vs_contiguous": packed_error,
        },
        "resources": {
            "padded": _resources(padded_compiled),
            "contiguous": _resources(contiguous_compiled),
            "packed": _resources(packed_compiled),
        },
        "padded_vs_contiguous": padded_vs_contiguous,
        "padded_vs_packed": padded_vs_packed,
        "contiguous_vs_packed": contiguous_vs_packed,
        "packed_meets_220_tflops": (
            padded_vs_packed["candidate_tflops"] >= TARGET_TFLOPS
        ),
        "packed_no_regression_vs_padded": padded_vs_packed["speedup"] >= 0.97,
        "packed_at_least_3pct_faster_vs_padded": (
            padded_vs_packed["speedup"] >= 1.03
        ),
    }


def _geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"points": 0}

    weighted_flops = sum(
        row["shape_count"] * 2.0 * row["M"] * row["N"] * row["K"]
        for row in rows
    )
    padded_weighted_ms = sum(
        row["shape_count"]
        * row["padded_vs_contiguous"]["baseline_median_ms"]
        for row in rows
    )
    packed_weighted_ms = sum(
        row["shape_count"]
        * row["padded_vs_packed"]["candidate_median_ms"]
        for row in rows
    )
    contiguous_weighted_ms = sum(
        row["shape_count"]
        * row["padded_vs_contiguous"]["candidate_median_ms"]
        for row in rows
    )
    speedups = [row["padded_vs_packed"]["speedup"] for row in rows]
    contiguous_speedups = [
        row["contiguous_vs_packed"]["speedup"] for row in rows
    ]
    padding_speedups = [
        row["padded_vs_contiguous"]["speedup"] for row in rows
    ]
    correctness_passes = all(
        row["correctness"]["padded_vs_contiguous"]["allclose"]
        and row["correctness"]["packed_vs_contiguous"]["allclose"]
        and row["one_time_pack"]["exact_byte_mismatches"] == 0
        for row in rows
    )

    return {
        "points": len(rows),
        "correctness_passes": correctness_passes,
        "padded_weighted_tflops": weighted_flops / (padded_weighted_ms * 1.0e9),
        "contiguous_weighted_tflops": weighted_flops
        / (contiguous_weighted_ms * 1.0e9),
        "packed_weighted_tflops": weighted_flops / (packed_weighted_ms * 1.0e9),
        "packed_geomean_speedup_vs_padded": _geometric_mean(speedups),
        "packed_geomean_speedup_vs_contiguous": _geometric_mean(
            contiguous_speedups
        ),
        "contiguous_geomean_speedup_vs_padded": _geometric_mean(
            padding_speedups
        ),
        "minimum_speedup_vs_padded": min(speedups),
        "maximum_speedup_vs_padded": max(speedups),
        "no_point_regresses_over_3pct": all(value >= 0.97 for value in speedups),
        "every_point_at_least_3pct_faster": all(
            value >= 1.03 for value in speedups
        ),
        "packed_meets_220_tflops": (
            weighted_flops / (packed_weighted_ms * 1.0e9) >= TARGET_TFLOPS
        ),
    }


def _resolve_points(args: argparse.Namespace) -> list[tuple[int, int, int]]:
    if args.point is not None:
        n, k, m = args.point
        return [(n, k, m)]

    selected = list(SHAPES) if "all" in args.shape else args.shape
    # Preserve CLI order while rejecting duplicate work.
    selected = list(dict.fromkeys(selected))
    return [(SHAPES[name][0], SHAPES[name][1], m) for m in args.m for name in selected]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Screen an exact AITER-compatible 16x32 packed-B Triton reader."
    )
    parser.add_argument(
        "--shape",
        nargs="+",
        choices=["all", *SHAPES],
        default=["all"],
        help="named Qwen TP2 shape(s); default: all five",
    )
    parser.add_argument(
        "--m",
        nargs="+",
        type=int,
        default=list(DEFAULT_M),
        help="prefill M values used with --shape",
    )
    parser.add_argument(
        "--point",
        nargs=3,
        type=int,
        metavar=("N", "K", "M"),
        help="run one explicit aligned N K M point; overrides --shape and --m",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--iterations",
        type=int,
        help="timed launches per round; default depends on M",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="alternating A/B timing rounds; must be at least five",
    )
    parser.add_argument(
        "--pack-repeats",
        type=int,
        default=5,
        help="one-time pack timing samples after JIT warmup",
    )
    parser.add_argument(
        "--weight-scale-dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="use the same B-scale dtype for all three GEMMs",
    )
    parser.add_argument("--seed", type=int, default=7301)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error("--repeats must be at least 5 for alternating verification")
    if args.pack_repeats < 1:
        parser.error("--pack-repeats must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    return args


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    if not current_platform.is_rocm():
        raise RuntimeError("this benchmark requires ROCm")

    device = torch.device(args.device)
    torch.accelerator.set_device_index(device)
    properties = torch.cuda.get_device_properties(device)
    arch = getattr(properties, "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"packed-B prototype requires gfx1201, got {arch!r}")

    fp8_dtype = current_platform.fp8_dtype()
    points = _resolve_points(args)
    report: dict[str, Any] = {
        "metadata": {
            "device": properties.name,
            "arch": arch,
            "fp8_dtype": str(fp8_dtype),
            "pack_layout": "[N/16,K/32,2,16(N),16(K)]",
            "target_tflops": TARGET_TFLOPS,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "pack_repeats": args.pack_repeats,
            "weight_scale_dtype": args.weight_scale_dtype,
            "seed": args.seed,
        },
        "results": [],
    }

    print(
        "      M       N      K  padded_TF  contiguous_TF  packed_TF  "
        "vs_padded  vs_contig  correct"
    )
    for n, k, m in points:
        row = _run_point(n, k, m, args, device, fp8_dtype)
        report["results"].append(row)
        padded = row["padded_vs_packed"]
        contiguous = row["contiguous_vs_packed"]
        correct = row["correctness"]["packed_vs_contiguous"]["allclose"]
        print(
            f"{m:7d} {n:7d} {k:6d} "
            f"{padded['baseline_tflops']:10.2f} "
            f"{contiguous['baseline_tflops']:13.2f} "
            f"{padded['candidate_tflops']:9.2f} "
            f"{padded['speedup']:9.3f}x "
            f"{contiguous['speedup']:9.3f}x {str(correct):>8s}"
        )
        torch.cuda.empty_cache()

    report["summary"] = _summary(report["results"])
    summary = report["summary"]
    print(
        "summary: "
        f"packed={summary['packed_weighted_tflops']:.2f} TFLOP/s, "
        f"padded={summary['padded_weighted_tflops']:.2f} TFLOP/s, "
        f"geomean={summary['packed_geomean_speedup_vs_padded']:.3f}x, "
        f"minimum={summary['minimum_speedup_vs_padded']:.3f}x, "
        f"meets_220={summary['packed_meets_220_tflops']}"
    )

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
