#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Direct-JIT BM128 block-FP8 scalar-B-scale experiment for gfx1201.

This benchmark bypasses the production BM<=64 scalar-scale guard and never
updates a tuning JSON.  It fixes the candidate geometry at 128x128x128 with
eight warps, then sweeps only matrix_instr_nonkdim, waves_per_eu, kpack and
SCALAR_B_SCALE around each shape/M production baseline.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton

SHAPES = [
    (17408, 5120),
    (5120, 8704),
    (8192, 5120),
    (7168, 5120),
    (5120, 3072),
]
BLOCK = 128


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
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
        "fmac_instructions": len(re.findall(r"\bv_fmac_f32\b", asm)),
        "mul_instructions": len(re.findall(r"\bv_mul_f32\b", asm)),
    }


def _launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
    scalar_b_scale: bool,
    opaque_combined_scale: bool = False,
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
        SCALAR_B_SCALE=scalar_b_scale,
        OPAQUE_COMBINED_SCALE=opaque_combined_scale,
        **config,
    )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _time_ms(
    fn,
    warmup: int,
    iterations: int,
    repeats: int,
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


def _time_pair(
    baseline_fn,
    candidate_fn,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline_fn()
        candidate_fn()
    torch.accelerator.synchronize()
    baseline_raw = []
    candidate_raw = []

    def one(fn) -> float:
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(one(candidate_fn))
            baseline_raw.append(one(baseline_fn))
        else:
            baseline_raw.append(one(baseline_fn))
            candidate_raw.append(one(candidate_fn))
    baseline_median = statistics.median(baseline_raw)
    candidate_median = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_median_ms": baseline_median,
        "candidate_median_ms": candidate_median,
        "speedup": baseline_median / candidate_median,
    }


def _production_config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(configs[min(configs, key=lambda anchor: abs(anchor - m))])


def _candidate_configs(group_m: int) -> list[dict[str, Any]]:
    configs = []
    for matrix_instr, waves_per_eu, kpack, scalar, opaque in itertools.product(
        (0, 16), (0, 2), (1, 2), (False, True), (False, True)
    ):
        if opaque and not scalar:
            continue
        configs.append(
            {
                "kernel_config": {
                    "BLOCK_SIZE_M": 128,
                    "BLOCK_SIZE_N": 128,
                    "BLOCK_SIZE_K": 128,
                    "GROUP_SIZE_M": group_m,
                    "num_warps": 8,
                    "num_stages": 1,
                    "matrix_instr_nonkdim": matrix_instr,
                    "waves_per_eu": waves_per_eu,
                    "kpack": kpack,
                    "num_ctas": 1,
                },
                "scalar_b_scale": scalar,
                "opaque_combined_scale": opaque,
            }
        )
    return configs


def _sample_error(
    output: torch.Tensor,
    reference: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> dict[str, Any]:
    actual = output.index_select(0, rows).index_select(1, cols).float()
    expected = reference.index_select(0, rows).index_select(1, cols).float()
    diff = (actual - expected).abs()
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "allclose": bool(torch.allclose(actual, expected, rtol=0.03, atol=2e-3)),
        "nan_count": int(torch.isnan(actual).sum().item()),
    }


def _make_fp8(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(dtype)


def run_shape(
    n: int,
    k: int,
    m: int,
    args: argparse.Namespace,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    a = _make_fp8((m, k), fp8_dtype)
    b = _make_fp8((n, k), fp8_dtype)
    a_scale = torch.empty(
        (m, k // BLOCK), device="cuda", dtype=torch.float32
    ).uniform_(0.005, 0.02)
    # Qwen3.6-27B-FP8 serializes block weight scales as BF16.  Keep the dtype
    # selectable so an FP32-scale experiment cannot silently be interpreted
    # as representative of the production checkpoint.
    weight_scale_dtype = {
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.weight_scale_dtype]
    b_scale = torch.empty(
        (n // BLOCK, k // BLOCK), device="cuda", dtype=torch.float32
    ).uniform_(0.005, 0.02).to(weight_scale_dtype)
    baseline_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    candidate_output = torch.empty_like(baseline_output)

    baseline_config = _production_config(n, k, m)
    baseline_scalar = (
        baseline_config["BLOCK_SIZE_M"] <= BLOCK
        and baseline_config["BLOCK_SIZE_N"] <= BLOCK
        and baseline_config["BLOCK_SIZE_M"] <= 64
    )
    baseline_compiled = _launch(
        a,
        b,
        a_scale,
        b_scale,
        baseline_output,
        baseline_config,
        baseline_scalar,
    )
    torch.accelerator.synchronize()
    baseline_timing = _time_ms(
        lambda: _launch(
            a,
            b,
            a_scale,
            b_scale,
            baseline_output,
            baseline_config,
            baseline_scalar,
        ),
        args.warmup,
        args.iterations,
        args.repeats,
    )
    baseline_timing["tflops"] = (
        2.0 * m * n * k / (baseline_timing["median_ms"] * 1.0e9)
    )

    rows = torch.linspace(0, m - 1, 16, device="cuda", dtype=torch.long)
    cols = torch.linspace(0, n - 1, 32, device="cuda", dtype=torch.long)
    group_m = int(baseline_config.get("GROUP_SIZE_M", 8))
    candidates = []
    for entry in _candidate_configs(group_m):
        config = entry["kernel_config"]
        scalar = entry["scalar_b_scale"]
        opaque = entry["opaque_combined_scale"]
        result: dict[str, Any] = {
            "kernel_config": config,
            "scalar_b_scale": scalar,
            "opaque_combined_scale": opaque,
        }
        try:
            compiled = _launch(
                a,
                b,
                a_scale,
                b_scale,
                candidate_output,
                config,
                scalar,
                opaque,
            )
            torch.accelerator.synchronize()
            result["resources"] = _resources(compiled)
            result["error"] = _sample_error(
                candidate_output, baseline_output, rows, cols
            )
            if not result["error"]["allclose"]:
                raise RuntimeError(f"sample mismatch: {result['error']}")
            timing = _time_ms(
                lambda config=config, scalar=scalar: _launch(
                    a,
                    b,
                    a_scale,
                    b_scale,
                    candidate_output,
                    config,
                    scalar,
                    opaque,
                ),
                args.warmup,
                args.iterations,
                args.repeats,
            )
            timing["tflops"] = 2.0 * m * n * k / (timing["median_ms"] * 1.0e9)
            timing["speedup_vs_initial_baseline"] = (
                baseline_timing["median_ms"] / timing["median_ms"]
            )
            result["timing"] = timing
        except Exception as exc:
            result["error_message"] = f"{type(exc).__name__}: {exc}"
        candidates.append(result)

    valid = [candidate for candidate in candidates if "timing" in candidate]
    best = min(valid, key=lambda candidate: candidate["timing"]["median_ms"])
    best_config = best["kernel_config"]
    best_scalar = best["scalar_b_scale"]
    best_opaque = best["opaque_combined_scale"]
    verification = _time_pair(
        lambda: _launch(
            a,
            b,
            a_scale,
            b_scale,
            baseline_output,
            baseline_config,
            baseline_scalar,
        ),
        lambda: _launch(
            a,
            b,
            a_scale,
            b_scale,
            candidate_output,
            best_config,
            best_scalar,
            best_opaque,
        ),
        args.verify_warmup,
        args.verify_iterations,
        args.verify_repeats,
    )
    verification["accepted"] = verification["speedup"] >= 1.03

    result = {
        "M": m,
        "N": n,
        "K": k,
        "baseline": {
            "kernel_config": baseline_config,
            "scalar_b_scale": baseline_scalar,
            "resources": _resources(baseline_compiled),
            "timing": baseline_timing,
        },
        "candidates": candidates,
        "best_candidate": {
            "kernel_config": best_config,
            "scalar_b_scale": best_scalar,
            "opaque_combined_scale": best_opaque,
            "resources": best["resources"],
            "error": best["error"],
            "initial_timing": best["timing"],
            "verification": verification,
        },
    }
    del a, b, a_scale, b_scale, baseline_output, candidate_output
    torch.accelerator.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, nargs="+", default=[4608, 8192])
    parser.add_argument(
        "--shape",
        type=int,
        nargs=2,
        action="append",
        metavar=("N", "K"),
        help="restrict the sweep to one or more production (N, K) shapes",
    )
    parser.add_argument(
        "--weight-scale-dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="match the serialized Qwen checkpoint by default",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify-warmup", type=int, default=5)
    parser.add_argument("--verify-iterations", type=int, default=10)
    parser.add_argument("--verify-repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if any(m <= 0 or m % 128 for m in args.m):
        parser.error("all M values must be positive multiples of 128")
    counts = (
        args.iterations,
        args.repeats,
        args.verify_iterations,
        args.verify_repeats,
    )
    if min(counts) <= 0:
        parser.error("iteration and repeat counts must be positive")
    return args


def main() -> None:
    args = parse_args()
    if not current_platform.is_rocm():
        raise RuntimeError("this benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("this benchmark is specialized for Radeon R9700")
    torch.manual_seed(args.seed)
    fp8_dtype = current_platform.fp8_dtype()
    report = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "dtype": str(fp8_dtype),
            "weight_scale_dtype": args.weight_scale_dtype,
            "search": {
                "geometry": "BM128_BN128_BK128_8warps_stage1",
                "matrix_instr_nonkdim": [0, 16],
                "waves_per_eu": [0, 2],
                "kpack": [1, 2],
                "scalar_b_scale": [False, True],
                "opaque_combined_scale": [False, True],
            },
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "verify_iterations": args.verify_iterations,
            "verify_repeats": args.verify_repeats,
        },
        "results": [],
    }
    shapes = [tuple(shape) for shape in args.shape] if args.shape else SHAPES
    unknown_shapes = sorted(set(shapes) - set(SHAPES))
    if unknown_shapes:
        raise ValueError(f"unknown Qwen TP2 shapes: {unknown_shapes}")
    for n, k in shapes:
        for m in args.m:
            print(f"sweeping M={m} N={n} K={k}", flush=True)
            result = run_shape(n, k, m, args, fp8_dtype)
            report["results"].append(result)
            best = result["best_candidate"]
            print(
                f"best speedup={best['verification']['speedup']:.4f} "
                f"accepted={best['verification']['accepted']} "
                f"scalar={best['scalar_b_scale']} "
                f"config={best['kernel_config']}",
                flush=True,
            )
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
