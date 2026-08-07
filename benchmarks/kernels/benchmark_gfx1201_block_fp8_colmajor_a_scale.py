#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A/B row-major and column-major activation scales for gfx1201 block FP8.

This benchmark launches the production Triton block-FP8 kernel with the
production per-shape tuning configuration.  The two paths differ only in the
physical layout of the FP32 activation scales:

* row-major:    shape ``[M, K // 128]``, strides ``[K // 128, 1]``;
* column-major: shape ``[M, K // 128]``, strides ``[1, M]``.

Weight scales default to BF16 to match Qwen3.6-27B-FP8 checkpoints.  The script
checks every output element, records compiler resources for both
specializations, alternates timing order in paired rounds, and can include the
row-to-column materialization cost on every candidate launch.  It never
modifies the production tuning JSON files.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from vllm import envs
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton


BLOCK = 128
DEFAULT_M = (512, 4608, 8192)
SHAPE_COUNTS = {
    (17408, 5120): 64,  # MLP gate_up, every layer
    (5120, 8704): 64,  # MLP down, every layer
    (8192, 5120): 48,  # GDN qkvz
    (7168, 5120): 16,  # Full-attention qkv + gate
    (5120, 3072): 64,  # TP2 attention/GDN output projection
}


def _production_config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    anchor = min(configs, key=lambda value: abs(value - m))
    return {**configs[anchor], "anchor_m": anchor}


def _uses_scalar_b_scale(config: dict[str, Any]) -> bool:
    return (
        envs.VLLM_ROCM_GFX1201_BLOCK_FP8_SCALAR_B_SCALE
        and config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= BLOCK
        and BLOCK % config["BLOCK_SIZE_N"] == 0
    )


def _launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    launch_config = {key: value for key, value in config.items() if key != "anchor_m"}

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
        EVEN_M=m % launch_config["BLOCK_SIZE_M"] == 0,
        EVEN_N=n % launch_config["BLOCK_SIZE_N"] == 0,
        EVEN_K=k % launch_config["BLOCK_SIZE_K"] == 0,
        CONTIGUOUS_FAST_PATH=envs.VLLM_ROCM_GFX1201_BLOCK_FP8_FASTPATH,
        SCALAR_B_SCALE=_uses_scalar_b_scale(launch_config),
        OPAQUE_COMBINED_SCALE=False,
        **launch_config,
    )


def _make_fp8(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    # Small exactly representable values keep correctness comparisons stable.
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(dtype)


def _column_major_copy(row_major: torch.Tensor) -> torch.Tensor:
    m, _ = row_major.shape
    # Match the production prototype exactly: transpose, materialize the
    # physical [groups, M] buffer, then expose its [M, groups] view.
    result = row_major.T.contiguous().T
    if result.shape != row_major.shape or result.stride() != (1, m):
        raise AssertionError(
            f"invalid column-major scale layout: shape={result.shape}, "
            f"stride={result.stride()}"
        )
    return result


def _resource_metadata(compiled: Any) -> dict[str, Any]:
    metadata = compiled.metadata
    asm = compiled.asm.get("amdgcn", "")

    def find_int(pattern: str) -> int | None:
        match = re.search(pattern, asm)
        return int(match.group(1)) if match else None

    return {
        "vgpr": find_int(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": find_int(r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds_bytes": find_int(r"\.amdhsa_group_segment_fixed_size (\d+)"),
        "private_segment_bytes": find_int(
            r"\.amdhsa_private_segment_fixed_size (\d+)"
        ),
        "scratch_load_instructions": len(re.findall(r"\bscratch_load", asm)),
        "scratch_store_instructions": len(re.findall(r"\bscratch_store", asm)),
        "num_warps": getattr(metadata, "num_warps", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
        "shared_bytes": getattr(metadata, "shared", None),
    }


def _time_ms(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / iterations


def _default_iterations(m: int) -> int:
    if m <= 512:
        return 10
    if m <= 4608:
        return 3
    return 2


def _full_error(
    reference: torch.Tensor,
    candidate: torch.Tensor,
    *,
    chunk_rows: int,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        raise AssertionError(
            f"output shapes differ: {reference.shape=} {candidate.shape=}"
        )

    total = reference.numel()
    exact_mismatches = 0
    tolerance_mismatches = 0
    nonfinite_reference = 0
    nonfinite_candidate = 0
    max_abs_error = 0.0
    max_rel_error = 0.0
    sum_abs_error = 0.0
    sum_abs_reference = 0.0

    for row_start in range(0, reference.shape[0], chunk_rows):
        row_end = min(row_start + chunk_rows, reference.shape[0])
        ref = reference[row_start:row_end].float()
        got = candidate[row_start:row_end].float()
        finite_ref = torch.isfinite(ref)
        finite_got = torch.isfinite(got)
        finite = finite_ref & finite_got
        abs_error = torch.abs(ref - got)
        rel_error = abs_error / ref.abs().clamp_min(1e-5)
        close = torch.isclose(ref, got, rtol=rtol, atol=atol) & finite

        exact_mismatches += int(torch.count_nonzero(ref != got).item())
        tolerance_mismatches += int(torch.count_nonzero(~close).item())
        nonfinite_reference += int(torch.count_nonzero(~finite_ref).item())
        nonfinite_candidate += int(torch.count_nonzero(~finite_got).item())
        max_abs_error = max(max_abs_error, float(abs_error.max().item()))
        max_rel_error = max(max_rel_error, float(rel_error.max().item()))
        sum_abs_error += float(abs_error.double().sum().item())
        sum_abs_reference += float(ref.abs().double().sum().item())

    mean_abs_error = sum_abs_error / total
    relative_l1_error = sum_abs_error / max(sum_abs_reference, 1e-30)
    return {
        "elements": total,
        "exact_equal": exact_mismatches == 0,
        "allclose": tolerance_mismatches == 0,
        "exact_mismatches": exact_mismatches,
        "exact_mismatch_ratio": exact_mismatches / total,
        "tolerance_mismatches": tolerance_mismatches,
        "tolerance_mismatch_ratio": tolerance_mismatches / total,
        "nonfinite_reference": nonfinite_reference,
        "nonfinite_candidate": nonfinite_candidate,
        "max_abs_error": max_abs_error,
        "mean_abs_error": mean_abs_error,
        "max_rel_error": max_rel_error,
        "relative_l1_error": relative_l1_error,
        "rtol": rtol,
        "atol": atol,
    }


def _paired_times(
    row_fn: Callable[[], Any],
    column_fn: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for index in range(warmup):
        if index % 2 == 0:
            row_fn()
            column_fn()
        else:
            column_fn()
            row_fn()
    torch.accelerator.synchronize()

    row_ms: list[float] = []
    column_ms: list[float] = []
    orders: list[str] = []
    for repeat in range(repeats):
        if repeat % 2 == 0:
            orders.append("row,column")
            row_ms.append(_time_ms(row_fn, iterations))
            column_ms.append(_time_ms(column_fn, iterations))
        else:
            orders.append("column,row")
            column_ms.append(_time_ms(column_fn, iterations))
            row_ms.append(_time_ms(row_fn, iterations))

    paired_speedups = [row / column for row, column in zip(row_ms, column_ms)]
    row_median = statistics.median(row_ms)
    column_median = statistics.median(column_ms)
    return {
        "iterations_per_sample": iterations,
        "orders": orders,
        "row_ms": row_ms,
        "column_ms": column_ms,
        "row_median_ms": row_median,
        "column_median_ms": column_median,
        "median_ratio_speedup": row_median / column_median,
        "paired_speedups": paired_speedups,
        "paired_median_speedup": statistics.median(paired_speedups),
    }


def _run_point(
    m: int,
    n: int,
    k: int,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    args: argparse.Namespace,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    a = _make_fp8((m, k), fp8_dtype)
    a_scale_row = torch.empty(
        (m, k // BLOCK), device="cuda", dtype=torch.float32
    ).uniform_(0.005, 0.02)
    a_scale_column = _column_major_copy(a_scale_row)
    if not torch.equal(a_scale_row, a_scale_column):
        raise AssertionError("column-major activation scales changed logical values")

    row_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    column_output = torch.empty_like(row_output)
    config = _production_config(n, k, m)

    row_fn = lambda: _launch(a, b, a_scale_row, b_scale, row_output, config)
    if args.include_materialization:

        def column_fn():
            dynamic_column_scale = _column_major_copy(a_scale_row)
            return _launch(
                a,
                b,
                dynamic_column_scale,
                b_scale,
                column_output,
                config,
            )
    else:
        column_fn = lambda: _launch(
            a, b, a_scale_column, b_scale, column_output, config
        )

    # These first launches JIT both stride specializations and populate outputs.
    row_compiled = row_fn()
    column_compiled = column_fn()
    torch.accelerator.synchronize()
    correctness = _full_error(
        row_output,
        column_output,
        chunk_rows=args.error_chunk_rows,
        rtol=args.rtol,
        atol=args.atol,
    )

    iterations = args.iterations or _default_iterations(m)
    timing = _paired_times(
        row_fn,
        column_fn,
        warmup=args.warmup,
        iterations=iterations,
        repeats=args.repeats,
    )
    speedup = timing["paired_median_speedup"]
    flops = 2.0 * m * n * k
    row_tflops = flops / (timing["row_median_ms"] / 1000.0) / 1e12
    column_tflops = flops / (timing["column_median_ms"] / 1000.0) / 1e12
    valid = correctness["allclose"]
    accepted = valid and speedup >= args.min_speedup

    result = {
        "M": m,
        "N": n,
        "K": k,
        "shape_count": SHAPE_COUNTS[(n, k)],
        "config": config,
        "activation_scale": {
            "dtype": str(a_scale_row.dtype),
            "shape": list(a_scale_row.shape),
            "row_major_stride": list(a_scale_row.stride()),
            "column_major_stride": list(a_scale_column.stride()),
            "logical_values_equal": True,
            "materialized_each_launch": args.include_materialization,
        },
        "weight_scale_dtype": str(b_scale.dtype),
        "correctness": correctness,
        "timing": timing,
        "row_tflops": row_tflops,
        "column_tflops": column_tflops,
        "speedup": speedup,
        "accepted": accepted,
        "resources": {
            "row_major": _resource_metadata(row_compiled),
            "column_major": _resource_metadata(column_compiled),
        },
    }
    print(
        f"M={m:5d} N={n:5d} K={k:4d} "
        f"row={row_tflops:7.2f} TF/s col={column_tflops:7.2f} TF/s "
        f"speedup={speedup:.3f}x exact={correctness['exact_equal']} "
        f"allclose={valid} accepted={accepted}"
    )

    del (
        a,
        a_scale_row,
        a_scale_column,
        row_output,
        column_output,
    )
    return result


def _weighted_summary(
    results: list[dict[str, Any]], args: argparse.Namespace
) -> dict[str, Any]:
    per_m = []
    for m in sorted({result["M"] for result in results}):
        points = [result for result in results if result["M"] == m]
        total_flops = sum(
            result["shape_count"] * 2.0 * result["M"] * result["N"] * result["K"]
            for result in points
        )
        row_seconds = sum(
            result["shape_count"] * result["timing"]["row_median_ms"] / 1000.0
            for result in points
        )
        column_seconds = sum(
            result["shape_count"]
            * result["timing"]["column_median_ms"]
            / 1000.0
            for result in points
        )
        min_speedup = min(result["speedup"] for result in points)
        all_correct = all(result["correctness"]["allclose"] for result in points)
        speedup = row_seconds / column_seconds
        per_m.append(
            {
                "M": m,
                "row_weighted_tflops": total_flops / row_seconds / 1e12,
                "column_weighted_tflops": total_flops / column_seconds / 1e12,
                "speedup": speedup,
                "minimum_point_speedup": min_speedup,
                "all_correct": all_correct,
                "accepted": (
                    all_correct
                    and speedup >= args.min_speedup
                    and min_speedup >= 1.0 - args.max_regression
                ),
            }
        )

    # Context frequencies are not known, so each requested M contributes one
    # scenario while shape_count continues to represent layer call frequency.
    all_row_seconds = sum(
        result["shape_count"] * result["timing"]["row_median_ms"] / 1000.0
        for result in results
    )
    all_column_seconds = sum(
        result["shape_count"] * result["timing"]["column_median_ms"] / 1000.0
        for result in results
    )
    all_flops = sum(
        result["shape_count"] * 2.0 * result["M"] * result["N"] * result["K"]
        for result in results
    )
    all_correct = all(result["correctness"]["allclose"] for result in results)
    minimum_point_speedup = min(result["speedup"] for result in results)
    overall_speedup = all_row_seconds / all_column_seconds
    overall = {
        "m_weighting": "each requested M is one scenario",
        "row_weighted_tflops": all_flops / all_row_seconds / 1e12,
        "column_weighted_tflops": all_flops / all_column_seconds / 1e12,
        "speedup": overall_speedup,
        "minimum_point_speedup": minimum_point_speedup,
        "all_correct": all_correct,
        "accepted": (
            all_correct
            and overall_speedup >= args.min_speedup
            and minimum_point_speedup >= 1.0 - args.max_regression
        ),
    }
    return {"per_m": per_m, "overall": overall}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="A/B row-major vs column-major FP32 activation scales on gfx1201"
    )
    parser.add_argument("--m", nargs="+", type=int, default=list(DEFAULT_M))
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        action="append",
        metavar=("N", "K"),
        help="limit the run to one or more production weight shapes",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument(
        "--iterations",
        type=int,
        help="launches per timing sample; defaults are selected from M",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="paired alternating timing rounds (default: 7)",
    )
    parser.add_argument(
        "--weight-scale-dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="BF16 matches the Qwen3.6-27B-FP8 checkpoint",
    )
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--atol", type=float, default=1e-5)
    parser.add_argument("--error-chunk-rows", type=int, default=256)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--max-regression", type=float, default=0.03)
    parser.add_argument(
        "--include-materialization",
        action="store_true",
        help=(
            "include the row-to-column transpose-copy on every candidate "
            "launch, matching the env-gated production prototype"
        ),
    )
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.iterations is not None and args.iterations < 1:
        parser.error("--iterations must be positive")
    if args.error_chunk_rows < 1:
        parser.error("--error-chunk-rows must be positive")
    if args.min_speedup < 1.0:
        parser.error("--min-speedup must be at least 1.0")
    if not 0.0 <= args.max_regression < 1.0:
        parser.error("--max-regression must be in [0, 1)")
    return args


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    torch.cuda.set_device(args.device_index)
    properties = torch.cuda.get_device_properties(args.device_index)
    arch = getattr(properties, "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"requires gfx1201, got {arch!r}")
    fp8_dtype = current_platform.fp8_dtype()
    if fp8_dtype != torch.float8_e4m3fn:
        raise RuntimeError(
            "validated Qwen checkpoint requires torch.float8_e4m3fn, "
            f"got {fp8_dtype}"
        )

    shapes = (
        [tuple(shape) for shape in args.shape]
        if args.shape
        else list(SHAPE_COUNTS)
    )
    unknown_shapes = [shape for shape in shapes if shape not in SHAPE_COUNTS]
    if unknown_shapes:
        raise ValueError(f"shapes have no production call weight: {unknown_shapes}")

    torch.manual_seed(args.seed)
    results = []
    weight_scale_dtype = (
        torch.bfloat16 if args.weight_scale_dtype == "bf16" else torch.float32
    )
    for n, k in shapes:
        b = _make_fp8((n, k), fp8_dtype)
        b_scale = torch.empty(
            (n // BLOCK, k // BLOCK), device="cuda", dtype=torch.float32
        ).uniform_(0.005, 0.02)
        b_scale = b_scale.to(weight_scale_dtype)
        for m in sorted(set(args.m)):
            results.append(_run_point(m, n, k, b, b_scale, args, fp8_dtype))
        del b, b_scale
        torch.cuda.empty_cache()

    weighted = _weighted_summary(results, args)
    for row in weighted["per_m"]:
        print(
            f"weighted M={row['M']}: {row['row_weighted_tflops']:.2f} -> "
            f"{row['column_weighted_tflops']:.2f} TF/s "
            f"({row['speedup']:.3f}x, min={row['minimum_point_speedup']:.3f}x, "
            f"accepted={row['accepted']})"
        )
    overall = weighted["overall"]
    print(
        f"overall: {overall['row_weighted_tflops']:.2f} -> "
        f"{overall['column_weighted_tflops']:.2f} TF/s "
        f"({overall['speedup']:.3f}x, min={overall['minimum_point_speedup']:.3f}x, "
        f"accepted={overall['accepted']})"
    )

    report_args = dict(vars(args))
    report_args["json_output"] = (
        str(args.json_output) if args.json_output is not None else None
    )
    report = {
        "metadata": {
            "device": properties.name,
            "arch": arch,
            "fp8_dtype": str(fp8_dtype),
            "block_shape": [BLOCK, BLOCK],
            "activation_scale_dtype": "torch.float32",
            "weight_scale_dtype": str(weight_scale_dtype),
            "fastpath": envs.VLLM_ROCM_GFX1201_BLOCK_FP8_FASTPATH,
            "scalar_b_scale": envs.VLLM_ROCM_GFX1201_BLOCK_FP8_SCALAR_B_SCALE,
            "shape_counts": {
                f"N={n},K={k}": count for (n, k), count in SHAPE_COUNTS.items()
            },
        },
        "args": report_args,
        "results": results,
        "weighted": weighted,
    }
    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
