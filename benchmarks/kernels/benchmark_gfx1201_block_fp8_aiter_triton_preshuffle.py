#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Screen AITER's Triton B-preshuffle block-FP8 GEMM on gfx1201.

This benchmark is intentionally isolated from vLLM dispatch.  It compares the
current production 128x128 block-FP8 Triton GEMM with AITER's Triton
``gemm_a8w8_blockscale_preshuffle`` implementation.  The weight transform is a
one-time model-load operation.  Dynamic activation-scale layout conversion is
reported both separately and as part of the candidate end-to-end timing.

No tuning JSON or runtime default is modified by this script.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

BLOCK = 128
SHAPE_COUNTS = {
    (17408, 5120): 64,
    (5120, 8704): 64,
    (8192, 5120): 48,
    (7168, 5120): 16,
    (5120, 3072): 64,
}


def _csv_ints(value: str) -> list[int]:
    try:
        result = [int(item) for item in value.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not result:
        raise argparse.ArgumentTypeError("at least one integer is required")
    return result


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _event_time_ms(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _paired_time(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()

    baseline_raw: list[float] = []
    candidate_raw: list[float] = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(_event_time_ms(candidate, iterations))
            baseline_raw.append(_event_time_ms(baseline, iterations))
        else:
            baseline_raw.append(_event_time_ms(baseline, iterations))
            candidate_raw.append(_event_time_ms(candidate, iterations))
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_median_ms": baseline_ms,
        "candidate_median_ms": candidate_ms,
        "baseline_p95_ms": _percentile(baseline_raw, 0.95),
        "candidate_p95_ms": _percentile(candidate_raw, 0.95),
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "speedup": baseline_ms / candidate_ms,
    }


def _activation_scale_preshuffle(scale: torch.Tensor) -> torch.Tensor:
    """Return the physical column-major scale layout AITER expects."""
    return scale.transpose(0, 1).contiguous().view_as(scale)


def _make_fp8(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device=device, dtype=torch.int8).to(
        torch.float8_e4m3fn
    )


def _sample_error(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    rows = torch.linspace(
        0,
        reference.shape[0] - 1,
        min(32, reference.shape[0]),
        device=reference.device,
    ).long()
    columns = torch.linspace(
        0,
        reference.shape[1] - 1,
        min(128, reference.shape[1]),
        device=reference.device,
    ).long()
    ref = reference.index_select(0, rows).index_select(1, columns).float()
    got = candidate.index_select(0, rows).index_select(1, columns).float()
    finite = torch.isfinite(ref) & torch.isfinite(got)
    abs_error = (ref - got).abs()
    relative_error = abs_error / ref.abs().clamp_min(1.0e-5)
    close = torch.isclose(ref, got, rtol=1.0e-2, atol=1.0e-2) & finite
    return {
        "sample_elements": ref.numel(),
        "all_finite": bool(finite.all().item()),
        "mismatch_fraction": float((~close).float().mean().item()),
        "max_abs_error": float(abs_error.max().item()),
        "mean_abs_error": float(abs_error.mean().item()),
        "max_relative_error": float(relative_error.max().item()),
    }


def _candidate_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for block_m in args.block_ms:
        for block_n in args.block_ns:
            for group_m in args.group_ms:
                for num_warps in args.num_warps:
                    for num_stages in args.num_stages:
                        for waves_per_eu in args.waves_per_eu:
                            for kpack in args.kpack:
                                configs.append(
                                    {
                                        "BLOCK_SIZE_M": block_m,
                                        "BLOCK_SIZE_N": block_n,
                                        "BLOCK_SIZE_K": BLOCK,
                                        "GROUP_SIZE_M": group_m,
                                        "num_warps": num_warps,
                                        "num_stages": num_stages,
                                        "waves_per_eu": waves_per_eu,
                                        "matrix_instr_nonkdim": 16,
                                        "cache_modifier": (
                                            ".cg" if args.cache_modifier == "cg" else None
                                        ),
                                        "NUM_KSPLIT": 1,
                                        "kpack": kpack,
                                    }
                                )
    return configs


def _screen_point(
    m: int,
    n: int,
    k: int,
    config: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale_preshuffle,
    )
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        w8a8_triton_block_scaled_mm,
    )

    torch.manual_seed(args.seed + m + n + k)
    activation = _make_fp8((m, k), device)
    weight = _make_fp8((n, k), device)
    if args.baseline_padding:
        # Match vLLM's normal ROCm logical weight view with K+256 allocation.
        weight = torch.nn.functional.pad(weight, (0, 256))[..., :-256]
    activation_scale = torch.empty(
        (m, k // BLOCK), device=device, dtype=torch.float32
    ).uniform_(0.005, 0.02)
    # Match the checkpoint rather than silently promoting weight scales to FP32.
    weight_scale = torch.empty(
        (n // BLOCK, k // BLOCK), device=device, dtype=torch.float32
    ).uniform_(0.005, 0.02).to(torch.bfloat16)

    pack_start = torch.Event(enable_timing=True)
    pack_end = torch.Event(enable_timing=True)
    pack_start.record()
    packed_weight = shuffle_weight(weight.contiguous(), layout=(16, 16))
    pack_end.record()
    pack_end.synchronize()
    pack_ms = pack_start.elapsed_time(pack_end)
    packed_weight = packed_weight.reshape(n // 16, k * 16)
    prepared_scale = _activation_scale_preshuffle(activation_scale)

    def baseline() -> torch.Tensor:
        return w8a8_triton_block_scaled_mm(
            activation,
            weight,
            activation_scale,
            weight_scale,
            [BLOCK, BLOCK],
            torch.bfloat16,
        )

    def candidate_prepared() -> torch.Tensor:
        return gemm_a8w8_blockscale_preshuffle(
            activation,
            packed_weight,
            prepared_scale,
            weight_scale,
            dtype=torch.bfloat16,
            config=dict(config),
            is_x_scale_tranposed=True,
        )

    def candidate_current_e2e() -> torch.Tensor:
        current_scale = _activation_scale_preshuffle(activation_scale)
        return gemm_a8w8_blockscale_preshuffle(
            activation,
            packed_weight,
            current_scale,
            weight_scale,
            dtype=torch.bfloat16,
            config=dict(config),
            is_x_scale_tranposed=True,
        )

    reference = baseline()
    candidate = candidate_prepared()
    torch.accelerator.synchronize()
    correctness = _sample_error(reference, candidate)
    del reference, candidate

    prepared_timing = _paired_time(
        baseline,
        candidate_prepared,
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    current_e2e_timing = _paired_time(
        baseline,
        candidate_current_e2e,
        warmup=args.warmup,
        iterations=args.iterations,
        repeats=args.repeats,
    )
    layout_raw = [
        _event_time_ms(lambda: _activation_scale_preshuffle(activation_scale), 1)
        for _ in range(args.repeats)
    ]
    flop = 2.0 * m * n * k
    return {
        "M": m,
        "N": n,
        "K": k,
        "shape_count": SHAPE_COUNTS[(n, k)],
        "config": config,
        "correctness": correctness,
        "weight_pack_once_ms": pack_ms,
        "weight_bytes": weight.nbytes,
        "packed_weight_bytes": packed_weight.nbytes,
        "activation_scale_layout_ms": {
            "median": statistics.median(layout_raw),
            "raw": layout_raw,
        },
        "prepared_timing": prepared_timing,
        "current_e2e_timing": current_e2e_timing,
        "baseline_tflops": flop / (prepared_timing["baseline_median_ms"] * 1.0e9),
        "candidate_prepared_tflops": flop
        / (prepared_timing["candidate_median_ms"] * 1.0e9),
        "candidate_current_e2e_tflops": flop
        / (current_e2e_timing["candidate_median_ms"] * 1.0e9),
        "correctness_passes": correctness["all_finite"]
        and correctness["mismatch_fraction"] <= args.max_mismatch_fraction,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        action="append",
        metavar=("N", "K"),
        help="repeatable TP2 weight shape; defaults to all five production shapes",
    )
    parser.add_argument("--m", type=_csv_ints, default=[512, 4608])
    parser.add_argument("--block-ms", type=_csv_ints, default=[64, 128])
    parser.add_argument("--block-ns", type=_csv_ints, default=[32, 64, 128])
    parser.add_argument("--group-ms", type=_csv_ints, default=[4])
    parser.add_argument("--num-warps", type=_csv_ints, default=[4, 8])
    parser.add_argument("--num-stages", type=_csv_ints, default=[1, 2])
    parser.add_argument("--waves-per-eu", type=_csv_ints, default=[2, 4])
    parser.add_argument("--kpack", type=_csv_ints, default=[2])
    parser.add_argument("--cache-modifier", choices=("none", "cg"), default="none")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-mismatch-fraction", type=float, default=0.01)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--no-baseline-padding",
        action="store_false",
        dest="baseline_padding",
    )
    parser.add_argument("--list-configs", action="store_true")
    args = parser.parse_args()
    if args.warmup < 0 or args.iterations <= 0 or args.repeats <= 0:
        parser.error("warmup must be non-negative; iterations/repeats must be positive")
    for value, allowed, name in (
        (args.block_ms, {32, 64, 128}, "--block-ms"),
        (args.block_ns, {16, 32, 64, 128}, "--block-ns"),
        (args.num_warps, {2, 4, 8}, "--num-warps"),
        (args.num_stages, {1, 2, 3}, "--num-stages"),
        (args.waves_per_eu, {1, 2, 4, 6, 8}, "--waves-per-eu"),
        (args.kpack, {1, 2}, "--kpack"),
    ):
        if any(item not in allowed for item in value):
            parser.error(f"unsupported value for {name}: {value}")
    return args


def main() -> None:
    args = _parse_args()
    configs = _candidate_configs(args)
    if args.list_configs:
        print(json.dumps(configs, indent=2))
        return

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"benchmark is restricted to gfx1201, got {arch!r}")
    shapes = [tuple(shape) for shape in args.shape] if args.shape else list(SHAPE_COUNTS)
    unknown = [shape for shape in shapes if shape not in SHAPE_COUNTS]
    if unknown:
        raise ValueError(f"unknown production shapes: {unknown}")

    report: dict[str, Any] = {
        "device": torch.cuda.get_device_name(device),
        "arch": arch,
        "weight_pack_in_timed_region": False,
        "activation_scale_layout_in_current_e2e": True,
        "results": [],
    }
    for n, k in shapes:
        for m in args.m:
            for config in configs:
                try:
                    row = _screen_point(m, n, k, config, args, device)
                    print(
                        f"M={m:5d} N={n:5d} K={k:5d} "
                        f"base={row['baseline_tflops']:7.2f} "
                        f"prepared={row['candidate_prepared_tflops']:7.2f} "
                        f"e2e={row['candidate_current_e2e_tflops']:7.2f} "
                        f"speedup={row['current_e2e_timing']['speedup']:.4f} "
                        f"mismatch={row['correctness']['mismatch_fraction']:.6f}"
                    )
                except Exception as exc:
                    row = {
                        "M": m,
                        "N": n,
                        "K": k,
                        "shape_count": SHAPE_COUNTS[(n, k)],
                        "config": config,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                    print(
                        f"M={m} N={n} K={k} config={config}: {row['error']}",
                        flush=True,
                    )
                report["results"].append(row)
                torch.accelerator.empty_cache()

    valid = [row for row in report["results"] if "error" not in row]
    correct = [row for row in valid if row["correctness_passes"]]
    if correct:
        best = max(correct, key=lambda row: row["current_e2e_timing"]["speedup"])
        report["summary"] = {
            "points": len(valid),
            "correct_points": len(correct),
            "best_current_e2e": {
                key: best[key]
                for key in (
                    "M",
                    "N",
                    "K",
                    "config",
                    "candidate_current_e2e_tflops",
                    "current_e2e_timing",
                )
            },
        }
    else:
        report["summary"] = {"points": len(valid), "correct_points": 0}

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
