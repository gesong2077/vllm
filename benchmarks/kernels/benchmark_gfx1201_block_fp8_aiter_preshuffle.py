#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare exact 128x128 block-FP8 AITER B-preshuffle with vLLM Triton.

This is an isolated feasibility benchmark.  It never changes vLLM's linear
kernel selection or tuning JSON files.  The weight shuffle is deliberately
performed once, outside every timed region, just as it would be during model
loading.

The AITER public dispatcher silently falls back to the non-preshuffled CK
kernel when no tuned row is found.  That is not a useful gfx1201 experiment,
so this script rejects missing or non-CKTile rows by default.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

BLOCK = 128
TARGET_TFLOPS = 230.0
SHAPE_COUNTS = {
    (17408, 5120): 64,  # fused MLP gate_up
    (5120, 8704): 64,  # MLP down
    (8192, 5120): 48,  # GDN qkvz
    (7168, 5120): 16,  # full-attention qkv+gate
    (5120, 3072): 64,  # attention/GDN output
}
DEFAULT_M = (32, 512, 2048, 4096, 4608, 8192)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _time_ms(fn: Callable[[], Any], iterations: int) -> float:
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
    iterations: int,
    repeats: int,
    warmup: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()

    baseline_raw = []
    candidate_raw = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(_time_ms(candidate, iterations))
            baseline_raw.append(_time_ms(baseline, iterations))
        else:
            baseline_raw.append(_time_ms(baseline, iterations))
            candidate_raw.append(_time_ms(candidate, iterations))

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


def _iterations(m: int, requested: int | None) -> int:
    if requested is not None:
        return requested
    if m <= 512:
        return 10
    if m <= 2048:
        return 4
    return 2


def _make_fp8(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    # Small integer inputs make exact block-scale comparisons reproducible and
    # avoid accidental FP8 saturation in the correctness screen.
    return torch.randint(-8, 9, shape, device=device, dtype=torch.int8).to(
        torch.float8_e4m3fn
    )


def _aiter_activation_scale_layout(scale: torch.Tensor) -> torch.Tensor:
    """Physical AQ layout currently expected by AITER's preshuffle wrapper."""
    return scale.transpose(0, 1).contiguous().view_as(scale)


def _sample_error(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    rows = torch.linspace(
        0, reference.shape[0] - 1, min(reference.shape[0], 32), device=reference.device
    ).long()
    cols = torch.linspace(
        0, reference.shape[1] - 1, min(reference.shape[1], 64), device=reference.device
    ).long()
    ref = reference.index_select(0, rows).index_select(1, cols).float()
    got = candidate.index_select(0, rows).index_select(1, cols).float()
    finite = torch.isfinite(ref) & torch.isfinite(got)
    close = torch.isclose(ref, got, rtol=1e-2, atol=1e-2) & finite
    abs_error = (ref - got).abs()
    rel_error = abs_error / ref.abs().clamp_min(1e-5)
    return {
        "sample_elements": ref.numel(),
        "finite": bool(finite.all().item()),
        "mismatch_ratio": float((~close).float().mean().item()),
        "max_abs_error": float(abs_error.max().item()),
        "max_rel_error": float(rel_error.max().item()),
    }


def _measure_layout_ms(scale: torch.Tensor, repeats: int) -> dict[str, Any]:
    raw = []
    for _ in range(2):
        _aiter_activation_scale_layout(scale)
    torch.accelerator.synchronize()
    for _ in range(repeats):
        raw.append(_time_ms(lambda: _aiter_activation_scale_layout(scale), 1))
    return {"median_ms": statistics.median(raw), "raw_ms": raw}


def _screen_point(
    m: int,
    n: int,
    k: int,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    import aiter
    from aiter.jit.core import AITER_CONFIGS
    from aiter.ops.gemm_op_a8w8 import get_CKGEMM_config
    from aiter.ops.shuffle import shuffle_weight
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        w8a8_triton_block_scaled_mm,
    )

    if args.candidate_mode == "prebuilt-tune":
        # The ordinary and B-preshuffle CK-Tile tune ops instantiate the same
        # kernel body; the latter merely defaults preshuffleB to true.  This
        # mode can reuse an already-built ordinary tune module for a quick
        # screen when rebuilding the dedicated module is prohibitively slow.
        config = {
            "libtype": "cktile",
            "kernelId": args.kernel_id,
            "splitK": 0,
            "source": "prebuilt ordinary CK-Tile tune module",
        }
    else:
        config = get_CKGEMM_config(
            m,
            n,
            k,
            AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE,
        )
    invalid_config = config is None or config.get("libtype") != "cktile"
    if invalid_config and (
        args.candidate_mode == "tune" or not args.allow_untuned_fallback
    ):
        raise RuntimeError(
            "AITER has no gfx1201 CKTile preshuffle row for "
            f"M={m}, N={n}, K={k}: config={config}. Run the offline tuner "
            "first, or pass --allow-untuned-fallback for diagnostics only."
        )

    torch.manual_seed(args.seed + m + n + k)
    a = _make_fp8((m, k), device)
    b = _make_fp8((n, k), device)
    if args.baseline_padding:
        # Match _maybe_pad_fp8_weight's default ROCm allocation/stride.  The
        # logical tensor remains [N,K], but its leading stride is K+256 bytes.
        b = torch.nn.functional.pad(b, (0, 256))[..., :-256]
    a_scale = torch.empty((m, k // BLOCK), device=device, dtype=torch.float32)
    b_scale_checkpoint = torch.empty(
        (n // BLOCK, k // BLOCK), device=device, dtype=torch.float32
    )
    a_scale.uniform_(0.005, 0.02)
    b_scale_checkpoint.uniform_(0.005, 0.02)
    b_scale_checkpoint = b_scale_checkpoint.to(torch.bfloat16)
    # The real checkpoint stores BF16 B scales.  Triton consumes those scales
    # directly, while AITER requires them to match FP32 activation scales.
    b_scale = b_scale_checkpoint.float()

    pack_start = torch.Event(enable_timing=True)
    pack_end = torch.Event(enable_timing=True)
    pack_start.record()
    # shuffle_weight.view() cannot consume vLLM's padded leading stride.  The
    # load-time transform must canonicalize it before creating the only
    # long-lived packed tensor.
    b_packed = shuffle_weight(b.contiguous(), layout=(16, 16))
    pack_end.record()
    pack_end.synchronize()
    pack_ms = pack_start.elapsed_time(pack_end)
    if b_packed.shape != b.shape or b_packed.dtype != b.dtype:
        raise AssertionError(
            f"preshuffle changed weight metadata: {b.shape}/{b.dtype} -> "
            f"{b_packed.shape}/{b_packed.dtype}"
        )
    if b_packed.nbytes != b.nbytes or not b_packed.is_contiguous():
        raise AssertionError("preshuffled weight must be same-size and contiguous")

    a_scale_packed = _aiter_activation_scale_layout(a_scale)

    def baseline() -> torch.Tensor:
        return w8a8_triton_block_scaled_mm(
            a,
            b,
            a_scale,
            b_scale_checkpoint,
            [BLOCK, BLOCK],
            torch.bfloat16,
        )

    def run_candidate(current_a_scale: torch.Tensor) -> torch.Tensor:
        if args.candidate_mode == "tune":
            output = torch.empty((m, n), device=device, dtype=torch.bfloat16)
            return aiter.gemm_a8w8_blockscale_bpreshuffle_cktile_tune(
                a,
                b_packed,
                current_a_scale,
                b_scale,
                output,
                int(config["kernelId"]),
                int(config.get("splitK", 0)),
                True,
            )
        if args.candidate_mode == "prebuilt-tune":
            output = torch.empty((m, n), device=device, dtype=torch.bfloat16)
            return aiter.gemm_a8w8_blockscale_cktile_tune(
                a,
                b_packed,
                current_a_scale,
                b_scale,
                output,
                int(config["kernelId"]),
                0,
                True,
            )
        return aiter.gemm_a8w8_blockscale_bpreshuffle(
            a, b_packed, current_a_scale, b_scale, dtype=torch.bfloat16
        )

    def candidate_prepared() -> torch.Tensor:
        return run_candidate(a_scale_packed)

    def candidate_current_e2e() -> torch.Tensor:
        # AQ is dynamic.  Until quantization emits the required layout directly,
        # this conversion is part of the real invocation cost.
        current_a_scale = _aiter_activation_scale_layout(a_scale)
        return run_candidate(current_a_scale)

    reference = baseline()
    candidate = candidate_prepared()
    torch.accelerator.synchronize()
    error = _sample_error(reference, candidate)
    del reference, candidate

    iterations = _iterations(m, args.iterations)
    prepared_upper_bound_timing = _paired_time(
        baseline,
        candidate_prepared,
        iterations,
        args.repeats,
        args.warmup,
    )
    current_e2e_timing = _paired_time(
        baseline,
        candidate_current_e2e,
        iterations,
        args.repeats,
        args.warmup,
    )
    layout_timing = _measure_layout_ms(a_scale, args.repeats)

    flop = 2.0 * m * n * k
    baseline_tflops = flop / (
        prepared_upper_bound_timing["baseline_median_ms"] * 1e9
    )
    candidate_prepared_upper_bound_tflops = flop / (
        prepared_upper_bound_timing["candidate_median_ms"] * 1e9
    )
    current_e2e_tflops = flop / (
        current_e2e_timing["candidate_median_ms"] * 1e9
    )
    correctness_passes = (
        error["finite"]
        and error["mismatch_ratio"] <= args.max_mismatch_ratio
    )
    prepared_upper_bound_passes = (
        correctness_passes
        and prepared_upper_bound_timing["speedup"] >= args.min_speedup
    )
    current_e2e_accepted = (
        correctness_passes
        and current_e2e_timing["speedup"] >= args.min_speedup
    )

    config_report = {
        key: value.item() if hasattr(value, "item") else value
        for key, value in (config or {}).items()
    }
    return {
        "M": m,
        "N": n,
        "K": k,
        "shape_count": SHAPE_COUNTS[(n, k)],
        "candidate_mode": args.candidate_mode,
        "aiter_config": config_report,
        "weight_bytes": b.nbytes,
        "weight_storage_bytes": b.untyped_storage().nbytes(),
        "packed_weight_bytes": b_packed.nbytes,
        "checkpoint_weight_scale_bytes": b_scale_checkpoint.nbytes,
        "aiter_weight_scale_bytes": b_scale.nbytes,
        "one_time_pack_ms": pack_ms,
        "activation_scale_layout": layout_timing,
        "correctness": error,
        "prepared_upper_bound_timing": prepared_upper_bound_timing,
        "current_e2e_timing": current_e2e_timing,
        "baseline_tflops": baseline_tflops,
        "candidate_prepared_upper_bound_tflops": (
            candidate_prepared_upper_bound_tflops
        ),
        "candidate_current_e2e_tflops": current_e2e_tflops,
        "prepared_upper_bound_meets_230_tflops": (
            candidate_prepared_upper_bound_tflops >= TARGET_TFLOPS
        ),
        "current_e2e_meets_230_tflops": current_e2e_tflops >= TARGET_TFLOPS,
        "prepared_upper_bound_passes_screen": prepared_upper_bound_passes,
        "accepted_vs_triton": current_e2e_accepted,
    }


def _aggregate_tflops(
    rows: list[dict[str, Any]], timing_key: str, measurement_key: str
) -> float:
    weighted_flop = sum(
        row["shape_count"] * 2.0 * row["M"] * row["N"] * row["K"]
        for row in rows
    )
    weighted_ms = sum(
        row["shape_count"] * row[timing_key][measurement_key] for row in rows
    )
    return weighted_flop / (weighted_ms * 1e9)


def _summary(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    valid = [row for row in rows if "error" not in row]
    if not valid:
        return {"points": 0}
    weight_sum = sum(row["shape_count"] for row in valid)
    prepared_upper_bound_mean_tflops = sum(
        row["candidate_prepared_upper_bound_tflops"] * row["shape_count"]
        for row in valid
    ) / weight_sum
    current_e2e_mean_tflops = sum(
        row["candidate_current_e2e_tflops"] * row["shape_count"]
        for row in valid
    ) / weight_sum
    by_m = {}
    for m in sorted({row["M"] for row in valid}):
        m_rows = [row for row in valid if row["M"] == m]
        m_weight = sum(row["shape_count"] for row in m_rows)
        m_prepared_mean_tflops = sum(
            row["candidate_prepared_upper_bound_tflops"] * row["shape_count"]
            for row in m_rows
        ) / m_weight
        m_current_mean_tflops = sum(
            row["candidate_current_e2e_tflops"] * row["shape_count"]
            for row in m_rows
        ) / m_weight
        m_prepared_aggregate_tflops = _aggregate_tflops(
            m_rows,
            "prepared_upper_bound_timing",
            "candidate_median_ms",
        )
        m_current_aggregate_tflops = _aggregate_tflops(
            m_rows, "current_e2e_timing", "candidate_median_ms"
        )
        by_m[str(m)] = {
            "prepared_upper_bound_projection_count_mean_tflops": (
                m_prepared_mean_tflops
            ),
            "current_e2e_projection_count_mean_tflops": m_current_mean_tflops,
            "prepared_upper_bound_work_aggregate_tflops": (
                m_prepared_aggregate_tflops
            ),
            "current_e2e_work_aggregate_tflops": m_current_aggregate_tflops,
            "current_e2e_meets_220_tflops": m_current_aggregate_tflops >= 220.0,
            "current_e2e_meets_230_tflops": (
                m_current_aggregate_tflops >= TARGET_TFLOPS
            ),
        }
    return {
        "points": len(valid),
        "prepared_upper_bound_projection_count_mean_tflops": (
            prepared_upper_bound_mean_tflops
        ),
        "current_e2e_projection_count_mean_tflops": current_e2e_mean_tflops,
        "prepared_upper_bound_work_aggregate_tflops": _aggregate_tflops(
            valid,
            "prepared_upper_bound_timing",
            "candidate_median_ms",
        ),
        "current_e2e_work_aggregate_tflops": _aggregate_tflops(
            valid, "current_e2e_timing", "candidate_median_ms"
        ),
        "by_m": by_m,
        "minimum_prepared_upper_bound_tflops": min(
            row["candidate_prepared_upper_bound_tflops"] for row in valid
        ),
        "minimum_current_e2e_tflops": min(
            row["candidate_current_e2e_tflops"] for row in valid
        ),
        "all_correct": all(
            row["correctness"]["finite"]
            and row["correctness"]["mismatch_ratio"]
            <= args.max_mismatch_ratio
            for row in valid
        ),
        "all_current_e2e_meet_min_speedup": all(
            row["current_e2e_timing"]["speedup"] >= args.min_speedup
            for row in valid
        ),
        "all_prepared_upper_bound_meet_min_speedup": all(
            row["prepared_upper_bound_timing"]["speedup"] >= args.min_speedup
            for row in valid
        ),
        "every_m_current_e2e_meets_220_tflops": all(
            result["current_e2e_meets_220_tflops"] for result in by_m.values()
        ),
        "every_m_current_e2e_meets_230_tflops": all(
            result["current_e2e_meets_230_tflops"] for result in by_m.values()
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        nargs=2,
        action="append",
        type=int,
        metavar=("N", "K"),
        help="repeatable TP2 weight shape; defaults to all five Qwen shapes",
    )
    parser.add_argument(
        "--m",
        nargs="+",
        type=int,
        default=list(DEFAULT_M),
        help="activation row counts",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-baseline-padding",
        action="store_false",
        dest="baseline_padding",
        help="disable the default vLLM ROCm K-stride padding on Triton B",
    )
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--max-mismatch-ratio", type=float, default=0.01)
    parser.add_argument(
        "--aiter-config",
        type=Path,
        help="gfx1201 tuned preshuffle CSV; exported before importing AITER",
    )
    parser.add_argument(
        "--candidate-mode",
        choices=("tune", "prebuilt-tune", "dispatch"),
        default="tune",
        help=(
            "tune calls the dedicated isolated kernel-id op; prebuilt-tune "
            "reuses the ordinary CK-Tile tune module with preshuffleB=true; "
            "dispatch validates the final public AITER operator"
        ),
    )
    parser.add_argument(
        "--kernel-id",
        type=int,
        default=0,
        help="kernel ID used only by --candidate-mode prebuilt-tune",
    )
    parser.add_argument(
        "--allow-untuned-fallback",
        action="store_true",
        help="diagnostic only; permits AITER's non-CKTile fallback",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    # Tuned kernel IDs and kernel names refer to the expanded gfx12 table.
    # Dispatch-mode JIT also needs the same registry when the selected row is
    # not kernel 0.
    os.environ.setdefault("AITER_GFX12_CKTILE_EXTENDED_TUNING", "1")
    if args.aiter_config is not None:
        os.environ["AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE"] = str(
            args.aiter_config.resolve()
        )

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"this benchmark is restricted to gfx1201, got {arch!r}")

    shapes = (
        [tuple(shape) for shape in args.shape]
        if args.shape
        else list(SHAPE_COUNTS)
    )
    unknown = [shape for shape in shapes if shape not in SHAPE_COUNTS]
    if unknown:
        raise ValueError(f"unknown Qwen TP2 shapes: {unknown}")

    rows = []
    for n, k in shapes:
        for m in args.m:
            try:
                row = _screen_point(m, n, k, args, device)
                print(
                    f"M={m:5d} N={n:5d} K={k:5d} "
                    f"Triton={row['baseline_tflops']:7.2f} "
                    "AITER-prepared-upper-bound="
                    f"{row['candidate_prepared_upper_bound_tflops']:7.2f} "
                    f"AITER-current-e2e={row['candidate_current_e2e_tflops']:7.2f} "
                    "prepared-speedup="
                    f"{row['prepared_upper_bound_timing']['speedup']:.3f} "
                    "current-e2e-speedup="
                    f"{row['current_e2e_timing']['speedup']:.3f} "
                    f"mismatch={row['correctness']['mismatch_ratio']:.4f}"
                )
            except Exception as error:  # keep the matrix sweep actionable
                row = {"M": m, "N": n, "K": k, "error": repr(error)}
                print(f"M={m} N={n} K={k} ERROR: {error}")
            rows.append(row)
            torch.cuda.empty_cache()

    report = {
        "device": props.name,
        "arch": arch,
        "target_tflops": TARGET_TFLOPS,
        "rows": rows,
        "summary": _summary(rows, args),
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
