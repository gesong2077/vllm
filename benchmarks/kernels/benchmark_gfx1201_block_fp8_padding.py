#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sweep the physical row gap for gfx1201 Qwen block-FP8 weights.

The logical tensor, FP8 bytes, scales, production Triton configuration and
output math stay identical.  Only the backing-storage stride changes from
``K`` to ``K + pad_bytes``.  Every candidate is compared directly with pad=0
in alternating rounds so clock drift cannot be mistaken for a stride gain.

This is an isolated benchmark and never edits a production tuning table.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from benchmark_gfx1201_block_fp8_packed_b import (
    SHAPE_COUNTS,
    SHAPES,
    _iterations_for_m,
    _launch_canonical,
    _make_fp8,
    _paired_time,
    _production_config,
    _sample_error,
    _tflops,
)
from vllm.platforms import current_platform


DEFAULT_PADDING_BYTES = (0, 64, 128, 192, 256, 320, 384, 512)
DEFAULT_M = (512, 2048, 4608, 8192)


def _padded_copy(weight: torch.Tensor, pad_bytes: int) -> torch.Tensor:
    if weight.element_size() != 1:
        raise ValueError("padding byte sweep requires one-byte FP8 weights")
    if pad_bytes == 0:
        return weight
    padded = torch.nn.functional.pad(weight, (0, pad_bytes))[..., :-pad_bytes]
    expected = (weight.shape[1] + pad_bytes, 1)
    if padded.stride() != expected:
        raise AssertionError(
            f"pad={pad_bytes}: got stride={padded.stride()}, expected={expected}"
        )
    return padded


def _geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def _run_point(
    m: int,
    n: int,
    k: int,
    args: argparse.Namespace,
    device: torch.device,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    torch.manual_seed(args.seed + m + n + k)
    config = _production_config(n, k, m)
    a = _make_fp8((m, k), fp8_dtype, device)
    weight = _make_fp8((n, k), fp8_dtype, device)
    a_scale = torch.empty(
        (m, k // 128), device=device, dtype=torch.float32
    ).uniform_(0.005, 0.02)
    weight_scale_fp32 = torch.empty(
        (n // 128, k // 128), device=device, dtype=torch.float32
    ).uniform_(0.005, 0.02)
    weight_scale = (
        weight_scale_fp32
        if args.weight_scale_dtype == "fp32"
        else weight_scale_fp32.to(torch.bfloat16)
    )
    baseline_output = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    candidate_output = torch.empty_like(baseline_output)

    baseline = lambda: _launch_canonical(
        a, weight, baseline_output, a_scale, weight_scale, config
    )
    baseline()
    torch.accelerator.synchronize()
    iterations = _iterations_for_m(m, args.iterations)
    candidates = []

    for pad_bytes in args.padding_bytes:
        if pad_bytes == 0:
            candidates.append(
                {
                    "pad_bytes": 0,
                    "stride": [k, 1],
                    "storage_bytes": weight.untyped_storage().nbytes(),
                    "correctness": {
                        "allclose": True,
                        "max_abs": 0.0,
                        "mean_abs": 0.0,
                        "relative_mae": 0.0,
                        "nan_count": 0,
                        "inf_count": 0,
                    },
                    "timing": None,
                    "speedup_vs_pad0": 1.0,
                }
            )
            continue

        candidate_weight = _padded_copy(weight, pad_bytes)
        candidate = lambda: _launch_canonical(
            a,
            candidate_weight,
            candidate_output,
            a_scale,
            weight_scale,
            config,
        )
        candidate()
        torch.accelerator.synchronize()
        correctness = _sample_error(baseline_output, candidate_output)
        if not correctness["allclose"]:
            raise AssertionError(
                f"pad={pad_bytes} failed correctness at M/N/K={m}/{n}/{k}: "
                f"{correctness}"
            )
        timing = _paired_time(
            baseline,
            candidate,
            warmup=args.warmup,
            iterations=iterations,
            repeats=args.repeats,
        )
        timing["baseline_tflops"] = _tflops(
            m, n, k, timing["baseline_median_ms"]
        )
        timing["candidate_tflops"] = _tflops(
            m, n, k, timing["candidate_median_ms"]
        )
        candidates.append(
            {
                "pad_bytes": pad_bytes,
                "stride": list(candidate_weight.stride()),
                "storage_bytes": candidate_weight.untyped_storage().nbytes(),
                "correctness": correctness,
                "timing": timing,
                "speedup_vs_pad0": timing["speedup"],
            }
        )
        del candidate_weight

    best = max(candidates, key=lambda row: row["speedup_vs_pad0"])
    print(
        f"M={m:5d} N={n:5d} K={k:4d} best_pad={best['pad_bytes']:3d}B "
        f"speedup={best['speedup_vs_pad0']:.3f}x"
    )
    return {
        "M": m,
        "N": n,
        "K": k,
        "shape_count": SHAPE_COUNTS[(n, k)],
        "config": config,
        "iterations": iterations,
        "candidates": candidates,
        "best_pad_bytes": best["pad_bytes"],
        "best_speedup_vs_pad0": best["speedup_vs_pad0"],
    }


def _summarize(rows: list[dict[str, Any]], padding_bytes: list[int]) -> dict[str, Any]:
    by_m: list[dict[str, Any]] = []
    for m in sorted({row["M"] for row in rows}):
        points = [row for row in rows if row["M"] == m]
        if len(points) != len(SHAPE_COUNTS):
            continue
        pad_rows = []
        for pad in padding_bytes:
            speedups = []
            for point in points:
                candidate = next(
                    item for item in point["candidates"] if item["pad_bytes"] == pad
                )
                speedups.append(candidate["speedup_vs_pad0"])
            pad_rows.append(
                {
                    "pad_bytes": pad,
                    "geomean_speedup_vs_pad0": _geomean(speedups),
                    "minimum_speedup_vs_pad0": min(speedups),
                    "maximum_speedup_vs_pad0": max(speedups),
                }
            )
        by_m.append(
            {
                "M": m,
                "padding": pad_rows,
                "best_geomean": max(
                    pad_rows, key=lambda item: item["geomean_speedup_vs_pad0"]
                ),
            }
        )

    shape_policy = []
    for (n, k), count in SHAPE_COUNTS.items():
        points = [row for row in rows if (row["N"], row["K"]) == (n, k)]
        candidates = []
        for pad in padding_bytes:
            speedups = [
                next(
                    item for item in point["candidates"] if item["pad_bytes"] == pad
                )["speedup_vs_pad0"]
                for point in points
            ]
            candidates.append(
                {
                    "pad_bytes": pad,
                    "geomean_speedup_vs_pad0": _geomean(speedups),
                    "minimum_speedup_vs_pad0": min(speedups),
                }
            )
        shape_policy.append(
            {
                "N": n,
                "K": k,
                "shape_count": count,
                "best": max(
                    candidates,
                    key=lambda item: item["geomean_speedup_vs_pad0"],
                ),
                "padding": candidates,
            }
        )
    return {"by_m": by_m, "shape_policy": shape_policy}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--shape", nargs="+", choices=["all", *SHAPES], default=["all"]
    )
    parser.add_argument("--m", nargs="+", type=int, default=list(DEFAULT_M))
    parser.add_argument(
        "--padding-bytes",
        nargs="+",
        type=int,
        default=list(DEFAULT_PADDING_BYTES),
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int)
    parser.add_argument(
        "--weight-scale-dtype", choices=("bf16", "fp32"), default="bf16"
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=1201)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    args.padding_bytes = sorted(set(args.padding_bytes))
    if 0 not in args.padding_bytes:
        parser.error("--padding-bytes must include 0 as the direct baseline")
    if any(pad < 0 or pad % 64 for pad in args.padding_bytes):
        parser.error("padding values must be nonnegative multiples of 64 bytes")
    if args.repeats < 5:
        parser.error("--repeats must be at least five")
    return args


@torch.inference_mode()
def main() -> None:
    args = _parse_args()
    if not current_platform.is_rocm():
        raise RuntimeError("this benchmark requires ROCm")
    device = torch.device(args.device)
    torch.accelerator.set_device_index(device)
    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"requires gfx1201, got {arch!r}")

    selected = list(SHAPES) if "all" in args.shape else list(dict.fromkeys(args.shape))
    points = [
        (m, *SHAPES[name]) for m in sorted(set(args.m)) for name in selected
    ]
    fp8_dtype = current_platform.fp8_dtype()
    rows = [
        _run_point(m, n, k, args, device, fp8_dtype) for m, n, k in points
    ]
    report = {
        "metadata": {
            "device": props.name,
            "arch": arch,
            "padding_bytes": args.padding_bytes,
            "weight_scale_dtype": args.weight_scale_dtype,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "results": rows,
        "summary": _summarize(rows, args.padding_bytes),
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
