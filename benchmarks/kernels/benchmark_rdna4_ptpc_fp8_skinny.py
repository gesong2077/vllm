#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark gfx1201 per-token/per-channel FP8 M=1 GEMV.

The benchmark rotates preshuffled weights beyond L2 so the reported bandwidth
tracks autoregressive model execution instead of a hot-cache microbenchmark.
Select the compiled kernel in a fresh process with
``VLLM_ROCM_GFX1201_PRESHUFFLED_FP8_SKINNY_CONFIG``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch

from vllm.platforms import current_platform


GEMMA4_31B_TP2_SHAPES = [
    (8192, 5376),
    (10240, 5376),
    (5376, 4096),
    (5376, 8192),
    (21504, 5376),
    (5376, 10752),
]


def _time_rotating_ms(fn, rotations: int, warmup: int, iterations: int) -> float:
    for index in range(warmup * rotations):
        fn(index % rotations)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for index in range(iterations * rotations):
        fn(index % rotations)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / (iterations * rotations)


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape", nargs=2, type=int, action="append", metavar=("N", "K")
    )
    parser.add_argument("--cu-counts", type=int, nargs="+", default=[16, 24, 32, 48, 64])
    parser.add_argument("--cold-weight-mib", type=int, default=192)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--check-correctness", action="store_true")
    parser.add_argument(
        "--row-major",
        action="store_true",
        help="benchmark ordinary row-major channel-wise FP8 weights",
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires ROCm")
    props = torch.cuda.get_device_properties(0)
    if "gfx1201" not in props.gcnArchName:
        raise RuntimeError(f"requires gfx1201, got {props.gcnArchName}")

    from aiter.ops.shuffle import shuffle_weight

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    fp8 = current_platform.fp8_dtype()
    config_env = (
        "VLLM_ROCM_GFX1201_ROW_MAJOR_FP8_SKINNY_CONFIG"
        if args.row_major
        else "VLLM_ROCM_GFX1201_PRESHUFFLED_FP8_SKINNY_CONFIG"
    )
    config = os.getenv(
        config_env, "p16_y2_u2" if args.row_major else "p8_y4_u2"
    )
    shapes = args.shape or GEMMA4_31B_TP2_SHAPES
    report = {
        "metadata": {
            "arch": props.gcnArchName,
            "config": config,
            "weight_layout": "row_major" if args.row_major else "preshuffled",
            "cold_weight_mib": args.cold_weight_mib,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
        },
        "results": [],
    }
    print(f"arch={props.gcnArchName} config={config}")
    print("      N      K   CU rotate  median_us  p95_us  weight_GB/s  max_abs")

    for n, k in shapes:
        rotations = max(
            2,
            min(8, math.ceil(args.cold_weight_mib * 1024**2 / (n * k))),
        )
        logical_weights = [
            torch.randint(-8, 9, (n, k), dtype=torch.int8, device=device).to(fp8)
            for _ in range(rotations)
        ]
        kernel_weights = (
            logical_weights
            if args.row_major
            else [shuffle_weight(weight.contiguous()) for weight in logical_weights]
        )
        weight_scales = [
            torch.empty(n, dtype=torch.float32, device=device).uniform_(0.005, 0.02)
            for _ in range(rotations)
        ]
        activation = torch.randint(-8, 9, (1, k), dtype=torch.int8, device=device).to(fp8)
        activation_scale = torch.empty(1, dtype=torch.float32, device=device).uniform_(
            0.005, 0.02
        )
        outputs = [
            torch.empty((1, n), dtype=torch.bfloat16, device=device)
            for _ in range(rotations)
        ]
        max_abs = None

        for cu_count in args.cu_counts:

            def run(index: int) -> None:
                op = (
                    torch.ops._rocm_C.wvSplitKQRowMajorPTPC
                    if args.row_major
                    else torch.ops._rocm_C.wvSplitKQPreShuffledPTPC
                )
                op(
                    kernel_weights[index],
                    activation,
                    None,
                    outputs[index],
                    activation_scale,
                    weight_scales[index],
                    cu_count,
                )

            if args.check_correctness:
                run(0)
                one = torch.ones(1, dtype=torch.float32, device=device)
                raw = torch._scaled_mm(
                    activation,
                    logical_weights[0].t(),
                    scale_a=one,
                    scale_b=one,
                    out_dtype=torch.float32,
                )
                reference = (
                    raw * activation_scale[:, None] * weight_scales[0][None, :]
                ).bfloat16()
                max_abs = float((outputs[0].float() - reference.float()).abs().max())
                if not torch.allclose(
                    outputs[0].float(), reference.float(), rtol=0.02, atol=2e-4
                ):
                    raise AssertionError(
                        f"mismatch N={n} K={k} CU={cu_count}: max_abs={max_abs}"
                    )

            samples = [
                _time_rotating_ms(run, rotations, args.warmup, args.iterations)
                for _ in range(args.repeats)
            ]
            median_ms = statistics.median(samples)
            p95_ms = sorted(samples)[-1]
            weight_gbps = (n * k) / (median_ms * 1e6)
            row = {
                "N": n,
                "K": k,
                "cu_count": cu_count,
                "rotations": rotations,
                "median_ms": median_ms,
                "p95_ms": p95_ms,
                "weight_gbps": weight_gbps,
                "max_abs": max_abs,
                "samples_ms": samples,
            }
            report["results"].append(row)
            print(
                f"{n:7d} {k:6d} {cu_count:4d} {rotations:6d} "
                f"{median_ms * 1000:10.3f} {p95_ms * 1000:7.3f} "
                f"{weight_gbps:12.1f} {max_abs}"
            )

        del logical_weights, kernel_weights, weight_scales, outputs
        torch.cuda.empty_cache()

    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
