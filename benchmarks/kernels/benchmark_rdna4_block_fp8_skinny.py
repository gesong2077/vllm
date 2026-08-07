#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the gfx1201 block-FP8 skinny GEMM on Qwen TP2 shapes.

The benchmark rotates through enough weight buffers to exceed the R9700 L2
cache. This is intentionally closer to autoregressive model execution than a
single hot-weight microbenchmark.

Select a compiled tuning candidate before starting Python, for example::

    VLLM_ROCM_GFX1201_FP8_SKINNY_CONFIG=p16_y4_u2 \
      python benchmarks/kernels/benchmark_rdna4_block_fp8_skinny.py

The scale-load candidate is selected once by the C++ extension, so run the
``--scale-dedup off`` and ``--scale-dedup on`` cases in separate processes.
One correctness sweep covering all five Qwen shapes, M=1/4/8 and both random
and extreme scales can be launched with::

    python benchmarks/kernels/benchmark_rdna4_block_fp8_skinny.py \
      --batches 1 4 8 --scale-patterns random extreme \
      --scale-dedup on --check-correctness
"""

import argparse
import json
import math
import os
import statistics
from pathlib import Path

import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units


QWEN3_X_27B_TP2_SHAPES = [
    (17408, 5120),
    (5120, 8704),
    (8192, 5120),
    (7168, 5120),
    (5120, 3072),
]

SCALE_PATTERNS = ("ones", "random", "extreme")


def _make_scales(
    shape: tuple[int, int],
    pattern: str,
    device: torch.device,
    phase: int = 0,
) -> torch.Tensor:
    if pattern == "ones":
        return torch.ones(shape, dtype=torch.float32, device=device)
    if pattern == "random":
        return torch.rand(shape, dtype=torch.float32, device=device) * 0.03 + 0.001
    if pattern != "extreme":
        raise ValueError(f"unsupported scale pattern: {pattern}")

    # Include very small and large positive quantization scales to exercise
    # broadcast bit preservation and scale-block boundaries. The values remain
    # in a range that cannot overflow a BF16 output for the Qwen K dimensions.
    values = torch.tensor(
        [2.0**-12, 2.0**-5, 1.0, 2.0**4],
        dtype=torch.float32,
        device=device,
    )
    indices = torch.arange(math.prod(shape), device=device)
    return values[(indices + phase) % values.numel()].reshape(shape)


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5))
    return ordered[index]


def _time_rotating_ms(
    fn,
    rotations: int,
    warmup: int,
    iterations: int,
    repeats: int,
) -> list[float]:
    for index in range(warmup * rotations):
        fn(index % rotations)
    torch.accelerator.synchronize()
    timings = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for index in range(iterations * rotations):
            fn(index % rotations)
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) / (iterations * rotations))
    return timings


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--cu-count",
        type=int,
        help="Override the launch grid size; defaults to the runtime WGP count.",
    )
    parser.add_argument(
        "--cold-weight-mib",
        type=int,
        default=128,
        help="Rotate at least this many MiB of weights to avoid hot-L2 results.",
    )
    parser.add_argument(
        "--scale-dedup",
        choices=("env", "off", "on"),
        default="env",
        help=(
            "Select the eight-lane scale-load candidate before the first op. "
            "Use separate processes for off/on A/B runs."
        ),
    )
    parser.add_argument(
        "--scale-patterns",
        choices=SCALE_PATTERNS,
        nargs="+",
        default=["ones"],
        help="Scale inputs to benchmark; random/extreme also exercise correctness.",
    )
    parser.add_argument(
        "--check-correctness",
        action="store_true",
        help="Compare every case against the native block-FP8 reference.",
    )
    parser.add_argument(
        "--max-rel-mae",
        type=float,
        default=2e-3,
        help="Maximum relative MAE accepted by --check-correctness.",
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if args.scale_dedup != "env":
        os.environ["VLLM_ROCM_GFX1201_FP8_SKINNY_SCALE_DEDUP"] = (
            "1" if args.scale_dedup == "on" else "0"
        )

    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("This benchmark is specialized for Radeon R9700")

    device = torch.device("cuda:0")
    torch.accelerator.set_device_index(device)
    fp8_dtype = current_platform.fp8_dtype()
    runtime_cu_count = num_compute_units()
    cu_count = args.cu_count or runtime_cu_count
    config = os.getenv("VLLM_ROCM_GFX1201_FP8_SKINNY_CONFIG", "p16_y2_u2")
    mtp_config = os.getenv(
        "VLLM_ROCM_GFX1201_FP8_SKINNY_MTP_CONFIG", "production"
    )
    scale_dedup = os.getenv(
        "VLLM_ROCM_GFX1201_FP8_SKINNY_SCALE_DEDUP", "0"
    ).lower() in ("1", "true")
    report = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "config": config,
            "mtp_config": mtp_config,
            "scale_dedup": scale_dedup,
            "scale_patterns": args.scale_patterns,
            "check_correctness": args.check_correctness,
            "compute_units": cu_count,
            "runtime_compute_units": runtime_cu_count,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "cold_weight_mib": args.cold_weight_mib,
        },
        "results": [],
    }
    print(
        f"device=R9700 grid={cu_count} runtime_WGPs={runtime_cu_count} "
        f"config={config} mtp_config={mtp_config} scale_dedup={scale_dedup}"
    )
    print(
        " pattern batch       N      K rotate  median_us   p95_us "
        " weight_GB/s  TFLOP/s    rel_MAE"
    )

    for scale_pattern in args.scale_patterns:
        for batch in args.batches:
            if batch not in range(1, 9):
                raise ValueError(
                    "the skinny kernel supports batch sizes from 1 to 8"
                )
            for shape_index, (n, k) in enumerate(QWEN3_X_27B_TP2_SHAPES):
                weight_bytes = n * k
                scale_bytes = (n // 128) * (k // 128) * 4
                rotations = max(
                    1,
                    min(
                        8,
                        math.ceil(args.cold_weight_mib * 1024**2 / weight_bytes),
                    ),
                )
                if args.check_correctness:
                    activation = torch.randint(
                        -4, 5, (batch, k), dtype=torch.int8, device=device
                    ).to(fp8_dtype)
                else:
                    activation = torch.empty(
                        (batch, k), dtype=fp8_dtype, device=device
                    )
                activation_scales = _make_scales(
                    (batch, k // 128), scale_pattern, device, phase=shape_index
                )
                weights = [
                    torch.empty((n, k), dtype=fp8_dtype, device=device)
                    for _ in range(rotations)
                ]
                if args.check_correctness:
                    weights[0].copy_(
                        torch.randint(
                            -4, 5, (n, k), dtype=torch.int8, device=device
                        )
                    )
                weight_scales = [
                    _make_scales(
                        (n // 128, k // 128),
                        scale_pattern,
                        device,
                        phase=shape_index + index + 1,
                    )
                    for index in range(rotations)
                ]

                def run(index: int) -> torch.Tensor:
                    return ops.wvSplitKQBlock(
                        weights[index],
                        activation,
                        torch.bfloat16,
                        activation_scales,
                        weight_scales[index],
                        cu_count,
                    )

                rel_mae = None
                max_abs_error = None
                if args.check_correctness:
                    from tests.kernels.quant_utils import native_w8a8_block_matmul

                    output = run(0)
                    reference = native_w8a8_block_matmul(
                        activation,
                        weights[0],
                        activation_scales,
                        weight_scales[0],
                        [128, 128],
                        torch.bfloat16,
                    )
                    error = (output.float() - reference.float()).abs()
                    reference_mean = reference.float().abs().mean().clamp_min(1e-12)
                    rel_mae = (error.mean() / reference_mean).item()
                    max_abs_error = error.max().item()
                    if not math.isfinite(rel_mae) or rel_mae > args.max_rel_mae:
                        raise AssertionError(
                            f"block-FP8 mismatch for pattern={scale_pattern}, "
                            f"M={batch}, N={n}, K={k}: rel_mae={rel_mae:.6g}, "
                            f"max_abs_error={max_abs_error:.6g}"
                        )

                raw_ms = _time_rotating_ms(
                    run, rotations, args.warmup, args.iterations, args.repeats
                )
                median_ms = statistics.median(raw_ms)
                p95_ms = _percentile(raw_ms, 0.95)
                weight_gbps = (weight_bytes + scale_bytes) / (median_ms * 1e6)
                tflops = 2 * batch * n * k / (median_ms * 1e9)
                result = {
                    "scale_pattern": scale_pattern,
                    "batch": batch,
                    "n": n,
                    "k": k,
                    "rotations": rotations,
                    "weight_bytes": weight_bytes,
                    "scale_bytes": scale_bytes,
                    "raw_ms": raw_ms,
                    "median_ms": median_ms,
                    "p95_ms": p95_ms,
                    "weight_gbps": weight_gbps,
                    "tflops": tflops,
                    "rel_mae": rel_mae,
                    "max_abs_error": max_abs_error,
                }
                report["results"].append(result)
                print(
                    f"{scale_pattern:>8s} {batch:5d} {n:7d} {k:6d} "
                    f"{rotations:6d} {median_ms * 1000:10.2f} "
                    f"{p95_ms * 1000:8.2f} {weight_gbps:12.1f} "
                    f"{tflops:8.2f} "
                    f"{rel_mae if rel_mae is not None else float('nan'):10.3g}"
                )
                del weights, weight_scales, activation, activation_scales
                torch.cuda.empty_cache()

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
