#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare fused row-wise FP8 scaled GEMM with the channel-wise fallback.

The defaults are Gemma-4-31B TP2 projection shapes, but the benchmark accepts
arbitrary ``N K`` pairs.  Selection and measurement are deliberately based on
the per-token/per-channel quantization contract rather than a model name.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    triton_scaled_mm,
)
from vllm.platforms import current_platform


DEFAULT_SHAPES = [
    (8192, 5376),  # sliding-attention fused QKV
    (10240, 5376),  # global-attention fused QKV
    (5376, 4096),  # sliding-attention output
    (5376, 8192),  # global-attention output
    (21504, 5376),  # fused gate/up
    (5376, 10752),  # MLP down
]


def _time(fn: Callable[[], torch.Tensor], iterations: int) -> float:
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _paired_time(
    baseline: Callable[[], torch.Tensor],
    candidate: Callable[[], torch.Tensor],
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(5):
        baseline()
        candidate()
    torch.accelerator.synchronize()
    baseline_raw = []
    candidate_raw = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(_time(candidate, iterations))
            baseline_raw.append(_time(baseline, iterations))
        else:
            baseline_raw.append(_time(baseline, iterations))
            candidate_raw.append(_time(candidate, iterations))
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_median_ms": baseline_ms,
        "candidate_median_ms": candidate_ms,
        "speedup": baseline_ms / candidate_ms,
    }


@torch.inference_mode()
def _run_point(m: int, n: int, k: int, args: argparse.Namespace) -> dict[str, Any]:
    fp8 = current_platform.fp8_dtype()
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8).to(fp8)
    # Both implementations consume the column-major KxN view used by vLLM.
    b = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8).to(fp8).t()
    a_scale = torch.empty((m, 1), device="cuda").uniform_(0.005, 0.02)
    # The checkpoint may serialize BF16 scales, but the quantization method
    # normalizes them to FP32 before invoking the scaled-MM kernel.
    b_scale = torch.empty((n, 1), device="cuda").uniform_(0.005, 0.02)
    one = torch.ones(1, device="cuda", dtype=torch.float32)

    def channelwise() -> torch.Tensor:
        raw = torch._scaled_mm(
            a, b, scale_a=one, scale_b=one, out_dtype=torch.float32
        )
        return (raw * a_scale * b_scale.t()).bfloat16()

    def rowwise() -> torch.Tensor:
        return torch._scaled_mm(
            a,
            b,
            scale_a=a_scale,
            scale_b=b_scale.t(),
            out_dtype=torch.bfloat16,
        )

    def triton_fused() -> torch.Tensor:
        # Same per-token/per-output-channel contract, but keep dequantization
        # in the Triton GEMM epilogue instead of materializing an FP32 output.
        triton_kwargs = {}
        if args.triton_block is not None:
            triton_kwargs = {
                "block_size_m": args.triton_block[0],
                "block_size_n": args.triton_block[1],
                "block_size_k": args.triton_block[2],
                "use_heuristic": False,
            }
        return triton_scaled_mm(
            a,
            b,
            scale_a=a_scale,
            scale_b=b_scale,
            out_dtype=torch.bfloat16,
            **triton_kwargs,
        )

    aiter_preshuffled = None
    if args.include_aiter:
        from aiter.ops.gemm_op_a8w8 import gemm_a8w8_bpreshuffle
        from aiter.ops.shuffle import shuffle_weight

        # Weight preparation is a one-time model-load operation and therefore
        # deliberately excluded from the hot-path timing.
        b_aiter = shuffle_weight(b.t().contiguous())

        def aiter_preshuffled() -> torch.Tensor:
            return gemm_a8w8_bpreshuffle(
                a,
                b_aiter,
                a_scale,
                b_scale,
                bias=None,
                dtype=torch.bfloat16,
            )

    expected = channelwise()
    actual = rowwise()
    torch.accelerator.synchronize()
    correctness = {
        "allclose": bool(torch.allclose(actual, expected, rtol=2e-2, atol=2e-4)),
        "max_abs": float((actual.float() - expected.float()).abs().max()),
        "nan_count": int(torch.isnan(actual).sum()),
        "inf_count": int(torch.isinf(actual).sum()),
    }
    timing = _paired_time(channelwise, rowwise, args.iterations, args.repeats)
    flops = 2.0 * m * n * k
    timing["channelwise_tflops"] = flops / (timing["baseline_median_ms"] * 1e9)
    timing["rowwise_tflops"] = flops / (timing["candidate_median_ms"] * 1e9)
    triton_result = None
    if args.include_triton:
        triton_actual = triton_fused()
        torch.accelerator.synchronize()
        triton_correctness = {
            "allclose": bool(
                torch.allclose(triton_actual, expected, rtol=2e-2, atol=2e-4)
            ),
            "max_abs": float(
                (triton_actual.float() - expected.float()).abs().max()
            ),
            "nan_count": int(torch.isnan(triton_actual).sum()),
            "inf_count": int(torch.isinf(triton_actual).sum()),
        }
        triton_timing = _paired_time(
            channelwise, triton_fused, args.iterations, args.repeats
        )
        triton_timing["channelwise_tflops"] = flops / (
            triton_timing["baseline_median_ms"] * 1e9
        )
        triton_timing["triton_tflops"] = flops / (
            triton_timing["candidate_median_ms"] * 1e9
        )
        triton_result = {
            "correctness": triton_correctness,
            **triton_timing,
        }
        del triton_actual
    aiter_result = None
    if aiter_preshuffled is not None:
        try:
            aiter_actual = aiter_preshuffled()
            torch.accelerator.synchronize()
            aiter_correctness = {
                "allclose": bool(
                    torch.allclose(aiter_actual, expected, rtol=2e-2, atol=2e-4)
                ),
                "max_abs": float(
                    (aiter_actual.float() - expected.float()).abs().max()
                ),
                "nan_count": int(torch.isnan(aiter_actual).sum()),
                "inf_count": int(torch.isinf(aiter_actual).sum()),
            }
            aiter_timing = _paired_time(
                channelwise, aiter_preshuffled, args.iterations, args.repeats
            )
            aiter_timing["channelwise_tflops"] = flops / (
                aiter_timing["baseline_median_ms"] * 1e9
            )
            aiter_timing["aiter_tflops"] = flops / (
                aiter_timing["candidate_median_ms"] * 1e9
            )
            aiter_result = {
                "correctness": aiter_correctness,
                **aiter_timing,
            }
            del aiter_actual
        except Exception as exc:
            torch.cuda.synchronize()
            aiter_result = {"error": f"{type(exc).__name__}: {exc}"}
    result = {
        "M": m,
        "N": n,
        "K": k,
        "correctness": correctness,
        **timing,
        "triton_fused": triton_result,
        "aiter_preshuffled": aiter_result,
    }
    print(
        f"M={m} N={n} K={k}: {timing['channelwise_tflops']:.2f} -> "
        f"{timing['rowwise_tflops']:.2f} TFLOP/s ({timing['speedup']:.3f}x)"
    )
    del a, b, a_scale, b_scale, expected, actual
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", nargs="+", type=int, default=[512, 4608, 8192])
    parser.add_argument(
        "--shape", nargs=2, type=int, action="append", metavar=("N", "K")
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--include-triton", action="store_true")
    parser.add_argument("--include-aiter", action="store_true")
    parser.add_argument(
        "--triton-block",
        nargs=3,
        type=int,
        metavar=("BM", "BN", "BK"),
        help="use one fixed Triton tile instead of the M-dependent heuristic",
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260722)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.iterations < 1 or args.repeats < 5:
        parser.error("iterations must be positive and repeats must be at least five")

    torch.cuda.set_device(args.device_index)
    props = torch.cuda.get_device_properties(args.device_index)
    if "gfx12" not in getattr(props, "gcnArchName", ""):
        raise RuntimeError(f"requires gfx12, got {props.gcnArchName}")
    torch.manual_seed(args.seed)
    shapes = [tuple(shape) for shape in args.shape] if args.shape else DEFAULT_SHAPES
    results = [
        _run_point(m, n, k, args)
        for n, k in shapes
        for m in sorted(set(args.m))
    ]
    report = {
        "device": props.name,
        "gcn_arch": getattr(props, "gcnArchName", ""),
        "scale_contract": "dynamic-per-token/static-per-output-channel",
        "results": results,
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
