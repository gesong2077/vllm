#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark Qwen GDN gated-RMSNorm quant with a strided ``z`` view.

Qwen3.6-27B TP2 produces ``z`` as a view into an 8192-wide projection:
``[tokens, 24, 128]`` with strides ``(8192, 128, 1)``.  Flattening that view
materializes a contiguous clone before AITER's fused gated-RMSNorm + FP8 group
quant kernel.  This production-independent benchmark keeps ``x`` flattened but
lets the otherwise-equivalent Triton kernel address ``z`` with separate token
and head strides.

The timed HIP graphs compare:

* legacy: non-contiguous ``z.reshape`` clone + the existing AITER kernel;
* direct: a stride-aware candidate kernel, with no clone;
* legacy-kernel-only: the existing AITER kernel with a prepared contiguous z;
* clone-only: the materialization removed by the candidate.

The first pair is measured in alternating A/B then B/A order.  The second pair
uses the same ordering to expose any address-calculation cost in the direct
kernel independently from the eliminated clone.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from aiter.ops.triton.quant.fused_fp8_quant import (
    fused_rms_gated_fp8_group_quant,
    fused_rms_gated_fp8_group_quant_strided_z,
    get_fp8_min_max_bounds,
)
from vllm.platforms import current_platform


HEADS = 24
HEAD_DIM = 128
PROJECTION_WIDTH = 8192
EPS = 1e-6
GROUP_SIZE = 128


def _strided_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = current_platform.fp8_dtype()
    fp8_min, fp8_max = get_fp8_min_max_bounds(fp8_dtype)
    return fused_rms_gated_fp8_group_quant_strided_z(
        x,
        weight,
        z,
        EPS,
        out_dtype=fp8_dtype,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        fp8_min_scaling_factor=1e-10 / fp8_max,
    )


def _legacy_fused(
    x: torch.Tensor,
    weight: torch.Tensor,
    z_flat: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    fp8_dtype = current_platform.fp8_dtype()
    fp8_min, fp8_max = get_fp8_min_max_bounds(fp8_dtype)
    return fused_rms_gated_fp8_group_quant(
        x,
        weight,
        None,
        z_flat,
        EPS,
        norm_before_gate=True,
        activation="silu",
        out_dtype=fp8_dtype,
        fp8_min=fp8_min,
        fp8_max=fp8_max,
        fp8_min_scaling_factor=1e-10 / fp8_max,
        group_size=GROUP_SIZE,
        round_output_to_input_dtype=True,
    )


def _capture(fn: Callable[[], Any]) -> tuple[Callable[[], None], Any, object]:
    # JIT and allocator initialization must happen outside capture.
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn()
    return graph.replay, outputs, graph


def _measure_round(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    p95_idx = min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))
    return {
        "raw_us": samples,
        "median_us": statistics.median(samples),
        "min_us": ordered[0],
        "p95_us": ordered[p95_idx],
    }


def _make_inputs(tokens: int, mode: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(27100 + tokens)
    rows = tokens * HEADS
    if mode == "random":
        x = torch.randn(
            rows,
            HEAD_DIM,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        z_values = torch.randn(
            tokens,
            HEADS,
            HEAD_DIM,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
        weight = 0.5 + torch.rand(
            HEAD_DIM,
            device="cuda",
            dtype=torch.bfloat16,
            generator=generator,
        )
    elif mode == "extreme":
        x_pattern = torch.tensor(
            [
                0.0,
                -0.0,
                2.0**-30,
                -(2.0**-30),
                2.0**-14,
                -(2.0**-14),
                0.125,
                -0.125,
                1.0,
                -1.0,
                32.0,
                -32.0,
                4096.0,
                -4096.0,
            ],
            device="cuda",
            dtype=torch.bfloat16,
        )
        z_pattern = torch.tensor(
            [0.0, -0.0, 2.0**-20, -(2.0**-20), 0.5, -0.5, 8.0, -8.0, 20.0, -20.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        w_pattern = torch.tensor(
            [2.0**-8, -(2.0**-8), 0.5, -0.5, 1.0, -1.0, 16.0, -16.0],
            device="cuda",
            dtype=torch.bfloat16,
        )
        x = x_pattern.repeat((rows * HEAD_DIM + x_pattern.numel() - 1) // x_pattern.numel())[
            : rows * HEAD_DIM
        ].reshape(rows, HEAD_DIM)
        z_values = z_pattern.repeat(
            (tokens * HEADS * HEAD_DIM + z_pattern.numel() - 1) // z_pattern.numel()
        )[: tokens * HEADS * HEAD_DIM].reshape(tokens, HEADS, HEAD_DIM)
        weight = w_pattern.repeat((HEAD_DIM + w_pattern.numel() - 1) // w_pattern.numel())[
            :HEAD_DIM
        ]
    else:
        raise ValueError(f"unknown input mode {mode}")

    projection = torch.full(
        (tokens, PROJECTION_WIDTH),
        37.0,
        device="cuda",
        dtype=torch.bfloat16,
    )
    z = projection.as_strided(
        (tokens, HEADS, HEAD_DIM),
        (PROJECTION_WIDTH, HEAD_DIM, 1),
    )
    z.copy_(z_values)
    assert z.stride() == (PROJECTION_WIDTH, HEAD_DIM, 1)
    assert not z.is_contiguous() or tokens == 1
    return x, z, weight


def _correctness_case(tokens: int, mode: str) -> dict[str, Any]:
    x, z, weight = _make_inputs(tokens, mode)
    z_flat = z.contiguous().view(-1, HEAD_DIM)
    expected_q, expected_s = _legacy_fused(x, weight, z_flat)
    actual_q, actual_s = _strided_fused(x, weight, z)
    torch.cuda.synchronize()
    q_mismatches = int(torch.count_nonzero(actual_q != expected_q).item())
    scale_mismatches = int(torch.count_nonzero(actual_s != expected_s).item())
    scale_diff = (actual_s - expected_s).abs()
    result = {
        "mode": mode,
        "q_bit_exact": q_mismatches == 0,
        "scale_bit_exact": scale_mismatches == 0,
        "q_mismatches": q_mismatches,
        "scale_mismatches": scale_mismatches,
        "scale_max_abs": float(scale_diff.max().item()),
        "scale_mean_abs": float(scale_diff.mean().item()),
    }
    if q_mismatches or scale_mismatches:
        torch.testing.assert_close(actual_q.float(), expected_q.float(), rtol=0, atol=0)
        torch.testing.assert_close(actual_s, expected_s, rtol=0, atol=0)
    return result


def _timing_case(
    tokens: int,
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    x, z, weight = _make_inputs(tokens, "random")
    z_prepared = z.contiguous().view(-1, HEAD_DIM)

    def legacy_clone_fused():
        # Inductor's dynamic-token graph materializes this projection view even
        # when replayed at tokens=1 (where eager PyTorch could otherwise elide
        # the clone because a size-one token dimension makes the view appear
        # contiguous).  Force that production graph node for every M.
        z_flat = z.clone(memory_format=torch.contiguous_format).view(-1, HEAD_DIM)
        return _legacy_fused(x, weight, z_flat)

    def legacy_kernel_only():
        return _legacy_fused(x, weight, z_prepared)

    def direct():
        return _strided_fused(x, weight, z)

    def clone_only():
        return z.clone(memory_format=torch.contiguous_format)

    legacy_replay, legacy_outputs, legacy_graph = _capture(legacy_clone_fused)
    direct_replay, direct_outputs, direct_graph = _capture(direct)
    kernel_replay, kernel_outputs, kernel_graph = _capture(legacy_kernel_only)
    clone_replay, clone_output, clone_graph = _capture(clone_only)
    graph_lifetimes = (
        legacy_outputs,
        direct_outputs,
        kernel_outputs,
        clone_output,
        legacy_graph,
        direct_graph,
        kernel_graph,
        clone_graph,
    )

    for _ in range(warmup):
        legacy_replay()
        direct_replay()
        kernel_replay()
        clone_replay()
    torch.cuda.synchronize()

    timings: dict[str, list[float]] = {
        "legacy_clone_plus_fused": [],
        "direct_strided_fused_e2e_pair": [],
        "legacy_contiguous_kernel": [],
        "direct_strided_fused_kernel_pair": [],
        "clone_only": [],
    }
    for repeat in range(repeats):
        end_to_end_order = (
            (
                ("legacy_clone_plus_fused", legacy_replay),
                ("direct_strided_fused_e2e_pair", direct_replay),
            )
            if repeat % 2 == 0
            else (
                ("direct_strided_fused_e2e_pair", direct_replay),
                ("legacy_clone_plus_fused", legacy_replay),
            )
        )
        for name, fn in end_to_end_order:
            timings[name].append(_measure_round(fn, iterations))

    # Pair the direct and prepared-z kernels independently from the E2E pair.
    for repeat in range(repeats):
        kernel_order = (
            (
                ("legacy_contiguous_kernel", kernel_replay),
                ("direct_strided_fused_kernel_pair", direct_replay),
            )
            if repeat % 2 == 0
            else (
                ("direct_strided_fused_kernel_pair", direct_replay),
                ("legacy_contiguous_kernel", kernel_replay),
            )
        )
        for name, fn in kernel_order:
            timings[name].append(_measure_round(fn, iterations))

    for _ in range(repeats):
        timings["clone_only"].append(_measure_round(clone_replay, iterations))

    medians = {name: statistics.median(values) for name, values in timings.items()}
    legacy_us = medians["legacy_clone_plus_fused"]
    direct_us = medians["direct_strided_fused_e2e_pair"]
    direct_kernel_us = medians["direct_strided_fused_kernel_pair"]
    kernel_us = medians["legacy_contiguous_kernel"]
    del graph_lifetimes
    return {
        "tokens": tokens,
        "rows": tokens * HEADS,
        "iterations": iterations,
        "timings": {name: _summary(values) for name, values in timings.items()},
        "effect": {
            "clone_inclusive_saved_us": legacy_us - direct_us,
            "clone_inclusive_speedup_percent": (legacy_us / direct_us - 1.0) * 100.0,
            "direct_minus_legacy_kernel_us": direct_kernel_us - kernel_us,
            "direct_kernel_ratio": kernel_us / direct_kernel_us,
            "estimated_48_layer_saved_ms": (legacy_us - direct_us) * 48 / 1000.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 448, 4160])
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=11)
    parser.add_argument("--small-iterations", type=int, default=1000)
    parser.add_argument("--medium-iterations", type=int, default=100)
    parser.add_argument("--large-iterations", type=int, default=20)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--allow-other-arch", action="store_true")
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch != "gfx1201" and not args.allow_other_arch:
        raise RuntimeError(f"expected gfx1201, found {arch or props.name}")

    report: dict[str, Any] = {
        "metadata": {
            "arch": arch,
            "device": props.name,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "projection_width": PROJECTION_WIDTH,
            "z_stride": [PROJECTION_WIDTH, HEAD_DIM, 1],
            "dtype": "bfloat16",
            "fp8_dtype": str(current_platform.fp8_dtype()),
            "hip_graph": True,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "correctness": [],
        "timings": [],
    }
    for tokens in args.tokens:
        for mode in ("random", "extreme"):
            correctness = _correctness_case(tokens, mode)
            report["correctness"].append({"tokens": tokens, **correctness})
            print(json.dumps({"tokens": tokens, "correctness": correctness}, sort_keys=True))

        iterations = (
            args.small_iterations
            if tokens <= 4
            else args.medium_iterations
            if tokens <= 448
            else args.large_iterations
        )
        result = _timing_case(
            tokens,
            warmup=args.warmup,
            iterations=iterations,
            repeats=args.repeats,
        )
        report["timings"].append(result)
        print(json.dumps(result, sort_keys=True))

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
