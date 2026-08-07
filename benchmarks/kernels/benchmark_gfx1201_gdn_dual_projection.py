#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Measure a fixed-shape gfx1201 Qwen3.5 GDN projection fusion prototype.

This benchmark compares the production sequence

``block-FP8 in_proj_qkvz -> BF16 in_proj_ba``

against a benchmark-only HIP kernel containing the same two reduction orders
in one launch.  No vLLM dispatch is modified.  The default rotating weight set
is larger than R9700 L2 and both eager and HIP Graph execution are reported.
"""

import argparse
import json
import math
import os
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units


K = 5120
QKVZ_N = 8192
BA_N = 48
BLOCK = 128
EXPECTED_GRID = 32


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * percentile))
    return ordered[index]


def _summarize(values: list[float]) -> dict[str, Any]:
    return {
        "raw_us": values,
        "median_us": statistics.median(values),
        "p95_us": _percentile(values, 0.95),
        "min_us": min(values),
        "max_us": max(values),
    }


def _time_rotating(
    fn: Callable[[int], Any],
    rotations: int,
    iterations: int,
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for index in range(iterations * rotations):
        fn(index % rotations)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / (iterations * rotations)


def _abba(
    baseline: Callable[[int], Any],
    fused: Callable[[int], Any],
    *,
    rotations: int,
    iterations: int,
    repeats: int,
) -> tuple[list[float], list[float]]:
    baseline_values: list[float] = []
    fused_values: list[float] = []
    for repeat in range(repeats):
        order = ((baseline, baseline_values), (fused, fused_values))
        if repeat % 2:
            order = tuple(reversed(order))
        for fn, values in order:
            values.append(_time_rotating(fn, rotations, iterations))
    return baseline_values, fused_values


def _capture_rotating_graphs(
    functions: list[Callable[[], Any]],
) -> tuple[list[torch.cuda.CUDAGraph], list[Any]]:
    graphs: list[torch.cuda.CUDAGraph] = []
    outputs: list[Any] = []
    for fn in functions:
        # Warm-up allocations and lazy dispatch outside capture.
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = fn()
        graphs.append(graph)
        outputs.append(output)
    torch.cuda.synchronize()
    return graphs, outputs


def _load_prototype(source: Path, verbose: bool):
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1201")
    return load(
        name="gfx1201_gdn_dual_projection_prototype",
        sources=[str(source)],
        extra_cuda_cflags=["-O3", "--offload-arch=gfx1201"],
        verbose=verbose,
    )


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument(
        "--cold-weight-mib",
        type=int,
        default=160,
        help="Rotate at least this many MiB of qkvz weights.",
    )
    parser.add_argument(
        "--execution",
        choices=("eager", "graph", "both"),
        default="both",
    )
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument(
        "--implementation",
        choices=("prototype", "production"),
        default="prototype",
        help="Use the benchmark JIT prototype or rebuilt vLLM operator.",
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("This benchmark is specialized for Radeon R9700")
    if current_platform.fp8_dtype() is not torch.float8_e4m3fn:
        raise RuntimeError("The prototype requires OCP float8_e4m3fn")
    runtime_grid = num_compute_units()
    if runtime_grid != EXPECTED_GRID:
        raise RuntimeError(
            f"The fixed prototype requires grid={EXPECTED_GRID}, got {runtime_grid}"
        )

    prototype = None
    if args.implementation == "prototype":
        source = Path(__file__).with_name(
            "gfx1201_gdn_dual_projection_prototype.cu"
        )
        prototype = _load_prototype(source, args.verbose_build)
    elif not hasattr(torch.ops._rocm_C, "gfx1201_gdn_dual_projection"):
        raise RuntimeError(
            "production operator is unavailable; rebuild vLLM with gfx1201"
        )
    device = torch.device("cuda:0")
    torch.accelerator.set_device_index(device)
    fp8 = torch.float8_e4m3fn

    q_weight_bytes = QKVZ_N * K
    rotations = max(
        2,
        min(8, math.ceil(args.cold_weight_mib * 1024**2 / q_weight_bytes)),
    )
    torch.manual_seed(7357)
    hidden = torch.randn((1, K), dtype=torch.bfloat16, device=device)
    q_activation = torch.randint(
        -4, 5, (1, K), dtype=torch.int8, device=device
    ).to(fp8)
    q_activation_scale = torch.rand(
        (1, K // BLOCK), dtype=torch.float32, device=device
    ) * 0.03 + 0.001

    q_weights = []
    q_weight_scales = []
    ba_weights = []
    q_outputs = []
    ba_outputs = []
    for rotation in range(rotations):
        # Initialize finite data. Separate allocations are what make the
        # weight stream cold; identical values do not permit load elimination.
        q_weight = torch.empty((QKVZ_N, K), dtype=fp8, device=device)
        q_weight.fill_(0.125 + rotation * 0.125)
        q_weights.append(q_weight)
        q_weight_scales.append(
            torch.rand(
                (QKVZ_N // BLOCK, K // BLOCK),
                dtype=torch.float32,
                device=device,
            )
            * 0.03
            + 0.001
        )
        ba_weights.append(
            torch.randn((BA_N, K), dtype=torch.bfloat16, device=device)
        )
        q_outputs.append(
            torch.empty((1, QKVZ_N), dtype=torch.bfloat16, device=device)
        )
        ba_outputs.append(
            torch.empty((1, BA_N), dtype=torch.bfloat16, device=device)
        )

    def qkvz(index: int):
        torch.ops._rocm_C.wvSplitKQBlock(
            q_weights[index],
            q_activation,
            None,
            q_outputs[index],
            q_activation_scale,
            q_weight_scales[index],
            runtime_grid,
        )
        return q_outputs[index]

    def ba(index: int):
        return ops.wvSplitK(ba_weights[index], hidden, runtime_grid)

    def baseline(index: int):
        qkvz(index)
        return ba(index)

    def fused(index: int):
        if prototype is not None:
            prototype.fused_qkvz_fp8_ba_bf16(
                q_weights[index],
                q_activation,
                q_activation_scale,
                q_weight_scales[index],
                hidden,
                ba_weights[index],
                q_outputs[index],
                ba_outputs[index],
            )
        else:
            ops.gfx1201_gdn_dual_projection(
                q_weights[index],
                q_activation,
                q_activation_scale,
                q_weight_scales[index],
                hidden,
                ba_weights[index],
                q_outputs[index],
                ba_outputs[index],
            )
        return q_outputs[index], ba_outputs[index]

    # Strict correctness against the actual production kernels. This checks
    # the reduction order, not merely a broad model-level tolerance.
    def check_pattern(
        activation_scale: torch.Tensor,
        weight_scale: torch.Tensor,
    ) -> dict[str, Any]:
        q_reference = ops.wvSplitKQBlock(
            q_weights[0],
            q_activation,
            torch.bfloat16,
            activation_scale,
            weight_scale,
            runtime_grid,
        )
        ba_reference = ba(0)
        if prototype is not None:
            prototype.fused_qkvz_fp8_ba_bf16(
                q_weights[0],
                q_activation,
                activation_scale,
                weight_scale,
                hidden,
                ba_weights[0],
                q_outputs[0],
                ba_outputs[0],
            )
        else:
            ops.gfx1201_gdn_dual_projection(
                q_weights[0],
                q_activation,
                activation_scale,
                weight_scale,
                hidden,
                ba_weights[0],
                q_outputs[0],
                ba_outputs[0],
            )
        torch.cuda.synchronize()
        q_error = (q_outputs[0].float() - q_reference.float()).abs()
        ba_error = (ba_outputs[0].float() - ba_reference.float()).abs()
        return {
            "qkvz_bitwise_equal": torch.equal(q_outputs[0], q_reference),
            "qkvz_max_abs_error": q_error.max().item(),
            "qkvz_nonzero_error_count": (q_error != 0).sum().item(),
            "ba_bitwise_equal": torch.equal(ba_outputs[0], ba_reference),
            "ba_max_abs_error": ba_error.max().item(),
            "ba_nonzero_error_count": (ba_error != 0).sum().item(),
        }

    random_correctness = check_pattern(
        q_activation_scale,
        q_weight_scales[0],
    )
    extreme_values = torch.tensor(
        [2.0**-12, 2.0**-5, 1.0, 2.0**4],
        dtype=torch.float32,
        device=device,
    )
    extreme_activation_scale = extreme_values[
        torch.arange(K // BLOCK, device=device) % extreme_values.numel()
    ].view(1, -1)
    extreme_weight_scale = extreme_values[
        torch.arange(
            QKVZ_N // BLOCK * (K // BLOCK),
            device=device,
        )
        % extreme_values.numel()
    ].view(QKVZ_N // BLOCK, K // BLOCK)
    extreme_correctness = check_pattern(
        extreme_activation_scale,
        extreme_weight_scale,
    )
    correctness = {
        "random": random_correctness,
        "extreme_scales": extreme_correctness,
    }
    if not all(
        result["qkvz_bitwise_equal"] and result["ba_bitwise_equal"]
        for result in correctness.values()
    ):
        raise AssertionError(f"prototype changed projection semantics: {correctness}")

    for index in range(args.warmup * rotations):
        baseline(index % rotations)
        fused(index % rotations)
    torch.cuda.synchronize()

    report: dict[str, Any] = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "shape_qkvz": [1, QKVZ_N, K],
            "shape_ba": [1, BA_N, K],
            "rotations": rotations,
            "cold_weight_mib": args.cold_weight_mib,
            "runtime_grid": runtime_grid,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "execution": args.execution,
            "implementation": args.implementation,
            "production_dispatch_modified": args.implementation == "production",
        },
        "correctness": correctness,
        "results": {},
    }

    if args.execution in ("eager", "both"):
        q_values = [
            _time_rotating(qkvz, rotations, args.iterations)
            for _ in range(args.repeats)
        ]
        ba_values = [
            _time_rotating(ba, rotations, args.iterations)
            for _ in range(args.repeats)
        ]
        baseline_values, fused_values = _abba(
            baseline,
            fused,
            rotations=rotations,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        report["results"]["eager"] = {
            "qkvz": _summarize(q_values),
            "ba": _summarize(ba_values),
            "sequential": _summarize(baseline_values),
            "fused": _summarize(fused_values),
        }

    graph_keepalive: list[Any] = []
    if args.execution in ("graph", "both"):
        q_graphs, q_graph_outputs = _capture_rotating_graphs(
            [lambda i=i: qkvz(i) for i in range(rotations)]
        )
        ba_graphs, ba_graph_outputs = _capture_rotating_graphs(
            [lambda i=i: ba(i) for i in range(rotations)]
        )
        baseline_graphs, baseline_graph_outputs = _capture_rotating_graphs(
            [lambda i=i: baseline(i) for i in range(rotations)]
        )
        fused_graphs, fused_graph_outputs = _capture_rotating_graphs(
            [lambda i=i: fused(i) for i in range(rotations)]
        )
        graph_keepalive.extend(
            [
                q_graph_outputs,
                ba_graph_outputs,
                baseline_graph_outputs,
                fused_graph_outputs,
            ]
        )

        def replay(graphs: list[torch.cuda.CUDAGraph], index: int) -> None:
            graphs[index].replay()

        q_replay = lambda index: replay(q_graphs, index)
        ba_replay = lambda index: replay(ba_graphs, index)
        baseline_replay = lambda index: replay(baseline_graphs, index)
        fused_replay = lambda index: replay(fused_graphs, index)
        for index in range(args.warmup * rotations):
            baseline_replay(index % rotations)
            fused_replay(index % rotations)
        torch.cuda.synchronize()

        q_values = [
            _time_rotating(q_replay, rotations, args.iterations)
            for _ in range(args.repeats)
        ]
        ba_values = [
            _time_rotating(ba_replay, rotations, args.iterations)
            for _ in range(args.repeats)
        ]
        baseline_values, fused_values = _abba(
            baseline_replay,
            fused_replay,
            rotations=rotations,
            iterations=args.iterations,
            repeats=args.repeats,
        )
        report["results"]["graph"] = {
            "qkvz": _summarize(q_values),
            "ba": _summarize(ba_values),
            "sequential": _summarize(baseline_values),
            "fused": _summarize(fused_values),
        }

    for execution, result in report["results"].items():
        baseline_us = result["sequential"]["median_us"]
        fused_us = result["fused"]["median_us"]
        saved_us = baseline_us - fused_us
        result["saved_us_per_gdn_layer"] = saved_us
        result["saved_us_per_48_gdn_layers"] = saved_us * 48
        result["speedup"] = baseline_us / fused_us
        result["meets_3us_per_layer_gate"] = saved_us >= 3.0
        print(
            f"{execution:>5s}: qkvz={result['qkvz']['median_us']:.3f} us "
            f"ba={result['ba']['median_us']:.3f} us "
            f"sequential={baseline_us:.3f} us fused={fused_us:.3f} us "
            f"saved={saved_us:.3f} us/layer "
            f"({saved_us * 48:.3f} us/48 layers)"
        )
    print(f"correctness={correctness}")

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
