#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-only gfx1201 TP2 one-shot all-reduce prototype.

The companion HIP source is built as an out-of-tree PyTorch extension.  It
reuses QuickReduce's already registered IPC buffers and synchronization banks,
but it is not linked into vLLM and cannot affect production dispatch.

Compile without using a GPU::

  HIP_VISIBLE_DEVICES= PYTORCH_ROCM_ARCH=gfx1201 \
    python benchmarks/kernels/benchmark_rdna4_quick_reduce_tp2_oneshot.py

Run a TP2 screen::

  VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP \
  PYTORCH_ROCM_ARCH=gfx1201 \
    torchrun --standalone --nproc-per-node=2 \
      benchmarks/kernels/benchmark_rdna4_quick_reduce_tp2_oneshot.py \
      --run-gpu --tokens 448 4160 --timing-modes eager graph \
      --json-output /tmp/gfx1201-qr-tp2-oneshot.json

The native contract is gfx1201, TP2 and contiguous BF16.  Both exact BF16
addition and production's BF16-to-FP16 communication/addition mode are tested.
Correctness includes random, extreme and NaN/Inf data, while timing is paired
and alternates production QuickReduce with the prototype in A/B/B/A order.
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
import torch.distributed as dist
from torch.utils.cpp_extension import load


TRANSPORT_IDS = {"local": 0, "remote": 1}
SCHEDULE_IDS = {"bulk": 0, "streaming": 1}


def _load_prototype(verbose: bool, build_directory: Path | None):
    source = Path(__file__).with_name(
        "quick_reduce_tp2_oneshot_prototype.cu"
    )
    repo_root = Path(__file__).resolve().parents[2]
    csrc = repo_root / "csrc"
    if not source.is_file():
        raise FileNotFoundError(source)
    if not (csrc / "quickreduce" / "quick_reduce.h").is_file():
        raise FileNotFoundError(csrc / "quickreduce" / "quick_reduce.h")

    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1201")
    os.environ.setdefault("MAX_JOBS", "2")
    if build_directory is not None:
        build_directory.mkdir(parents=True, exist_ok=True)
    flags = ["-O3", "-std=c++17", "-DUSE_ROCM"]
    return load(
        name="vllm_rdna4_qr_tp2_oneshot_prototype",
        sources=[str(source)],
        extra_include_paths=[str(csrc)],
        extra_cflags=flags,
        extra_cuda_cflags=flags,
        build_directory=(
            str(build_directory) if build_directory is not None else None
        ),
        with_cuda=True,
        verbose=verbose,
    )


def _rank_values(value: float) -> list[float]:
    values: list[float | None] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return [float(item) for item in values if item is not None]


def _rank_max(value: float) -> float:
    return max(_rank_values(value))


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def _make_case(
    case: str,
    tokens: int,
    hidden_size: int,
    device: torch.device,
    rank: int,
) -> torch.Tensor:
    shape = (tokens, hidden_size)
    if case == "random":
        generator = torch.Generator(device=device).manual_seed(
            11003 + 97 * tokens + rank
        )
        return torch.randn(
            shape,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )

    # Use a short repeated vector so correctness cases remain cheap even for
    # 40-MiB messages.  Values are first materialized as FP32 and then rounded
    # once to BF16, exactly like a model activation tensor.
    if case == "extreme":
        values = [
            0.0,
            -0.0,
            2.0**-126,
            -(2.0**-126),
            2.0**-14,
            -(2.0**-14),
            1.0,
            -1.0,
            65504.0,
            -65504.0,
            1.0e10,
            -1.0e10,
            3.0e38,
            -3.0e38,
            17.25 + rank,
            -31.5 - rank,
        ]
    elif case == "nan_inf":
        values = [
            float("nan"),
            float("inf"),
            -float("inf"),
            0.0,
            -0.0,
            1.0 + rank,
            -2.0 - rank,
            float("nan"),
            3.0,
            -4.0,
            float("inf") if rank == 0 else -float("inf"),
            -float("inf") if rank == 0 else float("inf"),
            2.0**-126,
            -(2.0**-126),
            65504.0,
            -65504.0,
        ]
    else:
        raise ValueError(f"unknown correctness case: {case}")
    pattern = torch.tensor(values, dtype=torch.float32, device=device).to(
        torch.bfloat16
    )
    repeats = math.ceil(tokens * hidden_size / pattern.numel())
    return pattern.repeat(repeats)[: tokens * hidden_size].reshape(shape)


def _semantic_comparison(
    actual: torch.Tensor, expected: torch.Tensor
) -> dict[str, Any]:
    actual_float = actual.float()
    expected_float = expected.float()
    actual_nan = torch.isnan(actual_float)
    expected_nan = torch.isnan(expected_float)
    actual_pos_inf = torch.isposinf(actual_float)
    expected_pos_inf = torch.isposinf(expected_float)
    actual_neg_inf = torch.isneginf(actual_float)
    expected_neg_inf = torch.isneginf(expected_float)
    finite = torch.isfinite(expected_float)
    finite_match = bool(
        torch.equal(actual.view(torch.int16)[finite], expected.view(torch.int16)[finite])
    )
    nan_mask_match = bool(torch.equal(actual_nan, expected_nan))
    pos_inf_match = bool(torch.equal(actual_pos_inf, expected_pos_inf))
    neg_inf_match = bool(torch.equal(actual_neg_inf, expected_neg_inf))
    bitwise_equal = bool(
        torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    )
    correct = finite_match and nan_mask_match and pos_inf_match and neg_inf_match
    mismatch = actual.view(torch.int16) != expected.view(torch.int16)
    mismatch_indices = torch.nonzero(mismatch.flatten())[:8].flatten()
    actual_flat = actual.flatten()
    expected_flat = expected.flatten()
    sample = [
        {
            "index": int(index),
            "actual": float(actual_flat[index]),
            "expected": float(expected_flat[index]),
            "actual_bits": int(actual_flat[index].view(torch.int16)),
            "expected_bits": int(expected_flat[index].view(torch.int16)),
        }
        for index in mismatch_indices.cpu().tolist()
    ]
    return {
        "correct": correct,
        "bitwise_equal": bitwise_equal,
        "finite_bitwise_equal": finite_match,
        "nan_mask_equal": nan_mask_match,
        "positive_inf_mask_equal": pos_inf_match,
        "negative_inf_mask_equal": neg_inf_match,
        "bit_mismatch_count": int(mismatch.sum().item()),
        "mismatch_sample": sample,
    }


def _capture(
    fn: Callable[[], None], collectives_per_graph: int
) -> tuple[Callable[[], None], object]:
    fn()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(collectives_per_graph):
            fn()
    graph.replay()
    torch.accelerator.synchronize()
    dist.barrier()
    return graph.replay, graph


def _timing_sample(
    fn: Callable[[], None], *, iterations: int, operations_per_call: int
) -> float:
    torch.accelerator.synchronize()
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    local_ms = start.elapsed_time(end) / (iterations * operations_per_call)
    return _rank_max(local_ms)


def _paired_abba(
    baseline: Callable[[], None],
    candidate: Callable[[], None],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
    operations_per_call: int,
) -> tuple[list[float], list[float]]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()
    dist.barrier()

    baseline_raw: list[float] = []
    candidate_raw: list[float] = []
    order = (("quick", baseline), ("oneshot", candidate))
    for repeat in range(repeats):
        sequence = order if repeat % 2 == 0 else tuple(reversed(order))
        # A/B/B/A over two adjacent timing samples.  Reversing the leading
        # backend every repeat balances slow clock or temperature drift.
        expanded = (*sequence, *reversed(sequence))
        for name, fn in expanded:
            value = _timing_sample(
                fn,
                iterations=iterations,
                operations_per_call=operations_per_call,
            )
            if name == "quick":
                baseline_raw.append(value)
            else:
                candidate_raw.append(value)
    return baseline_raw, candidate_raw


def _graph_changing_input_abba(
    baseline_replay: Callable[[], None],
    candidate_replay: Callable[[], None],
    baseline_input: torch.Tensor,
    candidate_input: torch.Tensor,
    baseline_output: torch.Tensor,
    candidate_output: torch.Tensor,
    *,
    rank: int,
    cycles: int,
) -> None:
    order = (
        (baseline_replay, baseline_input, baseline_output),
        (candidate_replay, candidate_input, candidate_output),
        (candidate_replay, candidate_input, candidate_output),
        (baseline_replay, baseline_input, baseline_output),
    )
    for cycle in range(cycles):
        for step, (replay, input_, output) in enumerate(order):
            base = float(1 + ((cycle * len(order) + step) % 32))
            input_.fill_(base + rank)
            replay()
            torch.accelerator.synchronize()
            expected = 2.0 * base + 1.0
            if not bool(torch.all(output == expected)):
                raise AssertionError(
                    "graph changing-input A/B/B/A mismatch: "
                    f"cycle={cycle} step={step} expected={expected}"
                )
    dist.barrier()


def _run_gpu(args: argparse.Namespace, extension) -> None:
    from vllm.distributed.device_communicators.quick_all_reduce import (
        QuickAllReduce,
    )

    os.environ.setdefault("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "FP")
    os.environ.setdefault("VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB", "64")
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("prototype requires exactly two torchrun ranks")
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    quick = QuickAllReduce(group=dist.group.WORLD, device=device)
    if quick.disabled:
        raise RuntimeError("QuickReduce is required")
    if quick.qr_quant_level.name != "FP":
        raise RuntimeError("prototype requires QuickReduce FP/CodecFP regime")

    configurations: list[dict[str, Any]] = []
    for schedule in args.schedules:
        if schedule == "dma":
            configurations.extend(
                {
                    "transport": "hipMemcpyPeerAsync",
                    "schedule": "dma",
                    "tile_kib": 0,
                    "grid_cap": grid_cap,
                }
                for grid_cap in args.grid_caps
            )
            continue
        configurations.extend(
            {
                "transport": transport,
                "schedule": schedule,
                "tile_kib": tile_kib,
                "grid_cap": grid_cap,
            }
            for transport in args.transports
            for tile_kib in args.tiles
            for grid_cap in args.grid_caps
        )
    report: dict[str, Any] = {
        "metadata": {
            "contract": extension.build_info(),
            "hidden_size": args.hidden_size,
            "tokens": args.tokens,
            "cast_modes": args.cast_modes,
            "correctness_cases": args.cases,
            "timing_modes": args.timing_modes,
            "configurations": configurations,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "graph_collectives": args.graph_collectives,
            "graph_transition_cycles": args.graph_transition_cycles,
            "quick_grid_cap": quick._ptr != 0,
            "link_bidirectional_gbps": args.link_bidirectional_gbps,
        },
        "correctness": [],
        "timings": [],
    }
    graph_lifetimes: list[object] = []

    def call_oneshot(
        input_: torch.Tensor,
        output: torch.Tensor,
        *,
        cast_mode: str,
        config: dict[str, Any],
    ) -> None:
        if config["schedule"] == "dma":
            extension.dma_oneshot(
                quick._ptr,
                input_,
                output,
                cast_mode == "fp16",
                config["grid_cap"],
            )
            return
        extension.oneshot(
            quick._ptr,
            input_,
            output,
            cast_mode == "fp16",
            TRANSPORT_IDS[config["transport"]],
            SCHEDULE_IDS[config["schedule"]],
            config["tile_kib"],
            config["grid_cap"],
        )

    try:
        # Strict correctness is evaluated before performance.  Every runtime
        # specialization sees all requested data classes and message sizes.
        for tokens in args.tokens:
            for cast_mode in args.cast_modes:
                quick.use_fp16_kernels = cast_mode == "fp16"
                for case in args.cases:
                    input_ = _make_case(
                        case, tokens, args.hidden_size, device, rank
                    )
                    reference = torch.empty_like(input_)
                    quick.quick_all_reduce(input_, out=reference)
                    for config in configurations:
                        output = torch.empty_like(input_)
                        call_oneshot(
                            input_, output, cast_mode=cast_mode, config=config
                        )
                        torch.accelerator.synchronize()
                        metrics = _semantic_comparison(output, reference)
                        metrics = {
                            key: (
                                bool(min(_rank_values(float(value))))
                                if isinstance(value, bool)
                                else value
                            )
                            for key, value in metrics.items()
                        }
                        result = {
                            "tokens": tokens,
                            "case": case,
                            "cast_mode": cast_mode,
                            **config,
                            **metrics,
                        }
                        report["correctness"].append(result)
                        if not metrics["correct"]:
                            raise AssertionError(
                                "one-shot correctness gate failed: "
                                f"{json.dumps(result)}"
                            )
            if rank == 0:
                print(f"correctness passed tokens={tokens}", flush=True)

        for tokens in args.tokens:
            size_bytes = tokens * args.hidden_size * 2
            for cast_mode in args.cast_modes:
                quick.use_fp16_kernels = cast_mode == "fp16"
                generator = torch.Generator(device=device).manual_seed(
                    22013 + rank + tokens
                )
                seed = torch.randn(
                    (tokens, args.hidden_size),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=generator,
                )
                for timing_mode in args.timing_modes:
                    for config in configurations:
                        baseline_input = seed.clone()
                        candidate_input = seed.clone()
                        baseline_output = torch.empty_like(seed)
                        candidate_output = torch.empty_like(seed)
                        baseline = lambda: quick.quick_all_reduce(
                            baseline_input, out=baseline_output
                        )
                        candidate = lambda config=config: call_oneshot(
                            candidate_input,
                            candidate_output,
                            cast_mode=cast_mode,
                            config=config,
                        )
                        operations_per_call = 1
                        local_lifetimes: list[object] = []
                        if timing_mode == "graph":
                            baseline, baseline_graph = _capture(
                                baseline, args.graph_collectives
                            )
                            candidate, candidate_graph = _capture(
                                candidate, args.graph_collectives
                            )
                            local_lifetimes.extend(
                                (baseline_graph, candidate_graph)
                            )
                            operations_per_call = args.graph_collectives
                            if args.graph_transition_cycles:
                                _graph_changing_input_abba(
                                    baseline,
                                    candidate,
                                    baseline_input,
                                    candidate_input,
                                    baseline_output,
                                    candidate_output,
                                    rank=rank,
                                    cycles=args.graph_transition_cycles,
                                )
                                baseline_input.copy_(seed)
                                candidate_input.copy_(seed)

                        quick_raw, oneshot_raw = _paired_abba(
                            baseline,
                            candidate,
                            warmup=args.warmup,
                            iterations=args.iterations,
                            repeats=args.repeats,
                            operations_per_call=operations_per_call,
                        )
                        quick_median = statistics.median(quick_raw)
                        oneshot_median = statistics.median(oneshot_raw)
                        payload_gbps = size_bytes / (oneshot_median * 1e6)
                        # 56 GB/s is the simultaneous bidirectional aggregate;
                        # each rank observes a 28-GB/s direction roof.
                        per_direction_roof = args.link_bidirectional_gbps / 2.0
                        result = {
                            "tokens": tokens,
                            "size_bytes": size_bytes,
                            "cast_mode": cast_mode,
                            "timing_mode": timing_mode,
                            **config,
                            "operations_per_call": operations_per_call,
                            "quick_raw_ms": quick_raw,
                            "oneshot_raw_ms": oneshot_raw,
                            "quick_median_ms": quick_median,
                            "quick_p95_ms": _percentile(quick_raw, 0.95),
                            "oneshot_median_ms": oneshot_median,
                            "oneshot_p95_ms": _percentile(
                                oneshot_raw, 0.95
                            ),
                            "speedup_vs_quick": quick_median
                            / oneshot_median,
                            "saving_us": (quick_median - oneshot_median)
                            * 1000.0,
                            "payload_gbps_per_rank": payload_gbps,
                            "bidirectional_payload_gbps": payload_gbps * 2.0,
                            "pcie_link_efficiency": payload_gbps
                            / per_direction_roof,
                            "passes_3pct_gate": oneshot_median
                            <= quick_median / 1.03,
                        }
                        report["timings"].append(result)
                        graph_lifetimes.extend(local_lifetimes)
                        if rank == 0:
                            print("timing", json.dumps(result), flush=True)

        if rank == 0 and args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(
                json.dumps(report, indent=2, allow_nan=True) + "\n",
                encoding="utf-8",
            )
            print(f"saved {args.json_output}", flush=True)
    finally:
        del graph_lifetimes
        quick.close()
        dist.destroy_process_group()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-gpu",
        action="store_true",
        help="Explicitly opt into TP2 correctness and performance tests.",
    )
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--build-directory", type=Path)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 8, 32, 448, 4160]
    )
    parser.add_argument(
        "--cast-modes",
        nargs="+",
        choices=["native", "fp16"],
        default=["native", "fp16"],
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["random", "extreme", "nan_inf"],
        default=["random", "extreme", "nan_inf"],
    )
    parser.add_argument(
        "--transports",
        nargs="+",
        choices=list(TRANSPORT_IDS),
        default=list(TRANSPORT_IDS),
    )
    parser.add_argument(
        "--schedules",
        nargs="+",
        choices=[*SCHEDULE_IDS, "dma"],
        default=list(SCHEDULE_IDS),
    )
    parser.add_argument(
        "--tiles", type=int, nargs="+", choices=[16, 32, 64], default=[16, 32, 64]
    )
    parser.add_argument(
        "--grid-caps",
        type=int,
        nargs="+",
        choices=list(range(1, 65)),
        default=[32, 48, 64],
    )
    parser.add_argument(
        "--timing-modes",
        nargs="+",
        choices=["eager", "graph"],
        default=["eager", "graph"],
    )
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--graph-collectives", type=int, default=8)
    parser.add_argument("--graph-transition-cycles", type=int, default=4)
    parser.add_argument("--link-bidirectional-gbps", type=float, default=56.0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.hidden_size <= 0 or args.hidden_size % 8:
        parser.error("--hidden-size must be a positive multiple of eight")
    if any(tokens <= 0 for tokens in args.tokens):
        parser.error("--tokens must contain only positive values")
    if args.warmup < 0 or args.iterations < 1 or args.repeats < 1:
        parser.error("warmup must be non-negative; iterations/repeats positive")
    if args.graph_collectives < 1 or args.graph_transition_cycles < 0:
        parser.error("graph counts must be positive/non-negative")
    if args.link_bidirectional_gbps <= 0:
        parser.error("--link-bidirectional-gbps must be positive")
    return args


def main() -> None:
    args = _parse_args()
    extension = _load_prototype(args.verbose_build, args.build_directory)
    print(json.dumps(dict(extension.build_info())), flush=True)
    if args.run_gpu:
        _run_gpu(args, extension)


if __name__ == "__main__":
    main()
