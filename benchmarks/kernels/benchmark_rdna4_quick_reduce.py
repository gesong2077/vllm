#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Compare RDNA4 QuickReduce against PyNccl on Qwen TP2 shapes.

Run with:
  VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP \
  VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=64 \
  torchrun --standalone --nproc-per-node=2 \
    benchmarks/kernels/benchmark_rdna4_quick_reduce.py
"""

import argparse
import json
import os
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce


def _time_ms(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    dist.barrier()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    local_ms = start.elapsed_time(end) / iterations

    timings = [None] * dist.get_world_size()
    dist.all_gather_object(timings, local_ms)
    return max(timings)


def _measure_ms(fn, warmup: int, iterations: int, repeats: int) -> list[float]:
    """Return one cross-rank worst-case timing for every repeat."""
    return [
        _time_ms(fn, warmup if repeat == 0 else 0, iterations)
        for repeat in range(repeats)
    ]


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5))
    return ordered[index]


def _capture(
    fn: Callable[[], torch.Tensor], collectives_per_graph: int
) -> tuple[Callable[[], None], object]:
    """Capture repeated collectives; return replay and graph lifetime."""
    fn()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(collectives_per_graph):
            fn()
    return graph.replay, graph


def _stress_graph_transitions(
    quick: QuickAllReduce,
    *,
    rank: int,
    dtype: torch.dtype,
    hidden_size: int,
    replays: int,
) -> None:
    """Interleave two captured grids while changing data every replay.

    With hidden_size=5120 and BF16, 208 and 6553 tokens produce 65 and
    2048 QuickReduce logical tiles. Under the gfx1201 64-block cap those map
    to physical grids of 33 and 64, exercising per-CTA graph epochs across
    changing grid shapes on one communicator.
    """
    captures = []
    for tokens in (208, 6553):
        inp = torch.empty((tokens, hidden_size), dtype=dtype, device=quick.device)
        out = torch.empty_like(inp)
        if not quick.should_quick_allreduce(inp):
            raise AssertionError(f"stress shape tokens={tokens} is not eligible")
        replay, graph = _capture(
            lambda inp=inp, out=out: quick.quick_all_reduce(inp, out=out),
            1,
        )
        captures.append((inp, out, replay, graph))

    order = (0, 1, 1, 0)
    for replay_index in range(replays):
        for order_index, capture_index in enumerate(order):
            inp, out, replay, _ = captures[capture_index]
            base = float(1 + ((replay_index * len(order) + order_index) % 8))
            inp.fill_(base + rank)
            if rank == 1 and (replay_index + order_index) % 11 == 0:
                time.sleep(0.001)
            replay()
            torch.accelerator.synchronize()
            expected = 2 * base + 1
            if not torch.all(out == expected).item():
                raise AssertionError(
                    "QuickReduce graph transition mismatch: "
                    f"replay={replay_index} order={order_index} "
                    f"capture={capture_index} expected={expected}"
                )

    # Verify graph -> eager and the direct empty-tensor ABI on the same object.
    eager_inp = torch.full(
        (208, hidden_size), 3 + rank, dtype=dtype, device=quick.device
    )
    eager_out = quick.quick_all_reduce(eager_inp)
    empty = torch.empty((0,), dtype=dtype, device=quick.device)
    quick.quick_all_reduce(empty, out=torch.empty_like(empty))
    torch.accelerator.synchronize()
    if not torch.all(eager_out == 7).item():
        raise AssertionError("QuickReduce graph-to-eager transition mismatch")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 512, 1024, 4096, 8192],
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Independent timing repeats; median and p95 are reported.",
    )
    parser.add_argument(
        "--json-output",
        type=Path,
        help="Optionally save metadata plus all raw timing repeats as JSON.",
    )
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Time captured collectives instead of eager launches.",
    )
    parser.add_argument(
        "--collectives-per-graph",
        type=int,
        default=1,
        help="Number of collective launches captured in each graph replay.",
    )
    parser.add_argument(
        "--backends",
        nargs="+",
        choices=["quick", "custom", "aiter", "pynccl"],
        default=["quick", "custom", "aiter", "pynccl"],
        help="Collective backends to benchmark.",
    )
    parser.add_argument(
        "--aiter-use-new",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Select AITER's new (default) or legacy custom-AR kernel.",
    )
    parser.add_argument(
        "--stress-graph-transitions",
        type=int,
        default=0,
        metavar="REPLAYS",
        help=(
            "After timing, interleave 33- and 64-CTA QuickReduce graphs this "
            "many times with changing inputs, then test graph-to-eager."
        ),
    )
    args = parser.parse_args()
    if args.collectives_per_graph < 1:
        parser.error("--collectives-per-graph must be at least one")
    if not args.cuda_graph and args.collectives_per_graph != 1:
        parser.error("--collectives-per-graph requires --cuda-graph")
    if args.stress_graph_transitions < 0:
        parser.error("--stress-graph-transitions must be non-negative")

    os.environ.setdefault("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "FP")
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("This RDNA4 benchmark currently requires world size 2")

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    group = dist.group.WORLD
    quick = QuickAllReduce(group=group, device=device)
    pynccl = PyNcclCommunicator(group=group, device=device)
    # Match CudaCommunicator's production Navi allocation.
    custom = CustomAllreduce(group=group, device=device, max_size=96 * 1024 * 1024)
    if quick.disabled or pynccl.disabled or custom.disabled:
        raise RuntimeError("QuickReduce, CustomAllreduce, and PyNccl are required")
    aiter = None
    if "aiter" in args.backends:
        try:
            aiter = AiterCustomAllreduce(
                group=group,
                device=device,
                max_size=96 * 1024 * 1024,
            )
            if aiter.disabled:
                aiter.close()
                aiter = None
        except Exception as exc:
            if rank == 0:
                print(f"AITER CustomAllreduce unavailable: {exc}")

    dtype = getattr(torch, args.dtype)
    if rank == 0:
        print(
            f"dtype={args.dtype} hidden={args.hidden_size} "
            f"cast_bf16={quick.use_fp16_kernels} "
            f"quick_regime={quick.qr_quant_level.name}"
        )
        print(
            "tokens  size_mib eligible qr_rel_l2  quick_med/p95  custom_med/p95  "
            "aiter_med/p95  pynccl_med/p95  best_GBps speedup"
        )

    report = {
        "metadata": {
            "dtype": args.dtype,
            "hidden_size": args.hidden_size,
            "world_size": dist.get_world_size(),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "quick_quantization": quick.qr_quant_level.name,
            "quick_cast_bf16": quick.use_fp16_kernels,
            "cuda_graph": args.cuda_graph,
            "collectives_per_graph": args.collectives_per_graph,
            "backends": args.backends,
            "aiter_use_new": args.aiter_use_new,
        },
        "results": [],
    }

    try:
        for tokens in args.tokens:
            generator = torch.Generator(device=device).manual_seed(1000 + rank)
            inp = torch.randn(
                (tokens, args.hidden_size),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            eligible = quick.should_quick_allreduce(inp)
            quick_out = torch.empty_like(inp)
            custom_out = torch.empty_like(inp)
            aiter_out = None
            pynccl_out = torch.empty_like(inp)

            if eligible:
                quick.quick_all_reduce(inp, out=quick_out)
            custom.all_reduce(inp, out=custom_out)
            if aiter is not None and aiter.should_custom_ar(inp):
                aiter_out = aiter.aiter_ca.custom_all_reduce(
                    inp, use_new=args.aiter_use_new
                )
            pynccl.all_reduce(inp, out_tensor=pynccl_out)
            torch.accelerator.synchronize()
            if not eligible:
                quick_rel_l2 = float("nan")
            elif quick.qr_quant_level.name != "FP":
                quick_rel_l2 = (
                    (quick_out.float() - pynccl_out.float()).norm()
                    / pynccl_out.float().norm().clamp_min(1e-12)
                ).item()
                if not torch.isfinite(quick_out).all() or quick_rel_l2 > 0.2:
                    raise AssertionError(
                        f"QuickReduce error too large: rel_l2={quick_rel_l2}"
                    )
            elif quick.use_fp16_kernels and dtype == torch.bfloat16:
                torch.testing.assert_close(
                    quick_out, pynccl_out, atol=2e-2, rtol=2e-2
                )
                quick_rel_l2 = (
                    (quick_out.float() - pynccl_out.float()).norm()
                    / pynccl_out.float().norm().clamp_min(1e-12)
                ).item()
            else:
                torch.testing.assert_close(quick_out, pynccl_out)
                quick_rel_l2 = 0.0
            torch.testing.assert_close(custom_out, pynccl_out)
            aiter_eligible = aiter_out is not None
            if aiter_eligible:
                try:
                    torch.testing.assert_close(aiter_out, pynccl_out)
                except AssertionError as exc:
                    aiter_eligible = False
                    if rank == 0:
                        first_line = str(exc).splitlines()[0]
                        print(
                            f"Rejecting unsafe AITER custom-AR for "
                            f"tokens={tokens}: {first_line}"
                        )
            graph_lifetimes = []
            quick_fn = lambda: quick.quick_all_reduce(inp, out=quick_out)
            custom_fn = lambda: custom.all_reduce(inp, out=custom_out)
            aiter_fn = (
                (
                    lambda: aiter.aiter_ca.custom_all_reduce(
                        inp, use_new=args.aiter_use_new
                    )
                )
                if aiter_eligible and aiter is not None
                else None
            )
            pynccl_fn = lambda: pynccl.all_reduce(inp, out_tensor=pynccl_out)
            if args.cuda_graph:
                if eligible and "quick" in args.backends:
                    quick_fn, graph = _capture(
                        quick_fn, args.collectives_per_graph
                    )
                    graph_lifetimes.append(graph)
                if "custom" in args.backends:
                    custom_fn, graph = _capture(
                        custom_fn, args.collectives_per_graph
                    )
                    graph_lifetimes.append(graph)
                if aiter_fn is not None and "aiter" in args.backends:
                    with aiter.capture():
                        aiter_fn, graph = _capture(
                            aiter_fn, args.collectives_per_graph
                        )
                    graph_lifetimes.append(graph)
                if "pynccl" in args.backends:
                    pynccl_fn, graph = _capture(
                        pynccl_fn, args.collectives_per_graph
                    )
                    graph_lifetimes.append(graph)
            quick_raw = (
                _measure_ms(
                    quick_fn,
                    args.warmup,
                    args.iterations,
                    args.repeats,
                )
                if eligible and "quick" in args.backends
                else []
            )
            pynccl_raw = (
                _measure_ms(
                    pynccl_fn,
                    args.warmup,
                    args.iterations,
                    args.repeats,
                )
                if "pynccl" in args.backends
                else []
            )
            custom_raw = (
                _measure_ms(
                    custom_fn,
                    args.warmup,
                    args.iterations,
                    args.repeats,
                )
                if "custom" in args.backends
                else []
            )
            aiter_raw = (
                _measure_ms(
                    aiter_fn,
                    args.warmup,
                    args.iterations,
                    args.repeats,
                )
                if aiter_fn is not None and "aiter" in args.backends
                else []
            )
            if args.cuda_graph:
                # Change the captured input in place and verify a replay. This
                # catches stale synchronization flags that timing a constant
                # input cannot detect.
                inp.fill_(rank + 0.5)
                if eligible and "quick" in args.backends:
                    quick_fn()
                if "custom" in args.backends:
                    custom_fn()
                if "pynccl" in args.backends:
                    pynccl_fn()
                torch.accelerator.synchronize()
                if eligible and {"quick", "pynccl"}.issubset(args.backends):
                    if quick.use_fp16_kernels and dtype == torch.bfloat16:
                        torch.testing.assert_close(
                            quick_out, pynccl_out, atol=2e-2, rtol=2e-2
                        )
                    else:
                        torch.testing.assert_close(quick_out, pynccl_out)
                if {"custom", "pynccl"}.issubset(args.backends):
                    torch.testing.assert_close(custom_out, pynccl_out)
            quick_ms = statistics.median(quick_raw) if quick_raw else float("nan")
            custom_ms = (
                statistics.median(custom_raw) if custom_raw else float("nan")
            )
            pynccl_ms = (
                statistics.median(pynccl_raw) if pynccl_raw else float("nan")
            )
            if args.cuda_graph and args.collectives_per_graph > 1:
                divisor = args.collectives_per_graph
                quick_raw = [value / divisor for value in quick_raw]
                custom_raw = [value / divisor for value in custom_raw]
                aiter_raw = [value / divisor for value in aiter_raw]
                pynccl_raw = [value / divisor for value in pynccl_raw]
                quick_ms = (
                    statistics.median(quick_raw) if quick_raw else float("nan")
                )
                custom_ms = (
                    statistics.median(custom_raw) if custom_raw else float("nan")
                )
                aiter_ms = (
                    statistics.median(aiter_raw) if aiter_raw else float("nan")
                )
                pynccl_ms = (
                    statistics.median(pynccl_raw) if pynccl_raw else float("nan")
                )
            else:
                aiter_ms = (
                    statistics.median(aiter_raw) if aiter_raw else float("nan")
                )
            size_bytes = inp.numel() * inp.element_size()
            timings = {}
            if custom_raw:
                timings["custom"] = custom_ms
            if aiter_raw:
                timings["aiter"] = aiter_ms
            if pynccl_raw:
                timings["pynccl"] = pynccl_ms
            if quick_raw:
                timings["quick"] = quick_ms
            best_backend, best_ms = min(timings.items(), key=lambda item: item[1])
            # For TP2 ring all-reduce the algorithmic and bus bandwidth factors
            # are both one payload per rank.
            best_gbps = size_bytes / (best_ms * 1e-3) / 1e9
            result = {
                "tokens": tokens,
                "size_bytes": size_bytes,
                "eligible": eligible,
                "aiter_eligible": aiter_eligible,
                "quick_rel_l2": quick_rel_l2,
                "best_backend": best_backend,
                "best_gbps": best_gbps,
                "timing_ms": {
                    "quick": {
                        "raw": quick_raw,
                        "median": quick_ms,
                        "p95": _percentile(quick_raw, 0.95),
                    },
                    "custom": {
                        "raw": custom_raw,
                        "median": custom_ms,
                        "p95": _percentile(custom_raw, 0.95),
                    },
                    "aiter": {
                        "raw": aiter_raw,
                        "median": aiter_ms,
                        "p95": _percentile(aiter_raw, 0.95),
                    },
                    "pynccl": {
                        "raw": pynccl_raw,
                        "median": pynccl_ms,
                        "p95": _percentile(pynccl_raw, 0.95),
                    },
                },
            }
            report["results"].append(result)
            if rank == 0:
                size_mib = size_bytes / (1024 * 1024)
                print(
                    f"{tokens:6d} {size_mib:8.2f} {str(eligible):>8s} "
                    f"{quick_rel_l2:9.3e} "
                    f"{quick_ms:7.4f}/{_percentile(quick_raw, 0.95):7.4f} "
                    f"{custom_ms:7.4f}/{_percentile(custom_raw, 0.95):7.4f} "
                    f"{aiter_ms:7.4f}/{_percentile(aiter_raw, 0.95):7.4f} "
                    f"{pynccl_ms:7.4f}/{_percentile(pynccl_raw, 0.95):7.4f} "
                    f"{best_gbps:9.2f} {pynccl_ms / best_ms:6.3f}x"
                )

        if args.stress_graph_transitions:
            _stress_graph_transitions(
                quick,
                rank=rank,
                dtype=dtype,
                hidden_size=args.hidden_size,
                replays=args.stress_graph_transitions,
            )
            report["graph_transition_stress_replays"] = (
                args.stress_graph_transitions
            )
            if rank == 0:
                print(
                    "QuickReduce graph transition stress passed: "
                    f"{args.stress_graph_transitions} A/B/B/A cycles"
                )

        if rank == 0 and args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Saved raw results to {args.json_output}")
    finally:
        quick.close()
        custom.close()
        if aiter is not None:
            aiter.close()
        pynccl.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
