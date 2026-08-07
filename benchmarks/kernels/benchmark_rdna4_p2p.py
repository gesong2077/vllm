#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Measure one-way and simultaneous bidirectional ROCm P2P with PyNccl.

Run with:
  torchrun --standalone --nproc-per-node=2 \
    benchmarks/kernels/benchmark_rdna4_p2p.py \
    --json-output /tmp/r9700-p2p.json
"""

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5))
    return ordered[index]


def _enqueue(
    comm: PyNcclCommunicator,
    rank: int,
    send: torch.Tensor,
    recv: torch.Tensor,
    bidirectional: bool,
) -> None:
    peer = 1 - rank
    if bidirectional:
        comm.group_start()
        comm.send(send, peer)
        comm.recv(recv, peer)
        comm.group_end()
    elif rank == 0:
        comm.send(send, peer)
    else:
        comm.recv(recv, peer)


def _make_replay(
    comm: PyNcclCommunicator,
    rank: int,
    send: torch.Tensor,
    recv: torch.Tensor,
    bidirectional: bool,
) -> tuple[Callable[[], None], torch.cuda.CUDAGraph]:
    graph = torch.cuda.CUDAGraph()
    dist.barrier()
    with torch.cuda.graph(graph):
        _enqueue(comm, rank, send, recv, bidirectional)
    return graph.replay, graph


def _measure_ms(
    fn: Callable[[], None], warmup: int, iterations: int, repeats: int
) -> list[float]:
    raw = []
    for repeat in range(repeats):
        for _ in range(warmup if repeat == 0 else 0):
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
        raw.append(max(timings))
    return raw


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[
            4,
            64,
            256,
            1024,
            4096,
            16 * 1024,
            64 * 1024,
            256 * 1024,
            1024 * 1024,
            4 * 1024 * 1024,
            16 * 1024 * 1024,
            64 * 1024 * 1024,
            128 * 1024 * 1024,
        ],
        help="Payload sizes in bytes.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--cuda-graph", action="store_true", help="Capture one transfer per replay."
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("This P2P benchmark requires exactly two ranks")

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    if comm.disabled:
        raise RuntimeError("PyNccl is required for the P2P benchmark")

    report = {
        "metadata": {
            "world_size": 2,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "cuda_graph": args.cuda_graph,
            "cuda_graph_supported": None,
        },
        "results": [],
    }
    if rank == 0:
        print("bytes mode          median_us     p95_us aggregate_GBps")

    graph_lifetimes = []
    try:
        for size in args.sizes:
            send = torch.full((size,), 17 + rank, dtype=torch.uint8, device=device)
            recv = torch.empty_like(send)
            for mode, bidirectional in (("one_way", False), ("bidirectional", True)):
                fn = lambda: _enqueue(comm, rank, send, recv, bidirectional)
                if args.cuda_graph:
                    try:
                        fn, graph = _make_replay(
                            comm, rank, send, recv, bidirectional
                        )
                    except Exception as error:
                        # RCCL P2P graph capture is not available on every ROCm
                        # stack.  Preserve that capability result instead of
                        # losing the eager baseline to an expected hard error.
                        report["metadata"]["cuda_graph_supported"] = False
                        report["metadata"]["cuda_graph_error"] = str(error)
                        if rank == 0:
                            print(f"CUDA graph capture unsupported: {error}")
                            if args.json_output:
                                args.json_output.parent.mkdir(
                                    parents=True, exist_ok=True
                                )
                                args.json_output.write_text(
                                    json.dumps(report, indent=2) + "\n"
                                )
                                print(f"Saved capability result to {args.json_output}")
                        return
                    graph_lifetimes.append(graph)
                    report["metadata"]["cuda_graph_supported"] = True

                fn()
                torch.accelerator.synchronize()
                if rank == 1 or bidirectional:
                    expected = 17 + (1 - rank)
                    if not torch.all(recv == expected):
                        raise AssertionError(
                            f"P2P correctness failed for {size=} {mode=}"
                        )

                raw = _measure_ms(
                    fn, args.warmup, args.iterations, args.repeats
                )
                median_ms = statistics.median(raw)
                p95_ms = _percentile(raw, 0.95)
                aggregate_bytes = size * (2 if bidirectional else 1)
                aggregate_gbps = aggregate_bytes / (median_ms * 1e-3) / 1e9
                report["results"].append(
                    {
                        "size_bytes": size,
                        "mode": mode,
                        "raw_ms": raw,
                        "median_ms": median_ms,
                        "p95_ms": p95_ms,
                        "aggregate_gbps": aggregate_gbps,
                    }
                )
                if rank == 0:
                    print(
                        f"{size:9d} {mode:13s} {median_ms * 1000:10.3f} "
                        f"{p95_ms * 1000:10.3f} {aggregate_gbps:14.3f}"
                    )

        if rank == 0 and args.json_output:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(json.dumps(report, indent=2) + "\n")
            print(f"Saved raw results to {args.json_output}")
    finally:
        comm.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
