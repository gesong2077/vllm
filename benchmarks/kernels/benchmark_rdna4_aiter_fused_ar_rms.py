#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Validate AITER fused all-reduce + RMSNorm on gfx1201 TP2.

The benchmark deliberately compares the fused kernel with the production
PyNccl + vLLM fused-add-RMSNorm sequence.  Correctness is checked before a
shape is timed; unsafe shapes are reported and skipped instead of producing a
misleading performance number.

Run with:
  torchrun --standalone --nproc-per-node=2 \
    benchmarks/kernels/benchmark_rdna4_aiter_fused_ar_rms.py --cuda-graph
"""

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist

import vllm._custom_ops as ops
from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator


def _cross_rank_max(value: float) -> float:
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return max(values)


def _time_ms(fn: Callable[[], object], warmup: int, iterations: int) -> float:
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
    return _cross_rank_max(start.elapsed_time(end) / iterations)


def _capture(
    fn: Callable[[], object],
) -> tuple[Callable[[], None], object, object]:
    fn()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured_result = fn()
    return graph.replay, graph, captured_result


def _median_p95(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int((len(ordered) - 1) * 0.95 + 0.5))
    return statistics.median(values), ordered[p95_index]


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-12)
    ).item()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64]
    )
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--correctness-iterations",
        type=int,
        default=10,
        help="Number of repeated fused launches checked before timing.",
    )
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument(
        "--stage",
        choices=["auto", "one", "two"],
        default="auto",
        help="Override AITER's one-stage/two-stage fused-kernel selection.",
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("This gfx1201 benchmark requires TP world size 2")

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    group = dist.group.WORLD
    pynccl = PyNcclCommunicator(group=group, device=device)
    aiter = AiterCustomAllreduce(
        group=group,
        device=device,
        max_size=96 * 1024 * 1024,
    )
    if pynccl.disabled or aiter.disabled:
        raise RuntimeError("PyNccl and AITER CustomAllreduce are required")

    report = {
        "metadata": {
            "hidden_size": args.hidden_size,
            "epsilon": args.epsilon,
            "world_size": dist.get_world_size(),
            "dtype": "bfloat16",
            "cuda_graph": args.cuda_graph,
            "stage": args.stage,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "correctness_iterations": args.correctness_iterations,
        },
        "results": [],
    }

    if rank == 0:
        print(
            "tokens use_1stage correct out_rel_l2 residual_rel_l2 "
            "aiter_med/p95_ms pynccl_rms_med/p95_ms speedup"
        )

    try:
        for tokens in args.tokens:
            generator = torch.Generator(device=device).manual_seed(7300 + rank)
            inp = torch.randn(
                (tokens, args.hidden_size),
                dtype=torch.bfloat16,
                device=device,
                generator=generator,
            )
            residual = torch.randn(
                inp.shape,
                dtype=inp.dtype,
                device=device,
                generator=generator,
            )
            weight = torch.randn(
                (args.hidden_size,),
                dtype=inp.dtype,
                device=device,
                generator=generator,
            )

            # Match vLLM's production eligibility rule for hidden=5120.
            pack_size = 16 // inp.element_size()
            auto_use_1stage = (
                args.hidden_size % pack_size == 0
                and args.hidden_size // pack_size <= 1024
                and tokens <= 80
            )
            use_1stage = (
                auto_use_1stage if args.stage == "auto" else args.stage == "one"
            )

            ref_input = torch.empty_like(inp)
            pynccl.all_reduce(inp, out_tensor=ref_input)
            ref_residual = residual.clone()
            ops.fused_add_rms_norm(
                ref_input, ref_residual, weight, args.epsilon
            )
            out_rel_l2 = 0.0
            residual_rel_l2 = 0.0
            fused_out = fused_residual = None
            for _ in range(args.correctness_iterations):
                fused = aiter.aiter_ca.custom_fused_ar_rms(
                    inp,
                    residual,
                    weight,
                    args.epsilon,
                    use_1stage=use_1stage,
                )
                if fused is None:
                    raise RuntimeError(f"AITER rejected tokens={tokens}")
                fused_out, fused_residual = fused
                torch.accelerator.synchronize()
                out_rel_l2 = max(
                    out_rel_l2,
                    _cross_rank_max(_relative_l2(fused_out, ref_input)),
                )
                residual_rel_l2 = max(
                    residual_rel_l2,
                    _cross_rank_max(
                        _relative_l2(fused_residual, ref_residual)
                    ),
                )
            assert fused_out is not None and fused_residual is not None
            correct = bool(
                torch.isfinite(fused_out).all()
                and torch.isfinite(fused_residual).all()
                and out_rel_l2 <= 2e-2
                and residual_rel_l2 <= 2e-2
            )
            row_out_rel_l2 = [
                _relative_l2(fused_out[row], ref_input[row])
                for row in range(tokens)
            ]
            row_residual_rel_l2 = [
                _relative_l2(fused_residual[row], ref_residual[row])
                for row in range(tokens)
            ]
            local_only_residual = (inp + residual).to(inp.dtype)
            row_residual_vs_local_only = [
                _relative_l2(fused_residual[row], local_only_residual[row])
                for row in range(tokens)
            ]
            row_residual_vs_residual_only = [
                _relative_l2(fused_residual[row], residual[row])
                for row in range(tokens)
            ]

            aiter_raw: list[float] = []
            pynccl_raw: list[float] = []
            graph_correct: bool | None = None
            graph_lifetimes = []
            if correct:
                # Persistent outputs mirror graph replay.  The reference
                # residual is intentionally reused: production also consumes
                # and rewrites a live residual without an extra reset copy.
                reference_input = torch.empty_like(inp)
                reference_residual = residual.clone()

                def pynccl_rms_fn():
                    pynccl.all_reduce(inp, out_tensor=reference_input)
                    ops.fused_add_rms_norm(
                        reference_input,
                        reference_residual,
                        weight,
                        args.epsilon,
                    )

                def aiter_fn():
                    return aiter.aiter_ca.custom_fused_ar_rms(
                        inp,
                        residual,
                        weight,
                        args.epsilon,
                        use_1stage=use_1stage,
                    )

                if args.cuda_graph:
                    pynccl_rms_fn, graph, _ = _capture(pynccl_rms_fn)
                    graph_lifetimes.append(graph)
                    with aiter.capture():
                        aiter_fn, graph, graph_result = _capture(aiter_fn)
                    graph_lifetimes.append(graph)
                    assert isinstance(graph_result, tuple)
                    aiter_fn()
                    torch.accelerator.synchronize()
                    graph_out, graph_residual = graph_result
                    graph_out_rel_l2 = _cross_rank_max(
                        _relative_l2(graph_out, ref_input)
                    )
                    graph_residual_rel_l2 = _cross_rank_max(
                        _relative_l2(graph_residual, ref_residual)
                    )
                    graph_correct = bool(
                        torch.isfinite(graph_out).all()
                        and torch.isfinite(graph_residual).all()
                        and graph_out_rel_l2 <= 2e-2
                        and graph_residual_rel_l2 <= 2e-2
                    )
                    if not graph_correct:
                        correct = False

                for repeat in range(args.repeats):
                    warmup = args.warmup if repeat == 0 else 0
                    aiter_raw.append(_time_ms(aiter_fn, warmup, args.iterations))
                    pynccl_raw.append(
                        _time_ms(pynccl_rms_fn, warmup, args.iterations)
                    )

            if aiter_raw:
                aiter_med, aiter_p95 = _median_p95(aiter_raw)
                pynccl_med, pynccl_p95 = _median_p95(pynccl_raw)
                speedup = pynccl_med / aiter_med
            else:
                aiter_med = aiter_p95 = pynccl_med = pynccl_p95 = speedup = float(
                    "nan"
                )

            result = {
                "tokens": tokens,
                "use_1stage": use_1stage,
                "correct": correct,
                "graph_correct": graph_correct,
                "out_rel_l2": out_rel_l2,
                "residual_rel_l2": residual_rel_l2,
                "row_out_rel_l2": row_out_rel_l2,
                "row_residual_rel_l2": row_residual_rel_l2,
                "row_residual_vs_local_only": row_residual_vs_local_only,
                "row_residual_vs_residual_only": row_residual_vs_residual_only,
                "aiter_ms_raw": aiter_raw,
                "pynccl_rms_ms_raw": pynccl_raw,
                "aiter_ms_median": aiter_med,
                "aiter_ms_p95": aiter_p95,
                "pynccl_rms_ms_median": pynccl_med,
                "pynccl_rms_ms_p95": pynccl_p95,
                "speedup": speedup,
            }
            report["results"].append(result)
            if rank == 0:
                print(
                    f"{tokens:>6} {str(use_1stage):>10} {str(correct):>7} "
                    f"{out_rel_l2:>10.3e} {residual_rel_l2:>15.3e} "
                    f"{aiter_med:>8.4f}/{aiter_p95:<8.4f} "
                    f"{pynccl_med:>8.4f}/{pynccl_p95:<8.4f} {speedup:>7.3f}x"
                )
                if not correct and tokens <= 16:
                    print(
                        "       row_out_rel_l2="
                        + ",".join(f"{value:.3e}" for value in row_out_rel_l2)
                    )
                    print(
                        "       row_res_rel_l2="
                        + ",".join(
                            f"{value:.3e}" for value in row_residual_rel_l2
                        )
                    )
                    print(
                        "       row_res_vs_local="
                        + ",".join(
                            f"{value:.3e}"
                            for value in row_residual_vs_local_only
                        )
                    )
                    print(
                        "       row_res_vs_residual="
                        + ",".join(
                            f"{value:.3e}"
                            for value in row_residual_vs_residual_only
                        )
                    )
            del graph_lifetimes

        if rank == 0 and args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(
                json.dumps(report, indent=2, allow_nan=True) + "\n",
                encoding="utf-8",
            )
    finally:
        aiter.close()
        pynccl.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
