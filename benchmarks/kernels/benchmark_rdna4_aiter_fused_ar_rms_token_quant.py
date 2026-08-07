#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Validate AITER fused AR + RMSNorm + per-token FP8 quant on gfx1201 TP2.

The reference is PyNccl all-reduce followed by vLLM fused-add RMSNorm and
native dynamic per-token FP8 quantization.  The graph-captured path mirrors
decode execution and is the number that should be used for dispatch choices.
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
from vllm.platforms import current_platform


def _cross_rank_max(value: float) -> float:
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return max(values)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-12)
    ).item()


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


def _capture(fn: Callable[[], object]):
    fn()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph.replay, graph, result


def _median_p95(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int((len(ordered) - 1) * 0.95 + 0.5))
    return statistics.median(values), ordered[p95_index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=5376)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--correctness-iterations", type=int, default=20)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("This gfx1201 benchmark requires TP world size 2")
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    pynccl = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    aiter = AiterCustomAllreduce(
        group=dist.group.WORLD, device=device, max_size=96 * 1024 * 1024
    )
    if pynccl.disabled or aiter.disabled:
        raise RuntimeError("PyNccl and AITER CustomAllreduce are required")

    fp8_dtype = current_platform.fp8_dtype()
    report = {"metadata": vars(args) | {"world_size": 2}, "results": []}
    # pathlib is not JSON serializable.
    report["metadata"]["json_output"] = (
        str(args.json_output) if args.json_output is not None else None
    )
    if rank == 0:
        print(
            "tokens stage correct graph dequant_rel_l2 residual_rel_l2 "
            "scale_rel_l2 fused_med/p95_ms reference_med/p95_ms speedup"
        )

    try:
        for tokens in args.tokens:
            generator = torch.Generator(device=device).manual_seed(
                13001 + rank * 101 + tokens
            )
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
            pack_size = 16 // inp.element_size()
            use_1stage = (
                args.hidden_size % pack_size == 0
                and args.hidden_size // pack_size <= 1024
                and tokens <= 80
            )

            ref_norm = torch.empty_like(inp)
            pynccl.all_reduce(inp, out_tensor=ref_norm)
            ref_residual = residual.clone()
            ops.fused_add_rms_norm(
                ref_norm, ref_residual, weight, args.epsilon
            )
            ref_quant, ref_scale = ops.scaled_fp8_quant(
                ref_norm, use_per_token_if_dynamic=True
            )
            ref_dequant = ref_quant.float() * ref_scale

            dequant_rel_l2 = residual_rel_l2 = scale_rel_l2 = 0.0
            fused_result = None
            for _ in range(args.correctness_iterations):
                fused_result = aiter.aiter_ca.custom_fused_ar_rms_quant(
                    inp,
                    residual,
                    weight,
                    args.epsilon,
                    use_1stage=use_1stage,
                )
                if fused_result is None:
                    raise RuntimeError(f"AITER rejected tokens={tokens}")
                fused_quant, fused_residual, fused_scale = fused_result
                torch.accelerator.synchronize()
                dequant_rel_l2 = max(
                    dequant_rel_l2,
                    _cross_rank_max(
                        _relative_l2(
                            fused_quant.float() * fused_scale, ref_dequant
                        )
                    ),
                )
                residual_rel_l2 = max(
                    residual_rel_l2,
                    _cross_rank_max(
                        _relative_l2(fused_residual, ref_residual)
                    ),
                )
                scale_rel_l2 = max(
                    scale_rel_l2,
                    _cross_rank_max(_relative_l2(fused_scale, ref_scale)),
                )
            assert fused_result is not None
            fused_quant, fused_residual, fused_scale = fused_result
            correct = bool(
                torch.isfinite(fused_quant.float()).all()
                and torch.isfinite(fused_residual).all()
                and torch.isfinite(fused_scale).all()
                and (fused_scale > 0).all()
                and dequant_rel_l2 <= 3e-2
                and residual_rel_l2 <= 2e-2
                and scale_rel_l2 <= 3e-2
            )

            reference_norm = torch.empty_like(inp)
            reference_residual = residual.clone()

            def reference_fn():
                pynccl.all_reduce(inp, out_tensor=reference_norm)
                ops.fused_add_rms_norm(
                    reference_norm,
                    reference_residual,
                    weight,
                    args.epsilon,
                )
                return ops.scaled_fp8_quant(
                    reference_norm, use_per_token_if_dynamic=True
                )

            def fused_fn():
                return aiter.aiter_ca.custom_fused_ar_rms_quant(
                    inp,
                    residual,
                    weight,
                    args.epsilon,
                    use_1stage=use_1stage,
                )

            graphs: list[torch.cuda.CUDAGraph] = []
            graph_correct = None
            if correct and args.cuda_graph:
                reference_fn, graph, _ = _capture(reference_fn)
                graphs.append(graph)
                with aiter.capture():
                    fused_fn, graph, graph_result = _capture(fused_fn)
                graphs.append(graph)
                fused_fn()
                torch.accelerator.synchronize()
                graph_quant, graph_residual, graph_scale = graph_result
                graph_correct = bool(
                    _cross_rank_max(
                        _relative_l2(
                            graph_quant.float() * graph_scale, ref_dequant
                        )
                    )
                    <= 3e-2
                    and _cross_rank_max(
                        _relative_l2(graph_residual, ref_residual)
                    )
                    <= 2e-2
                )
                correct = correct and graph_correct

            fused_raw: list[float] = []
            reference_raw: list[float] = []
            if correct:
                for repeat in range(args.repeats):
                    warmup = args.warmup if repeat == 0 else 0
                    fused_raw.append(_time_ms(fused_fn, warmup, args.iterations))
                    reference_raw.append(
                        _time_ms(reference_fn, warmup, args.iterations)
                    )
            if fused_raw:
                fused_med, fused_p95 = _median_p95(fused_raw)
                ref_med, ref_p95 = _median_p95(reference_raw)
                speedup = ref_med / fused_med
            else:
                fused_med = fused_p95 = ref_med = ref_p95 = speedup = float("nan")

            result = {
                "tokens": tokens,
                "use_1stage": use_1stage,
                "correct": correct,
                "graph_correct": graph_correct,
                "dequant_rel_l2": dequant_rel_l2,
                "residual_rel_l2": residual_rel_l2,
                "scale_rel_l2": scale_rel_l2,
                "fused_ms_raw": fused_raw,
                "reference_ms_raw": reference_raw,
                "fused_ms_median": fused_med,
                "fused_ms_p95": fused_p95,
                "reference_ms_median": ref_med,
                "reference_ms_p95": ref_p95,
                "speedup": speedup,
            }
            report["results"].append(result)
            if rank == 0:
                print(
                    f"{tokens:>6} {str(use_1stage):>5} {str(correct):>7} "
                    f"{str(graph_correct):>5} {dequant_rel_l2:>14.3e} "
                    f"{residual_rel_l2:>15.3e} {scale_rel_l2:>12.3e} "
                    f"{fused_med:>8.4f}/{fused_p95:<8.4f} "
                    f"{ref_med:>8.4f}/{ref_p95:<8.4f} {speedup:>7.3f}x"
                )
            del graphs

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
