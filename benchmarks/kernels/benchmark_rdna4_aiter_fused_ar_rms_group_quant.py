#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Validate AITER fused AR + RMSNorm + group-FP8 quant on gfx1201 TP2.

The production reference is PyNccl AllReduce followed by vLLM's native
fused-add-RMSNorm and per-token-group FP8 quantization.  Besides timing the
CUDA/HIP graph path, this benchmark checks the dequantized activation,
residual carry and group scales for random, high-dynamic-range and zero-group
inputs. With ``--allreduce-output`` it also exercises Qwen's production
fan-out: the pre-residual all-reduce is mirrored into an independent
row-parallel output tensor. Unsafe shapes are never timed as if they were
valid.

Run with:
  torchrun --standalone --nproc-per-node=2 \
    benchmarks/kernels/benchmark_rdna4_aiter_fused_ar_rms_group_quant.py \
    --tokens 1 2 4 8 --cases random dynamic zero-group \
    --cuda-graph --allreduce-output
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path

import torch
import torch.distributed as dist

import vllm._custom_ops as ops
from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
    AiterCustomAllreduce,
)
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform


def _cross_rank_max(value: float) -> float:
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return max(values)


def _cross_rank_min(value: float) -> float:
    values = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return min(values)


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
) -> tuple[Callable[[], None], torch.cuda.CUDAGraph, object]:
    fn()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = fn()
    return graph.replay, graph, result


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-12)
    ).item()


def _median_p95(values: list[float]) -> tuple[float, float]:
    ordered = sorted(values)
    p95_index = min(len(ordered) - 1, int((len(ordered) - 1) * 0.95 + 0.5))
    return statistics.median(values), ordered[p95_index]


def _dequantize(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return value.float() * scale.repeat_interleave(
        value.shape[-1] // scale.shape[-1], dim=-1
    )


def _make_input(
    tokens: int,
    hidden_size: int,
    device: torch.device,
    rank: int,
    case: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(
        7300 + 101 * rank + 1009 * tokens
    )
    inp = torch.randn(
        (tokens, hidden_size),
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
        (hidden_size,),
        dtype=inp.dtype,
        device=device,
        generator=generator,
    )
    if case == "dynamic":
        # Exercise both very small and near-BF16-overflow-free large values.
        inp[:, :128] *= 1e-3
        residual[:, 128:256] *= 128
        weight[256:384] *= 32
    elif case == "zero-group":
        # AITER intentionally writes scale=1 for an all-zero group while the
        # native quantizer clamps it to eps/fp8_max.  Both are numerically
        # equivalent because the quantized values are zero; non-zero groups
        # must still match their reference scales.
        inp[:, :128] = 0
        residual[:, :128] = 0
        weight[:128] = 0
    return inp, residual, weight


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["random", "dynamic", "zero-group"],
        default=["random", "dynamic", "zero-group"],
    )
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--quant-epsilon", type=float, default=1e-10)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--correctness-iterations", type=int, default=20)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument(
        "--stress-varying-input",
        action="store_true",
        help=(
            "change the registered input before every graph replay and check "
            "the exact mirrored all-reduce output"
        ),
    )
    parser.add_argument(
        "--rank-delay-us",
        type=int,
        default=0,
        help="delay rank 1 before each stress replay to exercise peer skew",
    )
    parser.add_argument(
        "--allreduce-output",
        action="store_true",
        help=(
            "mirror the pre-residual all-reduce into an independent output "
            "buffer, matching Qwen's row-parallel output[:] contract"
        ),
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if args.hidden_size % args.group_size:
        raise ValueError("hidden size must be divisible by group size")
    if args.stress_varying_input and (
        not args.cuda_graph or not args.allreduce_output
    ):
        raise ValueError(
            "--stress-varying-input requires --cuda-graph and "
            "--allreduce-output"
        )
    if args.rank_delay_us < 0:
        raise ValueError("--rank-delay-us cannot be negative")

    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("This gfx1201 benchmark requires TP world size 2")

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    pynccl = PyNcclCommunicator(group=dist.group.WORLD, device=device)
    aiter = AiterCustomAllreduce(
        group=dist.group.WORLD,
        device=device,
        max_size=96 * 1024 * 1024,
    )
    if pynccl.disabled or aiter.disabled:
        raise RuntimeError("PyNccl and AITER CustomAllreduce are required")
    if (
        args.allreduce_output
        and not aiter.supports_per_group_quant_allreduce_output
    ):
        raise RuntimeError(
            "The installed AITER Python/native ABI lacks allreduce_output"
        )

    fp8_dtype = current_platform.fp8_dtype()
    report = {
        "metadata": {
            "hidden_size": args.hidden_size,
            "group_size": args.group_size,
            "epsilon": args.epsilon,
            "quant_epsilon": args.quant_epsilon,
            "world_size": dist.get_world_size(),
            "dtype": "bfloat16",
            "fp8_dtype": str(fp8_dtype),
            "cuda_graph": args.cuda_graph,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "correctness_iterations": args.correctness_iterations,
            "allreduce_output": args.allreduce_output,
            "stress_varying_input": args.stress_varying_input,
            "rank_delay_us": args.rank_delay_us,
        },
        "results": [],
    }

    if rank == 0:
        print(
            "case tokens correct graph dequant_rel_l2 residual_rel_l2 "
            "ar_output_rel_l2 scale_rel_l2 aiter_med/p95_ms "
            "reference_med/p95_ms speedup"
        )

    try:
        for case in args.cases:
            for tokens in args.tokens:
                inp, residual, weight = _make_input(
                    tokens, args.hidden_size, device, rank, case
                )
                input_seed = inp.clone()
                residual_seed = residual.clone()
                allreduce_output = (
                    torch.empty_like(inp) if args.allreduce_output else None
                )
                pack_size = 16 // inp.element_size()
                use_1stage = (
                    args.hidden_size % pack_size == 0
                    and args.hidden_size // pack_size <= 1024
                    and tokens <= 80
                )

                ref_input = torch.empty_like(inp)
                pynccl.all_reduce(inp, out_tensor=ref_input)
                ref_allreduce = ref_input.clone()
                ref_residual = residual_seed.clone()
                ops.fused_add_rms_norm(
                    ref_input, ref_residual, weight, args.epsilon
                )
                ref_quant, ref_scale = per_token_group_quant_fp8(
                    ref_input,
                    args.group_size,
                    eps=args.quant_epsilon,
                    dtype=fp8_dtype,
                    use_ue8m0=False,
                )
                ref_dequant = _dequantize(ref_quant, ref_scale)

                dequant_rel_l2 = 0.0
                residual_rel_l2 = 0.0
                allreduce_output_rel_l2 = 0.0
                scale_rel_l2 = 0.0
                quant_exact_fraction = 0.0
                fused_result = None
                for _ in range(args.correctness_iterations):
                    fused_result = (
                        aiter.aiter_ca.custom_fused_ar_rms_per_group_quant(
                            inp,
                            residual,
                            weight,
                            args.epsilon,
                            group_size=args.group_size,
                            use_1stage=use_1stage,
                            allreduce_output=allreduce_output,
                        )
                    )
                    if fused_result is None:
                        raise RuntimeError(f"AITER rejected tokens={tokens}")
                    fused_quant, fused_residual, fused_scale = fused_result
                    torch.accelerator.synchronize()
                    fused_dequant = _dequantize(fused_quant, fused_scale)
                    dequant_rel_l2 = max(
                        dequant_rel_l2,
                        _cross_rank_max(_relative_l2(fused_dequant, ref_dequant)),
                    )
                    residual_rel_l2 = max(
                        residual_rel_l2,
                        _cross_rank_max(
                            _relative_l2(fused_residual, ref_residual)
                        ),
                    )
                    if args.allreduce_output:
                        assert allreduce_output is not None
                        allreduce_output_rel_l2 = max(
                            allreduce_output_rel_l2,
                            _cross_rank_max(
                                _relative_l2(allreduce_output, ref_allreduce)
                            ),
                        )
                    # Ignore reference-near-zero groups: AITER's scale=1
                    # zero-group convention differs but has identical output.
                    nonzero = ref_scale > args.quant_epsilon
                    if nonzero.any():
                        scale_rel_l2 = max(
                            scale_rel_l2,
                            _cross_rank_max(
                                _relative_l2(
                                    fused_scale[nonzero], ref_scale[nonzero]
                                )
                            ),
                        )
                    quant_exact_fraction = min(
                        quant_exact_fraction or 1.0,
                        _cross_rank_min(
                            1.0
                            - (fused_quant != ref_quant)
                            .float()
                            .mean()
                            .item()
                        ),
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
                    and allreduce_output_rel_l2 <= 2e-2
                    and scale_rel_l2 <= 3e-2
                )

                aiter_raw: list[float] = []
                reference_raw: list[float] = []
                graph_correct: bool | None = None
                graph_varying_input_correct: bool | None = None
                graph_lifetimes: list[torch.cuda.CUDAGraph] = []
                if correct:
                    reference_input = torch.empty_like(inp)
                    reference_residual = residual.clone()

                    def reference_fn():
                        pynccl.all_reduce(inp, out_tensor=reference_input)
                        ops.fused_add_rms_norm(
                            reference_input,
                            reference_residual,
                            weight,
                            args.epsilon,
                        )
                        return per_token_group_quant_fp8(
                            reference_input,
                            args.group_size,
                            eps=args.quant_epsilon,
                            dtype=fp8_dtype,
                            use_ue8m0=False,
                        )

                    def aiter_fn():
                        return (
                            aiter.aiter_ca.custom_fused_ar_rms_per_group_quant(
                                inp,
                                residual,
                                weight,
                                args.epsilon,
                            group_size=args.group_size,
                            use_1stage=use_1stage,
                            allreduce_output=allreduce_output,
                            )
                        )

                    if args.cuda_graph:
                        reference_fn, graph, _ = _capture(reference_fn)
                        graph_lifetimes.append(graph)
                        with aiter.capture():
                            aiter_fn, graph, graph_result = _capture(aiter_fn)
                        graph_lifetimes.append(graph)
                        assert isinstance(graph_result, tuple)
                        if args.stress_varying_input:
                            assert allreduce_output is not None
                            local_stress_correct = True
                            for iteration in range(args.correctness_iterations):
                                base = float(iteration % 31)
                                inp.fill_(base + rank * 0.25)
                                if rank == 1 and args.rank_delay_us:
                                    time.sleep(args.rank_delay_us / 1_000_000.0)
                                aiter_fn()
                                torch.accelerator.synchronize()
                                expected = 2.0 * base + 0.25
                                local_stress_correct = (
                                    local_stress_correct
                                    and bool(
                                        torch.all(allreduce_output == expected).item()
                                    )
                                )
                            graph_varying_input_correct = bool(
                                _cross_rank_min(float(local_stress_correct))
                            )
                            # Restore the ordinary correctness/timing input and
                            # replay once so persistent graph outputs match the
                            # reference tensors computed above.
                            inp.copy_(input_seed)
                            aiter_fn()
                            torch.accelerator.synchronize()
                            if not graph_varying_input_correct:
                                correct = False
                        graph_correct = True
                        for _ in range(args.correctness_iterations):
                            aiter_fn()
                            torch.accelerator.synchronize()
                            graph_quant, graph_residual, graph_scale = graph_result
                            graph_dequant = _dequantize(graph_quant, graph_scale)

                            graph_ref_dequant = ref_dequant
                            graph_ref_residual = ref_residual
                            graph_ar_correct = True
                            if args.allreduce_output:
                                assert allreduce_output is not None
                                graph_ar_correct = (
                                    _cross_rank_max(
                                        _relative_l2(
                                            allreduce_output, ref_allreduce
                                        )
                                    )
                                    <= 2e-2
                                )

                            replay_correct = bool(
                                torch.isfinite(graph_dequant).all()
                                and torch.isfinite(graph_residual).all()
                                and torch.isfinite(graph_scale).all()
                                and graph_ar_correct
                                and _cross_rank_max(
                                    _relative_l2(
                                        graph_dequant, graph_ref_dequant
                                    )
                                )
                                <= 3e-2
                                and _cross_rank_max(
                                    _relative_l2(
                                        graph_residual, graph_ref_residual
                                    )
                                )
                                <= 2e-2
                            )
                            graph_correct = graph_correct and replay_correct
                        if not graph_correct:
                            correct = False

                    if correct:
                        for repeat in range(args.repeats):
                            warmup = args.warmup if repeat == 0 else 0
                            aiter_raw.append(
                                _time_ms(aiter_fn, warmup, args.iterations)
                            )
                            reference_raw.append(
                                _time_ms(reference_fn, warmup, args.iterations)
                            )

                if aiter_raw:
                    aiter_med, aiter_p95 = _median_p95(aiter_raw)
                    ref_med, ref_p95 = _median_p95(reference_raw)
                    speedup = ref_med / aiter_med
                else:
                    aiter_med = aiter_p95 = ref_med = ref_p95 = speedup = float(
                        "nan"
                    )

                result = {
                    "case": case,
                    "tokens": tokens,
                    "use_1stage": use_1stage,
                    "correct": correct,
                    "graph_correct": graph_correct,
                    "graph_varying_input_correct": (
                        graph_varying_input_correct
                    ),
                    "dequant_rel_l2": dequant_rel_l2,
                    "residual_rel_l2": residual_rel_l2,
                    "allreduce_output_rel_l2": allreduce_output_rel_l2,
                    "scale_rel_l2": scale_rel_l2,
                    "quant_exact_fraction": quant_exact_fraction,
                    "aiter_ms_raw": aiter_raw,
                    "reference_ms_raw": reference_raw,
                    "aiter_ms_median": aiter_med,
                    "aiter_ms_p95": aiter_p95,
                    "reference_ms_median": ref_med,
                    "reference_ms_p95": ref_p95,
                    "speedup": speedup,
                }
                report["results"].append(result)
                if rank == 0:
                    print(
                        f"{case:>10} {tokens:>6} {str(correct):>7} "
                        f"{str(graph_correct):>5} {dequant_rel_l2:>14.3e} "
                        f"{residual_rel_l2:>15.3e} "
                        f"{allreduce_output_rel_l2:>16.3e} "
                        f"{scale_rel_l2:>12.3e} "
                        f"{aiter_med:>8.4f}/{aiter_p95:<8.4f} "
                        f"{ref_med:>8.4f}/{ref_p95:<8.4f} {speedup:>7.3f}x"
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
