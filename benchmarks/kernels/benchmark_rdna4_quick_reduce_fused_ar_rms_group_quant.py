#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-only gfx1201 QuickReduce fused-epilogue prototype.

The companion HIP source is built with ``torch.utils.cpp_extension`` and is
not linked into vLLM.  Merely invoking this script compiles the extension and
exits; GPU execution requires the explicit ``--run-gpu`` switch.

Compile without touching a GPU::

    HIP_VISIBLE_DEVICES= PYTORCH_ROCM_ARCH=gfx1201 \
      python benchmarks/kernels/benchmark_rdna4_quick_reduce_fused_ar_rms_group_quant.py

Run the TP2 correctness and graph benchmark after reserving both GPUs::

    VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP \
    PYTORCH_ROCM_ARCH=gfx1201 \
      torchrun --standalone --nproc-per-node=2 \
      benchmarks/kernels/benchmark_rdna4_quick_reduce_fused_ar_rms_group_quant.py \
      --run-gpu --cuda-graph --collectives-per-graph 64 \
      --tiles 32 16 --cast-modes exact fp16 \
      --mirror-modes allreduce bf16_norm

The strict native contract is gfx1201, TP2, BF16, M=1, H=5120,
group_size=128 and full-precision CodecFP.  There is deliberately no model or
production-dispatch integration in this file.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load


HIDDEN_SIZE = 5120
GROUP_SIZE = 128
NUM_GROUPS = HIDDEN_SIZE // GROUP_SIZE
FP8_MAX = 448.0
MIRROR_IDS = {"none": 0, "allreduce": 1, "bf16_norm": 2}


def _load_prototype(verbose: bool, build_directory: Path | None):
    source = Path(__file__).with_name(
        "quick_reduce_fused_epilogue_prototype.cu"
    )
    repo_root = Path(__file__).resolve().parents[2]
    csrc = repo_root / "csrc"
    if not source.is_file():
        raise FileNotFoundError(source)
    if not (csrc / "quickreduce" / "quick_reduce.h").is_file():
        raise FileNotFoundError(csrc / "quickreduce" / "quick_reduce.h")

    # Avoid cpp_extension probing a live device to infer the architecture.
    os.environ.setdefault("PYTORCH_ROCM_ARCH", "gfx1201")
    os.environ.setdefault("MAX_JOBS", "2")
    if build_directory is not None:
        build_directory.mkdir(parents=True, exist_ok=True)

    common_flags = [
        "-O3",
        "-std=c++17",
        "-DUSE_ROCM",
        "-DENABLE_FP8",
    ]
    return load(
        name="vllm_rdna4_qr_fused_epilogue_prototype",
        sources=[str(source)],
        extra_include_paths=[str(csrc)],
        extra_cflags=common_flags,
        extra_cuda_cflags=common_flags,
        build_directory=(
            str(build_directory) if build_directory is not None else None
        ),
        with_cuda=True,
        verbose=verbose,
    )


def _cross_rank_reduce(value: float, fn: Callable[[list[float]], float]) -> float:
    values: list[float | None] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return fn([float(item) for item in values if item is not None])


def _rank_max(value: float) -> float:
    return _cross_rank_reduce(value, max)


def _rank_min(value: float) -> float:
    return _cross_rank_reduce(value, min)


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    numerator = (actual.float() - expected.float()).norm()
    denominator = expected.float().norm().clamp_min(1e-12)
    return float((numerator / denominator).item())


def _dequantize(value: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return value.float() * scale.repeat_interleave(GROUP_SIZE, dim=-1)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return ordered[index]


def _make_input(
    case: str, device: torch.device, rank: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_generator = torch.Generator(device=device).manual_seed(7101 + rank)
    replicated_generator = torch.Generator(device=device).manual_seed(9917)
    input_ = torch.randn(
        (1, HIDDEN_SIZE),
        dtype=torch.bfloat16,
        device=device,
        generator=input_generator,
    )
    residual = torch.randn(
        input_.shape,
        dtype=torch.bfloat16,
        device=device,
        generator=replicated_generator,
    )
    weight = torch.randn(
        (HIDDEN_SIZE,),
        dtype=torch.bfloat16,
        device=device,
        generator=replicated_generator,
    )

    if case == "dynamic":
        input_[:, :128] *= 1e-3
        input_[:, 128:256] *= 128
        residual[:, 256:384] *= 64
        weight[384:512] *= 32
    elif case == "zero-group":
        input_[:, :128] = 0
        residual[:, :128] = 0
        weight[:128] = 0
    elif case == "extreme":
        input_[:, 0::2] *= 1024
        input_[:, 1::2] *= -1024
        residual[:, :256] *= 256
        weight[256:512] *= 128
    elif case == "nonfinite":
        input_[0, 0] = float("nan")
        input_[0, 128] = float("inf")
        residual[0, 256] = float("-inf")
    elif case != "random":
        raise ValueError(f"unsupported case: {case}")
    return input_, residual, weight


@dataclass
class PrototypeBuffers:
    residual: torch.Tensor
    quant: torch.Tensor
    residual_out: torch.Tensor
    scale: torch.Tensor
    mirror: torch.Tensor


def _allocate_prototype_buffers(
    input_: torch.Tensor,
    residual_seed: torch.Tensor,
    mirror_mode: str,
    *,
    alias_allreduce_mirror: bool = False,
) -> PrototypeBuffers:
    residual = residual_seed.clone()
    if mirror_mode == "none":
        mirror = torch.empty(
            (0,), dtype=torch.bfloat16, device=input_.device
        )
    elif alias_allreduce_mirror:
        if mirror_mode != "allreduce":
            raise ValueError("only the allreduce mirror may alias residual")
        mirror = residual
    else:
        mirror = torch.empty_like(input_)
    return PrototypeBuffers(
        residual=residual,
        quant=torch.empty_like(input_, dtype=torch.float8_e4m3fn),
        residual_out=torch.empty_like(input_),
        scale=torch.empty(
            (1, NUM_GROUPS), dtype=torch.float32, device=input_.device
        ),
        mirror=mirror,
    )


def _call_prototype(
    extension,
    quick,
    input_: torch.Tensor,
    weight: torch.Tensor,
    buffers: PrototypeBuffers,
    *,
    tile_kib: int,
    cast_mode: str,
    mirror_mode: str,
    epsilon: float,
) -> None:
    extension.fused(
        quick._ptr,
        input_,
        buffers.residual,
        weight,
        buffers.quant,
        buffers.residual_out,
        buffers.scale,
        buffers.mirror,
        MIRROR_IDS[mirror_mode],
        tile_kib,
        cast_mode == "fp16",
        epsilon,
    )


@dataclass
class Reference:
    allreduce: torch.Tensor
    norm_bf16: torch.Tensor
    quant: torch.Tensor
    residual_out: torch.Tensor
    scale: torch.Tensor
    dequant: torch.Tensor


def _make_reference(
    quick,
    ops,
    quantize: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    input_: torch.Tensor,
    residual_seed: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
) -> Reference:
    allreduce = torch.empty_like(input_)
    quick.quick_all_reduce(input_, out=allreduce)
    norm_bf16 = allreduce.clone()
    residual_out = residual_seed.clone()
    ops.fused_add_rms_norm(norm_bf16, residual_out, weight, epsilon)
    quant, scale = quantize(
        norm_bf16,
        GROUP_SIZE,
        eps=1e-10,
        dtype=torch.float8_e4m3fn,
        use_ue8m0=False,
    )
    return Reference(
        allreduce=allreduce,
        norm_bf16=norm_bf16,
        quant=quant,
        residual_out=residual_out,
        scale=scale,
        dequant=_dequantize(quant, scale),
    )


def _validate_outputs(
    buffers: PrototypeBuffers,
    reference: Reference,
    mirror_mode: str,
    case: str,
) -> dict[str, Any]:
    dequant = _dequantize(buffers.quant, buffers.scale)
    metrics: dict[str, Any] = {
        "dequant_rel_l2": _rank_max(_relative_l2(dequant, reference.dequant)),
        "residual_rel_l2": _rank_max(
            _relative_l2(buffers.residual_out, reference.residual_out)
        ),
        "scale_rel_l2": 0.0,
        "mirror_rel_l2": 0.0,
        "quant_exact_fraction": _rank_min(
            float((buffers.quant == reference.quant).float().mean().item())
        ),
    }

    nonzero = reference.scale > 1e-10
    if bool(nonzero.any()):
        metrics["scale_rel_l2"] = _rank_max(
            _relative_l2(
                buffers.scale[nonzero], reference.scale[nonzero]
            )
        )
    if mirror_mode == "allreduce":
        metrics["mirror_rel_l2"] = _rank_max(
            _relative_l2(buffers.mirror, reference.allreduce)
        )
    elif mirror_mode == "bf16_norm":
        metrics["mirror_rel_l2"] = _rank_max(
            _relative_l2(buffers.mirror, reference.norm_bf16)
        )

    if case == "nonfinite":
        # Non-finite reductions have order-dependent max/quant behavior.  This
        # case is a synchronization/OOB smoke test, not a finite-error gate.
        metrics["correct"] = True
        return metrics

    finite = bool(
        torch.isfinite(dequant).all()
        and torch.isfinite(buffers.residual_out).all()
        and torch.isfinite(buffers.scale).all()
        and (buffers.scale > 0).all()
    )
    metrics["correct"] = bool(
        finite
        and metrics["dequant_rel_l2"] <= 3e-2
        and metrics["residual_rel_l2"] <= 2e-2
        and metrics["scale_rel_l2"] <= 3e-2
        and metrics["mirror_rel_l2"] <= 2e-2
    )
    return metrics


def _time_ms(
    fn: Callable[[], Any], warmup: int, iterations: int
) -> float:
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
    return _rank_max(start.elapsed_time(end) / iterations)


def _measure(
    fn: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
    operations_per_call: int,
) -> list[float]:
    values = []
    for repeat in range(repeats):
        elapsed = _time_ms(fn, warmup if repeat == 0 else 0, iterations)
        values.append(elapsed / operations_per_call)
    return values


def _capture_prototype(
    calls: list[Callable[[], None]],
) -> tuple[Callable[[], None], torch.cuda.CUDAGraph]:
    calls[0]()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for call in calls:
            call()
    return graph.replay, graph


def _capture_aiter(
    aiter,
    calls: list[Callable[[], Any]],
) -> tuple[Callable[[], None], torch.cuda.CUDAGraph, list[Any]]:
    calls[0]()
    torch.accelerator.synchronize()
    dist.barrier()
    graph = torch.cuda.CUDAGraph()
    captured_results: list[Any] = []
    with aiter.capture():
        with torch.cuda.graph(graph):
            for call in calls:
                captured_results.append(call())
    return graph.replay, graph, captured_results


def _benchmark_prototype_variant(
    extension,
    quick,
    input_: torch.Tensor,
    residual_seed: torch.Tensor,
    weight: torch.Tensor,
    *,
    tile_kib: int,
    cast_mode: str,
    mirror_mode: str,
    epsilon: float,
    cuda_graph: bool,
    operations_per_call: int,
    warmup: int,
    iterations: int,
    repeats: int,
) -> tuple[list[float], list[PrototypeBuffers], list[object]]:
    slots = [
        _allocate_prototype_buffers(input_, residual_seed, mirror_mode)
        for _ in range(operations_per_call)
    ]
    calls: list[Callable[[], None]] = []
    for slot in slots:
        calls.append(
            lambda slot=slot: _call_prototype(
                extension,
                quick,
                input_,
                weight,
                slot,
                tile_kib=tile_kib,
                cast_mode=cast_mode,
                mirror_mode=mirror_mode,
                epsilon=epsilon,
            )
        )

    lifetimes: list[object] = []
    if cuda_graph:
        timed, graph = _capture_prototype(calls)
        lifetimes.append(graph)
    else:
        timed = lambda: [call() for call in calls]
    raw = _measure(
        timed,
        warmup=warmup,
        iterations=iterations,
        repeats=repeats,
        operations_per_call=operations_per_call,
    )
    return raw, slots, lifetimes


def _benchmark_aiter_variant(
    aiter,
    input_: torch.Tensor,
    residual_seed: torch.Tensor,
    weight: torch.Tensor,
    *,
    mirror_mode: str,
    epsilon: float,
    cuda_graph: bool,
    operations_per_call: int,
    warmup: int,
    iterations: int,
    repeats: int,
) -> tuple[list[float], list[object]]:
    residuals = [residual_seed.clone() for _ in range(operations_per_call)]
    allreduce_outputs = [
        torch.empty_like(input_) if mirror_mode == "allreduce" else None
        for _ in range(operations_per_call)
    ]
    calls: list[Callable[[], Any]] = []
    for residual, allreduce_output in zip(
        residuals, allreduce_outputs, strict=True
    ):
        calls.append(
            lambda residual=residual, allreduce_output=allreduce_output: (
                aiter.aiter_ca.custom_fused_ar_rms_per_group_quant(
                    input_,
                    residual,
                    weight,
                    epsilon,
                    group_size=GROUP_SIZE,
                    use_1stage=True,
                    emit_bf16=mirror_mode == "bf16_norm",
                    allreduce_output=allreduce_output,
                )
            )
        )

    lifetimes: list[object] = []
    if cuda_graph:
        timed, graph, results = _capture_aiter(aiter, calls)
        lifetimes.extend((graph, results))
    else:
        eager_results: list[Any] = []

        def timed():
            eager_results.clear()
            eager_results.extend(call() for call in calls)

        lifetimes.append(eager_results)
    raw = _measure(
        timed,
        warmup=warmup,
        iterations=iterations,
        repeats=repeats,
        operations_per_call=operations_per_call,
    )
    return raw, lifetimes


def _run_gpu(args: argparse.Namespace, extension) -> None:
    # Imports below this point may initialize vLLM's ROCm platform.  Keeping
    # them out of compile-only mode makes the default invocation GPU-free.
    import vllm._custom_ops as ops
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
        AiterCustomAllreduce,
    )
    from vllm.distributed.device_communicators.quick_all_reduce import (
        QuickAllReduce,
    )
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8,
    )

    os.environ.setdefault("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "FP")
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("prototype requires exactly two torchrun ranks")
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)

    quick = QuickAllReduce(group=dist.group.WORLD, device=device)
    aiter = AiterCustomAllreduce(
        group=dist.group.WORLD,
        device=device,
        max_size=96 * 1024 * 1024,
    )
    if quick.disabled or aiter.disabled:
        raise RuntimeError("QuickReduce and AITER CustomAllreduce are required")
    if quick.qr_quant_level.name != "FP":
        raise RuntimeError("prototype requires QuickReduce FP/CodecFP regime")

    report: dict[str, Any] = {
        "metadata": {
            "strict_contract": extension.build_info(),
            "cuda_graph": args.cuda_graph,
            "collectives_per_graph": args.collectives_per_graph,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "epsilon": args.epsilon,
            "tiles": args.tiles,
            "cast_modes": args.cast_modes,
            "mirror_modes": args.mirror_modes,
            "quick_cast_default": quick.use_fp16_kernels,
        },
        "correctness": [],
        "timings": [],
    }
    graph_lifetimes: list[object] = []

    try:
        for case in args.cases:
            input_, residual_seed, weight = _make_input(case, device, rank)
            for cast_mode in args.cast_modes:
                # The standalone reference follows the requested prototype
                # reduction mode, independently of QuickAllReduce's env default.
                original_cast = quick.use_fp16_kernels
                quick.use_fp16_kernels = cast_mode == "fp16"
                reference = _make_reference(
                    quick,
                    ops,
                    per_token_group_quant_fp8,
                    input_,
                    residual_seed,
                    weight,
                    args.epsilon,
                )
                quick.use_fp16_kernels = original_cast
                for mirror_mode in args.mirror_modes:
                    for tile_kib in args.tiles:
                        buffers = _allocate_prototype_buffers(
                            input_, residual_seed, mirror_mode
                        )
                        _call_prototype(
                            extension,
                            quick,
                            input_,
                            weight,
                            buffers,
                            tile_kib=tile_kib,
                            cast_mode=cast_mode,
                            mirror_mode=mirror_mode,
                            epsilon=args.epsilon,
                        )
                        torch.accelerator.synchronize()
                        metrics = _validate_outputs(
                            buffers, reference, mirror_mode, case
                        )
                        result = {
                            "case": case,
                            "tile_kib": tile_kib,
                            "cast_mode": cast_mode,
                            "mirror_mode": mirror_mode,
                            "alias_allreduce_mirror": False,
                            **metrics,
                        }
                        report["correctness"].append(result)
                        if rank == 0:
                            print("correctness", json.dumps(result))
                        if not metrics["correct"]:
                            raise AssertionError(
                                "prototype correctness gate failed: "
                                f"{json.dumps(result)}"
                            )

                        if mirror_mode == "allreduce":
                            alias_buffers = _allocate_prototype_buffers(
                                input_,
                                residual_seed,
                                mirror_mode,
                                alias_allreduce_mirror=True,
                            )
                            _call_prototype(
                                extension,
                                quick,
                                input_,
                                weight,
                                alias_buffers,
                                tile_kib=tile_kib,
                                cast_mode=cast_mode,
                                mirror_mode=mirror_mode,
                                epsilon=args.epsilon,
                            )
                            torch.accelerator.synchronize()
                            alias_metrics = _validate_outputs(
                                alias_buffers, reference, mirror_mode, case
                            )
                            alias_result = {
                                "case": case,
                                "tile_kib": tile_kib,
                                "cast_mode": cast_mode,
                                "mirror_mode": mirror_mode,
                                "alias_allreduce_mirror": True,
                                **alias_metrics,
                            }
                            report["correctness"].append(alias_result)
                            if rank == 0:
                                print("correctness", json.dumps(alias_result))
                            if not alias_metrics["correct"]:
                                raise AssertionError(
                                    "prototype alias correctness gate failed: "
                                    f"{json.dumps(alias_result)}"
                                )

        # Timing uses the stable random input.  All correctness cases complete
        # before any number is reported as a candidate performance result.
        input_, residual_seed, weight = _make_input("random", device, rank)
        for mirror_mode in args.mirror_modes:
            aiter_raw, lifetimes = _benchmark_aiter_variant(
                aiter,
                input_,
                residual_seed,
                weight,
                mirror_mode=mirror_mode,
                epsilon=args.epsilon,
                cuda_graph=args.cuda_graph,
                operations_per_call=args.collectives_per_graph,
                warmup=args.warmup,
                iterations=args.iterations,
                repeats=args.repeats,
            )
            graph_lifetimes.extend(lifetimes)
            aiter_median = statistics.median(aiter_raw)
            aiter_result = {
                "backend": "aiter_fused",
                "mirror_mode": mirror_mode,
                "raw_ms_per_op": aiter_raw,
                "median_ms_per_op": aiter_median,
                "p95_ms_per_op": _percentile(aiter_raw, 0.95),
            }
            report["timings"].append(aiter_result)
            if rank == 0:
                print("timing", json.dumps(aiter_result))

            for cast_mode in args.cast_modes:
                for tile_kib in args.tiles:
                    raw, _, lifetimes = _benchmark_prototype_variant(
                        extension,
                        quick,
                        input_,
                        residual_seed,
                        weight,
                        tile_kib=tile_kib,
                        cast_mode=cast_mode,
                        mirror_mode=mirror_mode,
                        epsilon=args.epsilon,
                        cuda_graph=args.cuda_graph,
                        operations_per_call=args.collectives_per_graph,
                        warmup=args.warmup,
                        iterations=args.iterations,
                        repeats=args.repeats,
                    )
                    graph_lifetimes.extend(lifetimes)
                    median = statistics.median(raw)
                    timing = {
                        "backend": f"quick_fused_{tile_kib}k",
                        "cast_mode": cast_mode,
                        "mirror_mode": mirror_mode,
                        "raw_ms_per_op": raw,
                        "median_ms_per_op": median,
                        "p95_ms_per_op": _percentile(raw, 0.95),
                        "speedup_vs_aiter": aiter_median / median,
                        "saving_us_per_op": (aiter_median - median) * 1000,
                        "projected_128_call_saving_ms": (
                            aiter_median - median
                        )
                        * 128,
                    }
                    report["timings"].append(timing)
                    if rank == 0:
                        print("timing", json.dumps(timing))

        if rank == 0 and args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(
                json.dumps(report, indent=2, allow_nan=True) + "\n",
                encoding="utf-8",
            )
    finally:
        # Keep graphs/results alive until every timing is complete.
        del graph_lifetimes
        aiter.close()
        quick.close()
        dist.destroy_process_group()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--run-gpu",
        action="store_true",
        help="Explicitly opt into TP2 GPU correctness and performance tests.",
    )
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--build-directory", type=Path)
    parser.add_argument(
        "--tiles", type=int, nargs="+", choices=[32, 16], default=[32, 16]
    )
    parser.add_argument(
        "--cast-modes",
        nargs="+",
        choices=["exact", "fp16"],
        default=["exact", "fp16"],
    )
    parser.add_argument(
        "--mirror-modes",
        nargs="+",
        choices=list(MIRROR_IDS),
        default=["allreduce", "bf16_norm"],
    )
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["random", "dynamic", "zero-group", "extreme", "nonfinite"],
        default=["random", "dynamic", "zero-group", "extreme"],
    )
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument(
        "--cuda-graph", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--collectives-per-graph", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.collectives_per_graph < 1:
        parser.error("--collectives-per-graph must be positive")
    if args.warmup < 0 or args.iterations < 1 or args.repeats < 1:
        parser.error("warmup must be non-negative; iterations/repeats positive")
    return args


def main() -> None:
    args = _parse_args()
    extension = _load_prototype(args.verbose_build, args.build_directory)
    print("compiled prototype:", dict(extension.build_info()))
    if not args.run_gpu:
        print("compile-only mode: no GPU operation was requested")
        return
    _run_gpu(args, extension)


if __name__ == "__main__":
    main()
