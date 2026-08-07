#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark-only TP2 prefill QuickReduce/MLP overlap experiment.

This does not alter any production dispatcher.  It models the Qwen3.6 dense
MLP section after the attention/GDN output projection:

    all-reduce -> add-RMSNorm -> group-FP8 quant -> gate/up GEMM
               -> SiLU/group-FP8 quant -> down GEMM -> all-reduce

The baseline runs the full M dimension serially.  The candidate splits only
the token dimension, queues all first collectives on one stream, pipelines the
independent per-token MLP chunks on another stream, and then queues the second
collectives after their corresponding chunks.  Both collectives retain
QuickReduce's rank-ordered TP2 reduction, and both GEMMs deliberately use the
same Triton config as the full-M baseline so K-reduction order is unchanged.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

import vllm._custom_ops as ops
from vllm.benchmarks.kernels.benchmark_gfx1201_block_fp8_low_risk import (
    _launch,
    _production_config,
)
from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform


HIDDEN = 5120
INTERMEDIATE = 8704
GATE_UP = 2 * INTERMEDIATE
GROUP = 128
EPSILON = 1.0e-6


def _rank_max(value: float) -> float:
    values: list[float | None] = [None] * dist.get_world_size()
    dist.all_gather_object(values, value)
    return max(float(item) for item in values if item is not None)


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def _make_fp8(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device=device, dtype=torch.int8).to(
        current_platform.fp8_dtype()
    )


def _quant_into(
    source: torch.Tensor,
    output: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    fp8_min, fp8_max = -448.0, 448.0
    torch.ops._C.per_token_group_fp8_quant(
        source,
        output,
        scale,
        GROUP,
        1.0e-10,
        fp8_min,
        fp8_max,
        False,
        False,
        False,
    )


def _silu_quant_into(
    source: torch.Tensor,
    output: torch.Tensor,
    scale: torch.Tensor,
) -> None:
    torch.ops._C.silu_and_mul_per_block_quant(
        output,
        source,
        scale,
        GROUP,
        None,
        False,
    )


class LayerBuffers:
    def __init__(self, tokens: int, device: torch.device, seed: int) -> None:
        generator = torch.Generator(device=device).manual_seed(seed)
        self.partial1 = torch.randn(
            (tokens, HIDDEN),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        self.residual = torch.randn(
            (tokens, HIDDEN),
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        self.ar1 = torch.empty_like(self.partial1)
        self.norm_q = torch.empty_like(
            self.partial1, dtype=current_platform.fp8_dtype()
        )
        self.norm_scale = torch.empty(
            (tokens, HIDDEN // GROUP), dtype=torch.float32, device=device
        )
        self.gate_up = torch.empty(
            (tokens, GATE_UP), dtype=torch.bfloat16, device=device
        )
        self.act_q = torch.empty(
            (tokens, INTERMEDIATE),
            dtype=current_platform.fp8_dtype(),
            device=device,
        )
        self.act_scale = torch.empty(
            (tokens, INTERMEDIATE // GROUP), dtype=torch.float32, device=device
        )
        self.partial2 = torch.empty_like(self.partial1)
        self.ar2 = torch.empty_like(self.partial1)


class Workload:
    def __init__(
        self,
        quick: QuickAllReduce,
        tokens: int,
        chunk_tokens: int,
        device: torch.device,
        rank: int,
    ) -> None:
        if tokens % chunk_tokens:
            raise ValueError("tokens must be divisible by chunk_tokens")
        self.quick = quick
        self.tokens = tokens
        self.chunk_tokens = chunk_tokens
        self.num_chunks = tokens // chunk_tokens
        self.device = device

        self.full = LayerBuffers(tokens, device, 31001 + rank)
        self.chunked = LayerBuffers(tokens, device, 31001 + rank)
        self.chunked.partial1.copy_(self.full.partial1)
        self.chunked.residual.copy_(self.full.residual)

        self.norm_weight = torch.randn(
            (HIDDEN,),
            dtype=torch.bfloat16,
            device=device,
            generator=torch.Generator(device=device).manual_seed(41003),
        )
        self.gate_weight = _make_fp8((GATE_UP, HIDDEN), device)
        self.gate_weight_scale = torch.empty(
            (GATE_UP // GROUP, HIDDEN // GROUP),
            dtype=torch.float32,
            device=device,
        ).uniform_(0.005, 0.02)
        self.down_weight = _make_fp8((HIDDEN, INTERMEDIATE), device)
        self.down_weight_scale = torch.empty(
            (HIDDEN // GROUP, INTERMEDIATE // GROUP),
            dtype=torch.float32,
            device=device,
        ).uniform_(0.005, 0.02)

        # Force the full-M production geometry for the chunks too.  Token
        # splitting then changes scheduling only, not the per-output K loop.
        self.gate_config = _production_config(GATE_UP, HIDDEN, tokens)
        self.down_config = _production_config(HIDDEN, INTERMEDIATE, tokens)

        self.comm_stream = torch.cuda.Stream(device=device, priority=-1)
        self.compute_stream = torch.cuda.Stream(device=device)
        self.ready = torch.cuda.Event()
        self.ar1_done = [torch.cuda.Event() for _ in range(self.num_chunks)]
        self.compute_done = [torch.cuda.Event() for _ in range(self.num_chunks)]
        self.pipeline_done = torch.cuda.Event()

    def _mlp(
        self,
        buffers: LayerBuffers,
        row: slice,
        gate_config: dict[str, Any],
        down_config: dict[str, Any],
    ) -> None:
        ar1 = buffers.ar1[row]
        residual = buffers.residual[row]
        ops.fused_add_rms_norm(ar1, residual, self.norm_weight, EPSILON)
        _quant_into(ar1, buffers.norm_q[row], buffers.norm_scale[row])
        _launch(
            buffers.norm_q[row],
            self.gate_weight,
            buffers.norm_scale[row],
            self.gate_weight_scale,
            buffers.gate_up[row],
            gate_config,
            False,
        )
        _silu_quant_into(
            buffers.gate_up[row], buffers.act_q[row], buffers.act_scale[row]
        )
        _launch(
            buffers.act_q[row],
            self.down_weight,
            buffers.act_scale[row],
            self.down_weight_scale,
            buffers.partial2[row],
            down_config,
            False,
        )

    def full_serial(self) -> None:
        b = self.full
        self.quick.quick_all_reduce(b.partial1, out=b.ar1)
        self._mlp(b, slice(0, self.tokens), self.gate_config, self.down_config)
        self.quick.quick_all_reduce(b.partial2, out=b.ar2)

    def chunk_serial(self) -> None:
        b = self.chunked
        for begin in range(0, self.tokens, self.chunk_tokens):
            row = slice(begin, begin + self.chunk_tokens)
            self.quick.quick_all_reduce(b.partial1[row], out=b.ar1[row])
            self._mlp(b, row, self.gate_config, self.down_config)
            self.quick.quick_all_reduce(b.partial2[row], out=b.ar2[row])

    def chunk_pipeline(self) -> None:
        b = self.chunked
        current = torch.cuda.current_stream(self.device)
        self.ready.record(current)
        self.comm_stream.wait_event(self.ready)
        self.compute_stream.wait_event(self.ready)

        # First AR stream runs ahead; each completed chunk releases its MLP.
        for index, begin in enumerate(
            range(0, self.tokens, self.chunk_tokens)
        ):
            row = slice(begin, begin + self.chunk_tokens)
            with torch.cuda.stream(self.comm_stream):
                self.quick.quick_all_reduce(b.partial1[row], out=b.ar1[row])
                self.ar1_done[index].record(self.comm_stream)
            with torch.cuda.stream(self.compute_stream):
                self.compute_stream.wait_event(self.ar1_done[index])
                self._mlp(b, row, self.gate_config, self.down_config)
                self.compute_done[index].record(self.compute_stream)

        # The same communicator/IPC buffer is reused safely: all first ARs
        # precede the second phase on its stream, while per-chunk events allow
        # second ARs to overlap the tail of MLP compute.
        with torch.cuda.stream(self.comm_stream):
            for index, begin in enumerate(
                range(0, self.tokens, self.chunk_tokens)
            ):
                row = slice(begin, begin + self.chunk_tokens)
                self.comm_stream.wait_event(self.compute_done[index])
                self.quick.quick_all_reduce(b.partial2[row], out=b.ar2[row])
            self.pipeline_done.record(self.comm_stream)
        current.wait_event(self.pipeline_done)


def _sample_ms(fn: Callable[[], None], iterations: int) -> float:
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


def _paired(
    baseline: Callable[[], None],
    candidate: Callable[[], None],
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()
    dist.barrier()
    baseline_raw: list[float] = []
    candidate_raw: list[float] = []
    for repeat in range(repeats):
        order = (
            (("baseline", baseline), ("candidate", candidate))
            if repeat % 2 == 0
            else (("candidate", candidate), ("baseline", baseline))
        )
        for name, fn in (*order, *reversed(order)):
            value = _sample_ms(fn, iterations)
            (baseline_raw if name == "baseline" else candidate_raw).append(value)
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_median_ms": baseline_ms,
        "candidate_median_ms": candidate_ms,
        "baseline_p95_ms": _p95(baseline_raw),
        "candidate_p95_ms": _p95(candidate_raw),
        "speedup": baseline_ms / candidate_ms,
        "saving_ms": baseline_ms - candidate_ms,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=4160)
    parser.add_argument(
        "--chunk-tokens", type=int, nargs="+", default=[416, 520, 832]
    )
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    dist.init_process_group("gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise RuntimeError("benchmark requires TP2")
    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("benchmark is specialized for R9700/gfx1201")

    quick = QuickAllReduce(dist.group.WORLD, device)
    if quick.disabled or quick.qr_quant_level.name != "FP":
        raise RuntimeError("QuickReduce FP must be enabled")

    report: dict[str, Any] = {
        "metadata": {
            "tokens": args.tokens,
            "hidden": HIDDEN,
            "intermediate": INTERMEDIATE,
            "world_size": 2,
            "quick_cast_bf16_to_fp16": quick.use_fp16_kernels,
            "quick_grid_cap": getattr(quick, "_ptr", 0) != 0,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "production_dispatch": False,
        },
        "results": [],
    }

    try:
        for chunk_tokens in args.chunk_tokens:
            workload = Workload(
                quick, args.tokens, chunk_tokens, device, rank
            )

            # One ordinary execution is enough to validate that token
            # partitioning preserves the full-M result under the forced config.
            workload.full_serial()
            workload.chunk_serial()
            torch.accelerator.synchronize()
            finite = torch.isfinite(workload.full.ar2) & torch.isfinite(
                workload.chunked.ar2
            )
            if bool(finite.any()):
                diff = (
                    workload.full.ar2[finite].float()
                    - workload.chunked.ar2[finite].float()
                ).abs()
                max_abs = float(diff.max().item())
                mean_abs = float(diff.mean().item())
            else:
                max_abs = mean_abs = 0.0
            correctness = {
                "finite_mask_equal": bool(
                    torch.equal(
                        torch.isfinite(workload.full.ar2),
                        torch.isfinite(workload.chunked.ar2),
                    )
                ),
                "bitwise_equal": bool(
                    torch.equal(workload.full.ar2, workload.chunked.ar2)
                ),
                "allclose": bool(
                    torch.allclose(
                        workload.full.ar2,
                        workload.chunked.ar2,
                        rtol=0.0,
                        atol=0.0,
                        equal_nan=True,
                    )
                ),
                "max_abs": max_abs,
                "mean_abs": mean_abs,
            }

            serial = _paired(
                workload.full_serial,
                workload.chunk_serial,
                args.warmup,
                args.iterations,
                args.repeats,
            )
            pipeline = _paired(
                workload.full_serial,
                workload.chunk_pipeline,
                args.warmup,
                args.iterations,
                args.repeats,
            )
            result = {
                "chunk_tokens": chunk_tokens,
                "num_chunks": workload.num_chunks,
                "correctness": correctness,
                "chunk_serial_vs_full": serial,
                "chunk_pipeline_vs_full": pipeline,
            }
            report["results"].append(result)
            if rank == 0:
                print(json.dumps(result))
            del workload
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()

        if rank == 0 and args.json_output is not None:
            args.json_output.parent.mkdir(parents=True, exist_ok=True)
            args.json_output.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        quick.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
