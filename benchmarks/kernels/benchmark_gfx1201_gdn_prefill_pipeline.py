#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Benchmark the six-stage Qwen3.x GDN prefill pipeline on gfx1201.

This benchmark intentionally uses the public FLA helper functions used by the
native Qwen GDN prefill path.  Consequently, a stage timing includes its output
allocation from PyTorch's caching allocator in addition to the Triton kernel.
The input tensors and precomputed variable-length metadata match a single
Qwen3.6-27B request with tensor parallel size two.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.fla.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h,
)
from vllm.model_executor.layers.fla.ops.chunk_o import chunk_fwd_o
from vllm.model_executor.layers.fla.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
)
from vllm.model_executor.layers.fla.ops.cumsum import chunk_local_cumsum
from vllm.model_executor.layers.fla.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.model_executor.layers.fla.ops.solve_tril import solve_tril
from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE
from vllm.model_executor.layers.fla.ops.wy_fast import recompute_w_u_fwd
from vllm.platforms import current_platform


STAGE_NAMES = (
    "chunk_local_cumsum",
    "scaled_dot_kkt",
    "solve_tril",
    "recompute_w_u",
    "chunk_delta_h",
    "chunk_o",
)


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5))
    return ordered[index]


def _time_ms(
    fn: Callable[[], Any], warmup: int, iterations: int, repeats: int
) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()

    timings = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end) / iterations)
    return timings


def _summary(raw_ms: list[float]) -> dict[str, Any]:
    return {
        "raw_ms": raw_ms,
        "median_ms": statistics.median(raw_ms),
        "p95_ms": _percentile(raw_ms, 0.95),
    }


def _make_inputs(tokens: int) -> dict[str, torch.Tensor]:
    # Qwen3.6-27B has 48 value/query heads and 16 key heads.  TP2 gives
    # H=24 and Hg=8 per rank; both key and value head dimensions are 128.
    batch, heads, key_heads, key_dim, value_dim = 1, 24, 8, 128, 128
    device = "cuda"

    q = torch.zeros(
        (batch, tokens, key_heads, key_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    k = torch.zeros_like(q)
    v = torch.zeros(
        (batch, tokens, heads, value_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    # fused_post_conv_prep produces both g and beta as float32.
    g = torch.zeros((batch, tokens, heads), dtype=torch.float32, device=device)
    beta = torch.full_like(g, 0.5)
    initial_state = torch.zeros(
        (batch, heads, value_dim, key_dim),
        dtype=torch.float32,
        device=device,
    )
    # Qwen allocates this buffer before entering the GDN custom op and passes
    # it through ``core_attn_out``.  Reusing it here keeps the chunk_o timing
    # faithful to production instead of charging a cached-allocator call.
    core_attn_out = torch.empty_like(v)

    # The vLLM prefill path supplies this metadata even for a single request.
    # Construct it outside the timed regions, as the model runner does.
    cu_seqlens = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    chunk_indices = prepare_chunk_indices(cu_seqlens, FLA_CHUNK_SIZE)
    chunk_offsets = prepare_chunk_offsets(cu_seqlens, FLA_CHUNK_SIZE)
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "initial_state": initial_state,
        "core_attn_out": core_attn_out,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
        "chunk_offsets": chunk_offsets,
    }


def _build_stage_calls(inputs: dict[str, torch.Tensor]) -> dict[str, Callable[[], Any]]:
    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    g = inputs["g"]
    beta = inputs["beta"]
    initial_state = inputs["initial_state"]
    core_attn_out = inputs["core_attn_out"]
    cu_seqlens = inputs["cu_seqlens"]
    chunk_indices = inputs["chunk_indices"]
    chunk_offsets = inputs["chunk_offsets"]

    # Materialize each dependency once.  Timed stages reuse these immutable
    # inputs so a stage does not accidentally include an upstream kernel.
    g_cumsum = chunk_local_cumsum(
        g,
        chunk_size=FLA_CHUNK_SIZE,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    a_dot = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=torch.float32,
    )
    a_solved = solve_tril(
        A=a_dot,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        output_dtype=k.dtype,
    )
    w, u = recompute_w_u_fwd(
        k=k,
        v=v,
        beta=beta,
        A=a_solved,
        g_cumsum=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
    )
    h, v_new, _ = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_cumsum,
        initial_state=initial_state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    torch.accelerator.synchronize()

    def run_cumsum() -> torch.Tensor:
        return chunk_local_cumsum(
            g,
            chunk_size=FLA_CHUNK_SIZE,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    def run_scaled_dot_kkt() -> torch.Tensor:
        return chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g=g_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )

    def run_solve_tril() -> torch.Tensor:
        return solve_tril(
            A=a_dot,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
        )

    def run_recompute_w_u() -> tuple[torch.Tensor, torch.Tensor]:
        return recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=a_solved,
            g_cumsum=g_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )

    def run_chunk_delta_h() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )

    def run_chunk_o() -> torch.Tensor:
        return chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_cumsum,
            scale=128**-0.5,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=FLA_CHUNK_SIZE,
            core_attn_out=core_attn_out,
        )

    return {
        "chunk_local_cumsum": run_cumsum,
        "scaled_dot_kkt": run_scaled_dot_kkt,
        "solve_tril": run_solve_tril,
        "recompute_w_u": run_recompute_w_u,
        "chunk_delta_h": run_chunk_delta_h,
        "chunk_o": run_chunk_o,
    }


def _build_pipeline_call(inputs: dict[str, torch.Tensor]) -> Callable[[], torch.Tensor]:
    q = inputs["q"]
    k = inputs["k"]
    v = inputs["v"]
    g = inputs["g"]
    beta = inputs["beta"]
    initial_state = inputs["initial_state"]
    core_attn_out = inputs["core_attn_out"]
    cu_seqlens = inputs["cu_seqlens"]
    chunk_indices = inputs["chunk_indices"]
    chunk_offsets = inputs["chunk_offsets"]

    def run_pipeline() -> torch.Tensor:
        g_cumsum = chunk_local_cumsum(
            g,
            chunk_size=FLA_CHUNK_SIZE,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        a_dot = chunk_scaled_dot_kkt_fwd(
            k=k,
            beta=beta,
            g=g_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=torch.float32,
        )
        a_solved = solve_tril(
            A=a_dot,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            output_dtype=k.dtype,
        )
        w, u = recompute_w_u_fwd(
            k=k,
            v=v,
            beta=beta,
            A=a_solved,
            g_cumsum=g_cumsum,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        h, v_new, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g_cumsum,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        return chunk_fwd_o(
            q=q,
            k=k,
            v=v_new,
            h=h,
            g=g_cumsum,
            scale=128**-0.5,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=FLA_CHUNK_SIZE,
            core_attn_out=core_attn_out,
        )

    return run_pipeline


def _intermediate_budget(inputs: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Describe materialized six-stage tensors and fusion boundaries."""
    q = inputs["q"]
    v = inputs["v"]
    g = inputs["g"]
    initial_state = inputs["initial_state"]
    batch, tokens, key_heads, key_dim = q.shape
    heads, value_dim = v.shape[-2:]
    chunks = (tokens + FLA_CHUNK_SIZE - 1) // FLA_CHUNK_SIZE

    tensor_bytes = {
        "g_cumsum": g.numel() * g.element_size(),
        "a_dot_fp32": batch * tokens * heads * FLA_CHUNK_SIZE * 4,
        "a_solved_bf16": batch * tokens * heads * FLA_CHUNK_SIZE * 2,
        "w_bf16": batch * tokens * heads * key_dim * 2,
        "u_bf16": v.numel() * v.element_size(),
        "h_bf16": batch * chunks * heads * value_dim * key_dim * 2,
        "v_new_bf16": v.numel() * v.element_size(),
        "final_state_fp32": initial_state.numel() * initial_state.element_size(),
    }
    round_trip_bytes = {
        "scaled_dot_to_solve": 2 * tensor_bytes["a_dot_fp32"],
        "solve_to_wu": 2 * tensor_bytes["a_solved_bf16"],
        "wu_to_delta_h": 2
        * (tensor_bytes["w_bf16"] + tensor_bytes["u_bf16"]),
        "delta_h_to_o": 2
        * (tensor_bytes["h_bf16"] + tensor_bytes["v_new_bf16"]),
    }
    return {
        "tensor_bytes": tensor_bytes,
        "cross_stage_tensor_bytes": sum(
            size
            for name, size in tensor_bytes.items()
            if name != "final_state_fp32"
        ),
        "pairwise_fusion_round_trip_upper_bound_bytes": round_trip_bytes,
        "largest_fusion_boundary": max(round_trip_bytes, key=round_trip_bytes.get),
        "key_heads_tp2": key_heads,
    }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark all six Qwen3.6 TP2 GDN prefill stages on gfx1201."
    )
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 4608, 8192])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if any(tokens <= 0 for tokens in args.tokens):
        parser.error("--tokens values must be positive")
    if args.warmup < 0 or args.iterations <= 0 or args.repeats <= 0:
        parser.error("warmup must be non-negative; iterations and repeats positive")
    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("This benchmark is specialized for Radeon R9700")

    report: dict[str, Any] = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "model_shape": "Qwen3.6-27B TP2",
            "batch": 1,
            "heads_tp2": 24,
            "key_heads_tp2": 8,
            "key_dim": 128,
            "value_dim": 128,
            "chunk_size": FLA_CHUNK_SIZE,
            "uses_single_sequence_cu_seqlens": True,
            "timing_scope": "public helper including cached output allocation",
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
        },
        "results": [],
    }

    print("tokens  stage                    median_ms     p95_ms")
    for tokens in args.tokens:
        inputs = _make_inputs(tokens)
        stage_calls = _build_stage_calls(inputs)
        token_result: dict[str, Any] = {"tokens": tokens, "stages": {}}
        token_result["intermediate_budget"] = _intermediate_budget(inputs)

        for stage_name in STAGE_NAMES:
            raw_ms = _time_ms(
                stage_calls[stage_name], args.warmup, args.iterations, args.repeats
            )
            stage_result = _summary(raw_ms)
            token_result["stages"][stage_name] = stage_result
            print(
                f"{tokens:6d}  {stage_name:24s} "
                f"{stage_result['median_ms']:10.4f} {stage_result['p95_ms']:10.4f}"
            )

        pipeline_raw_ms = _time_ms(
            _build_pipeline_call(inputs),
            args.warmup,
            args.iterations,
            args.repeats,
        )
        pipeline_result = _summary(pipeline_raw_ms)
        sum_median_ms = sum(
            token_result["stages"][name]["median_ms"] for name in STAGE_NAMES
        )
        sum_p95_ms = sum(
            token_result["stages"][name]["p95_ms"] for name in STAGE_NAMES
        )
        token_result["aggregate"] = {
            "sum_stage_median_ms": sum_median_ms,
            "sum_stage_p95_ms": sum_p95_ms,
            "measured_pipeline": pipeline_result,
            "pipeline_over_sum_median": (
                pipeline_result["median_ms"] / sum_median_ms
            ),
        }
        report["results"].append(token_result)
        print(
            f"{tokens:6d}  {'sum_of_stages':24s} "
            f"{sum_median_ms:10.4f} {sum_p95_ms:10.4f}"
        )
        print(
            f"{tokens:6d}  {'measured_pipeline':24s} "
            f"{pipeline_result['median_ms']:10.4f} "
            f"{pipeline_result['p95_ms']:10.4f}"
        )

        torch.accelerator.synchronize()
        del stage_calls, inputs
        torch.accelerator.empty_cache()

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
