#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare vLLM's GDN prefill, AITER VK, and AITER cold-state paths.

The benchmark uses the Qwen3.6-27B TP2 shapes and production dtypes.  It keeps
the model's preallocated output-buffer contract on both paths, sets
``use_exp2=False`` to preserve the vLLM/FLA gate semantics, and reports both
pipeline latency and full-output numerical error.  It does not change runtime
dispatch or tuning tables. The cold-state A/B includes the production
gather-and-zero materialization in its baseline and alternates timing order.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from aiter.ops.triton.gated_delta_net.gated_delta_rule import (
    chunk_gated_delta_rule_opt_vk as aiter_chunk_gated_delta_rule_opt_vk,
)
from vllm.model_executor.layers.fla.ops.chunk import (
    chunk_gated_delta_rule as vllm_chunk_gated_delta_rule,
)
from vllm.model_executor.layers.fla.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
)
from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE
from vllm.platforms import current_platform


def _time_ms(
    fn: Callable[[], Any], *, warmup: int, iterations: int, repeats: int
) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return samples


def _timed_loop_ms(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _paired_time_ms(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    *,
    warmup: int,
    iterations: int,
    repeats: int,
) -> tuple[list[float], list[float]]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()

    baseline_samples: list[float] = []
    candidate_samples: list[float] = []
    for repeat in range(repeats):
        if repeat % 2 == 0:
            baseline_samples.append(_timed_loop_ms(baseline, iterations))
            candidate_samples.append(_timed_loop_ms(candidate, iterations))
        else:
            candidate_samples.append(_timed_loop_ms(candidate, iterations))
            baseline_samples.append(_timed_loop_ms(baseline, iterations))
    return baseline_samples, candidate_samples


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    p95_index = max(0, (95 * len(ordered) + 99) // 100 - 1)
    return {
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[p95_index],
        "raw_ms": samples,
    }


def _error(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | int]:
    actual_f = actual.float()
    reference_f = reference.float()
    delta = actual_f - reference_f
    reference_norm = torch.linalg.vector_norm(reference_f).clamp_min(1e-20)
    return {
        "max_abs": float(delta.abs().max().item()),
        "mean_abs": float(delta.abs().mean().item()),
        "relative_l2": float(
            (torch.linalg.vector_norm(delta) / reference_norm).item()
        ),
        "nan_count": int(actual.isnan().sum().item()),
        "inf_count": int(actual.isinf().sum().item()),
    }


def _inputs(tokens: int) -> dict[str, torch.Tensor]:
    batch, key_heads, value_heads, dim = 1, 8, 24, 128
    device = "cuda"
    q = F.normalize(
        torch.randn(
            (batch, tokens, key_heads, dim),
            device=device,
            dtype=torch.float32,
        ),
        dim=-1,
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(
            (batch, tokens, key_heads, dim),
            device=device,
            dtype=torch.float32,
        ),
        dim=-1,
    ).to(torch.bfloat16)
    v = torch.randn(
        (batch, tokens, value_heads, dim), device=device, dtype=torch.bfloat16
    )
    # fused_post_conv_prep supplies float32 log gates and betas in production.
    g = -torch.rand(
        (batch, tokens, value_heads), device=device, dtype=torch.float32
    )
    beta = torch.rand_like(g)
    initial_state = torch.randn(
        (batch, value_heads, dim, dim), device=device, dtype=torch.float32
    ) * 0.01
    cu_seqlens = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    return {
        "q": q,
        "k": k,
        "v": v,
        "g": g,
        "beta": beta,
        "initial_state": initial_state,
        "state_indices": torch.tensor([0], device=device, dtype=torch.int64),
        "has_initial_state": torch.tensor([False], device=device),
        "cu_seqlens": cu_seqlens,
        "chunk_indices": prepare_chunk_indices(cu_seqlens, FLA_CHUNK_SIZE),
        "chunk_offsets": prepare_chunk_offsets(cu_seqlens, FLA_CHUNK_SIZE),
        "native_output": torch.empty_like(v),
        "aiter_output": torch.empty_like(v),
        "cold_zero_output": torch.empty_like(v),
        "cold_null_output": torch.empty_like(v),
    }


@torch.inference_mode()
def _run_point(
    tokens: int,
    *,
    warmup: int,
    iterations: int,
    repeats: int,
    min_speedup: float,
) -> dict[str, Any]:
    tensors = _inputs(tokens)
    q = tensors["q"]
    k = tensors["k"]
    v = tensors["v"]
    g = tensors["g"]
    beta = tensors["beta"]
    initial_state = tensors["initial_state"]
    cu_seqlens = tensors["cu_seqlens"]

    def native() -> tuple[torch.Tensor, torch.Tensor | None]:
        return vllm_chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            scale=128**-0.5,
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=tensors["chunk_indices"],
            chunk_offsets=tensors["chunk_offsets"],
            use_qk_l2norm_in_kernel=False,
            core_attn_out=tensors["native_output"],
        )

    def aiter() -> tuple[torch.Tensor, torch.Tensor | None]:
        return aiter_chunk_gated_delta_rule_opt_vk(
            q=q,
            k=k,
            v=v,
            o=tensors["aiter_output"],
            g=g,
            beta=beta,
            scale=128**-0.5,
            initial_state=initial_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens,
            use_chunk_hip=False,
            use_chunk_flydsl=False,
            state_dtype=torch.float32,
            use_exp2=False,
            num_decodes=0,
            num_decode_tokens=0,
        )

    def aiter_cold_zero() -> tuple[torch.Tensor, torch.Tensor | None]:
        materialized_state = initial_state[tensors["state_indices"]]
        materialized_state[~tensors["has_initial_state"], ...] = 0
        return aiter_chunk_gated_delta_rule_opt_vk(
            q=q,
            k=k,
            v=v,
            o=tensors["cold_zero_output"],
            g=g,
            beta=beta,
            scale=128**-0.5,
            initial_state=materialized_state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens,
            use_chunk_hip=False,
            use_chunk_flydsl=False,
            state_dtype=torch.float32,
            use_exp2=False,
            num_decodes=0,
            num_decode_tokens=0,
        )

    def aiter_cold_null() -> tuple[torch.Tensor, torch.Tensor | None]:
        return aiter_chunk_gated_delta_rule_opt_vk(
            q=q,
            k=k,
            v=v,
            o=tensors["cold_null_output"],
            g=g,
            beta=beta,
            scale=128**-0.5,
            initial_state=None,
            output_final_state=True,
            use_qk_l2norm_in_kernel=False,
            cu_seqlens=cu_seqlens,
            use_chunk_hip=False,
            use_chunk_flydsl=False,
            state_dtype=torch.float32,
            use_exp2=False,
            num_decodes=0,
            num_decode_tokens=0,
        )

    native_out, native_state = native()
    aiter_out, aiter_state = aiter()
    cold_zero_out, cold_zero_state = aiter_cold_zero()
    cold_null_out, cold_null_state = aiter_cold_null()
    torch.accelerator.synchronize()
    assert native_state is not None and aiter_state is not None
    assert cold_zero_state is not None and cold_null_state is not None

    native_samples = _time_ms(
        native, warmup=warmup, iterations=iterations, repeats=repeats
    )
    aiter_samples = _time_ms(
        aiter, warmup=warmup, iterations=iterations, repeats=repeats
    )
    native_summary = _summary(native_samples)
    aiter_summary = _summary(aiter_samples)
    cold_zero_samples, cold_null_samples = _paired_time_ms(
        aiter_cold_zero,
        aiter_cold_null,
        warmup=warmup,
        iterations=iterations,
        repeats=repeats,
    )
    cold_zero_summary = _summary(cold_zero_samples)
    cold_null_summary = _summary(cold_null_samples)
    cold_speedup = (
        cold_zero_summary["median_ms"] / cold_null_summary["median_ms"]
    )
    result = {
        "tokens": tokens,
        "correctness": {
            "output": _error(aiter_out, native_out),
            "final_state": _error(aiter_state, native_state),
        },
        "native": native_summary,
        "aiter_fused_vk": aiter_summary,
        "speedup": native_summary["median_ms"] / aiter_summary["median_ms"],
        "cold_initial_state_ab": {
            "correctness": {
                "output": _error(cold_null_out, cold_zero_out),
                "final_state": _error(cold_null_state, cold_zero_state),
            },
            "materialized_zero": cold_zero_summary,
            "null": cold_null_summary,
            "speedup": cold_speedup,
            "accepted": cold_speedup >= min_speedup,
        },
    }
    print(
        f"tokens={tokens:5d} native={native_summary['median_ms']:.4f} ms "
        f"aiter={aiter_summary['median_ms']:.4f} ms "
        f"speedup={result['speedup']:.3f}x "
        f"out_rel_l2={result['correctness']['output']['relative_l2']:.3e} "
        f"state_rel_l2={result['correctness']['final_state']['relative_l2']:.3e}"
    )
    print(
        "  cold-state A/B: "
        f"materialized-zero={cold_zero_summary['median_ms']:.4f} ms "
        f"null={cold_null_summary['median_ms']:.4f} ms "
        f"speedup={cold_speedup:.3f}x "
        f"accepted={cold_speedup >= min_speedup}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096]
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not current_platform.is_rocm():
        raise RuntimeError("requires ROCm")
    props = torch.cuda.get_device_properties(0)
    if "gfx1201" not in getattr(props, "gcnArchName", ""):
        raise RuntimeError(f"requires gfx1201, got {props.gcnArchName}")
    if any(tokens <= 0 for tokens in args.tokens):
        parser.error("tokens must be positive")

    torch.manual_seed(20260719)
    report = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "shape": "Qwen3.6-27B TP2",
            "dtype": "bfloat16",
            "state_dtype": "float32",
            "use_exp2": False,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "cold_state_min_speedup": args.min_speedup,
        },
        "results": [
            _run_point(
                tokens,
                warmup=args.warmup,
                iterations=args.iterations,
                repeats=args.repeats,
                min_speedup=args.min_speedup,
            )
            for tokens in args.tokens
        ],
    }
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
