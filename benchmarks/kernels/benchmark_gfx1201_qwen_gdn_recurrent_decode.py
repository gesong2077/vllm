#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""A/B Qwen3.6 TP2 non-interleaved GDN recurrent decode kernels.

This intentionally remains a benchmark-only AITER adapter until gfx1201
correctness and latency are measured.  It compares identical packed QKV,
gate, state, and slot-index inputs across:

* vLLM's unpacked fused sigmoid-gating recurrent reference;
* vLLM's production packed token-1 recurrent kernel;
* AITER's packed-QKV fused rearrange/sigmoid/recurrent kernel.

Qwen3.6-27B TP2 uses 24 value heads, 8 key heads, and K=V=128 per rank.
Run with:

  python benchmarks/kernels/benchmark_gfx1201_qwen_gdn_recurrent_decode.py \
      --tokens 1 4 8 16 --cuda-graph
"""

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.fla.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from vllm.model_executor.layers.fla.ops.fused_sigmoid_gating import (
    fused_sigmoid_gating_delta_rule_update,
)


KEY_HEADS = 8
VALUE_HEADS = 24
KEY_DIM = 128
VALUE_DIM = 128


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(
        (actual.float() - expected.float()).norm()
        / expected.float().norm().clamp_min(1e-12)
    )


def _time_ms(
    fn: Callable[[], Any], warmup: int, iterations: int, repeats: int
) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return samples


def _capture(fn: Callable[[], Any]) -> tuple[Callable[[], None], object]:
    fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay, graph


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))
    return {
        "raw_ms": samples,
        "median_ms": statistics.median(samples),
        "p95_ms": ordered[p95_index],
    }


def _make_inputs(tokens: int) -> dict[str, torch.Tensor]:
    device = torch.device("cuda")
    dtype = torch.bfloat16
    qkv_dim = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM
    generator = torch.Generator(device=device).manual_seed(9100 + tokens)
    return {
        "mixed_qkv": torch.randn(
            (tokens, qkv_dim), device=device, dtype=dtype, generator=generator
        ),
        "a": torch.randn(
            (tokens, VALUE_HEADS), device=device, dtype=dtype, generator=generator
        ),
        "b": torch.randn(
            (tokens, VALUE_HEADS), device=device, dtype=dtype, generator=generator
        ),
        "A_log": torch.randn(
            (VALUE_HEADS,), device=device, dtype=torch.float32, generator=generator
        ),
        "dt_bias": torch.randn(
            (VALUE_HEADS,), device=device, dtype=torch.float32, generator=generator
        ),
        # Slot zero is vLLM's NULL_BLOCK_ID and must remain untouched.
        "state": torch.randn(
            (tokens + 1, VALUE_HEADS, VALUE_DIM, KEY_DIM),
            device=device,
            dtype=torch.float32,
            generator=generator,
        ),
        "indices": torch.arange(1, tokens + 1, device=device, dtype=torch.int32),
        "cu_seqlens": torch.arange(
            0, tokens + 1, device=device, dtype=torch.int32
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--allow-other-arch", action="store_true")
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch != "gfx1201" and not args.allow_other_arch:
        raise RuntimeError(f"expected gfx1201, found {arch or props.name}")

    from aiter.ops.triton.gated_delta_net.fused_rearrange_sigmoid_gdr import (
        fused_rearrange_sigmoid_gated_delta_rule,
    )

    report: dict[str, Any] = {
        "metadata": {
            "arch": arch,
            "key_heads": KEY_HEADS,
            "value_heads": VALUE_HEADS,
            "key_dim": KEY_DIM,
            "value_dim": VALUE_DIM,
            "dtype": "bfloat16",
            "state_dtype": "float32",
            "cuda_graph": args.cuda_graph,
        },
        "results": [],
    }

    for tokens in args.tokens:
        x = _make_inputs(tokens)
        mixed_qkv, a, b = x["mixed_qkv"], x["a"], x["b"]
        A_log, dt_bias = x["A_log"], x["dt_bias"]
        indices, cu_seqlens = x["indices"], x["cu_seqlens"]
        state_ref = x["state"].clone()
        state_packed = x["state"].clone()
        state_aiter = x["state"].clone()
        out_packed = mixed_qkv.new_zeros(tokens, 1, VALUE_HEADS, VALUE_DIM)
        out_aiter = torch.zeros_like(out_packed)

        q_dim = KEY_HEADS * KEY_DIM
        v_dim = VALUE_HEADS * VALUE_DIM
        q, k, v = torch.split(mixed_qkv, [q_dim, q_dim, v_dim], dim=-1)
        q = q.view(1, tokens, KEY_HEADS, KEY_DIM)
        k = k.view(1, tokens, KEY_HEADS, KEY_DIM)
        v = v.view(1, tokens, VALUE_HEADS, VALUE_DIM)

        def reference() -> Any:
            return fused_sigmoid_gating_delta_rule_update(
                A_log=A_log,
                a=a,
                b=b,
                dt_bias=dt_bias,
                q=q,
                k=k,
                v=v,
                scale=KEY_DIM**-0.5,
                initial_state=state_ref,
                inplace_final_state=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )

        def packed() -> Any:
            return fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=KEY_DIM**-0.5,
                initial_state=state_packed,
                out=out_packed,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )

        def packed_with_zero() -> Any:
            out_packed.zero_()
            return packed()

        def aiter() -> Any:
            return fused_rearrange_sigmoid_gated_delta_rule(
                A_log=A_log,
                a=a,
                b=b,
                dt_bias=dt_bias,
                qkv=mixed_qkv,
                key_dim=q_dim,
                value_dim=v_dim,
                head_k_dim=KEY_DIM,
                head_v_dim=VALUE_DIM,
                initial_state=state_aiter,
                inplace_final_state=True,
                cu_seqlens=cu_seqlens,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
                core_attn_out=out_aiter.reshape(-1),
                # vLLM reserves slot zero as NULL_BLOCK_ID. Stock AITER uses
                # negative indices as invalid, so this adapter is explicit.
                min_valid_state_index=1,
            )

        ref_out, _ = reference()
        packed()
        aiter()
        torch.accelerator.synchronize()
        ref_view = ref_out.reshape_as(out_packed)
        packed_out_rel_l2 = _relative_l2(out_packed, ref_view)
        aiter_out_rel_l2 = _relative_l2(out_aiter, ref_view)
        packed_state_rel_l2 = _relative_l2(state_packed[1:], state_ref[1:])
        aiter_state_rel_l2 = _relative_l2(state_aiter[1:], state_ref[1:])

        # Explicitly verify NULL_BLOCK_ID behavior before timing.
        invalid_indices = indices.clone()
        invalid_indices[-1] = 0
        invalid_state = x["state"].clone()
        invalid_slot_before = invalid_state[0].clone()
        invalid_out = torch.full_like(out_aiter, float("nan"))
        fused_rearrange_sigmoid_gated_delta_rule(
            A_log=A_log,
            a=a,
            b=b,
            dt_bias=dt_bias,
            qkv=mixed_qkv,
            key_dim=q_dim,
            value_dim=v_dim,
            head_k_dim=KEY_DIM,
            head_v_dim=VALUE_DIM,
            initial_state=invalid_state,
            inplace_final_state=True,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=invalid_indices,
            use_qk_l2norm_in_kernel=True,
            core_attn_out=invalid_out.reshape(-1),
            min_valid_state_index=1,
        )
        torch.accelerator.synchronize()
        invalid_ok = bool(
            torch.count_nonzero(invalid_out[-1]).item() == 0
            and torch.equal(invalid_state[0], invalid_slot_before)
        )

        calls: dict[str, Callable[[], Any]] = {
            "reference": reference,
            "vllm_packed_with_zero": packed_with_zero,
            "vllm_packed": packed,
            "aiter_packed": aiter,
        }
        graph_lifetimes = []
        if args.cuda_graph:
            for name, call in list(calls.items()):
                calls[name], graph = _capture(call)
                graph_lifetimes.append(graph)
        timings = {
            name: _summary(
                _time_ms(call, args.warmup, args.iterations, args.repeats)
            )
            for name, call in calls.items()
        }

        result = {
            "tokens": tokens,
            "correctness": {
                "vllm_packed_out_rel_l2": packed_out_rel_l2,
                "aiter_packed_out_rel_l2": aiter_out_rel_l2,
                "vllm_packed_state_rel_l2": packed_state_rel_l2,
                "aiter_packed_state_rel_l2": aiter_state_rel_l2,
                "null_block_id_zero_ok": invalid_ok,
            },
            "timings": timings,
        }
        result["zero_elision"] = {
            "saved_ms": (
                timings["vllm_packed_with_zero"]["median_ms"]
                - timings["vllm_packed"]["median_ms"]
            ),
            "projected_48_layer_ms": 48
            * (
                timings["vllm_packed_with_zero"]["median_ms"]
                - timings["vllm_packed"]["median_ms"]
            ),
        }
        report["results"].append(result)
        print(json.dumps(result, sort_keys=True))

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
