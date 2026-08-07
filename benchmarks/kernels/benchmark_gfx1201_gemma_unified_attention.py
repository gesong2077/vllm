#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Microbenchmark Gemma-4 TP2 decode shapes on AITER Unified Attention."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections.abc import Callable
from pathlib import Path

import torch
import triton

from aiter.ops.triton.attention.unified_attention import unified_attention
from aiter.ops.triton.utils.types import e4m3_dtype


def _quantize(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    maximum = value.abs().amax().clamp_min(1e-9)
    scale = (maximum / torch.finfo(e4m3_dtype).max).float().reshape(1)
    return (value / scale).to(e4m3_dtype), scale


def _make_case(
    mode: str, seq_len: int
) -> tuple[Callable[[], torch.Tensor], list[torch.Tensor], dict[str, object]]:
    if mode == "sliding":
        query_heads, kv_heads, head_dim = 16, 8, 256
        window = (1023, 0)
    else:
        query_heads, kv_heads, head_dim = 16, 2, 512
        window = (-1, -1)

    block_size = 64
    block_count = max(64, (seq_len + block_size - 1) // block_size * 4)
    query = torch.randn(
        (1, query_heads, head_dim), dtype=torch.bfloat16, device="cuda"
    )
    key = torch.randn(
        (block_count, block_size, kv_heads, head_dim),
        dtype=torch.bfloat16,
        device="cuda",
    )
    value = torch.randn_like(key)
    key, key_scale = _quantize(key)
    value, value_scale = _quantize(value)
    output = torch.empty_like(query)
    cu_seqlens_q = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    seqused_k = torch.tensor([seq_len], dtype=torch.int32, device="cuda")
    block_table = torch.randperm(block_count, dtype=torch.int32, device="cuda")[
        : (seq_len + block_size - 1) // block_size
    ].reshape(1, -1)

    def run() -> torch.Tensor:
        return unified_attention(
            q=query,
            k=key,
            v=value,
            out=output,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            seqused_k=seqused_k,
            max_seqlen_k=seq_len,
            softmax_scale=head_dim**-0.5,
            causal=True,
            window_size=window,
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=key_scale,
            v_descale=value_scale,
        )

    keepalive = [
        query,
        key,
        value,
        output,
        cu_seqlens_q,
        seqused_k,
        block_table,
        key_scale,
        value_scale,
    ]
    reference_args = {
        "query": query,
        "key_cache": key,
        "value_cache": value,
        "query_lens": [1],
        "kv_lens": [seq_len],
        "block_tables": block_table,
        "scale": head_dim**-0.5,
        "out_dtype": output.dtype,
        "sliding_window": 1024 if mode == "sliding" else None,
        "k_descale": key_scale,
        "v_descale": value_scale,
    }
    return run, keepalive, reference_args


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sliding", "full", "both"), default="both")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 4096])
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--check-correctness", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    modes = ("sliding", "full") if args.mode == "both" else (args.mode,)
    report = {
        "environment": {
            name: os.getenv(name)
            for name in (
                "AITER_GFX1201_DECODE_SPLIT_CU_MULTIPLIER",
                "AITER_GFX1201_DECODE_2D_MAX_SEQLEN",
                "AITER_GFX1201_DECODE_2D_TILE_SIZE",
                "AITER_GFX1201_DECODE_2D_WARPS",
                "AITER_GFX1201_DECODE_2D_WAVES_PER_EU",
                "AITER_GFX1201_DECODE_HEAD512_ATTN_WARPS",
                "AITER_GFX1201_DECODE_HEAD512_WAVES_PER_EU",
            )
        },
        "results": [],
    }
    for mode in modes:
        for seq_len in args.seq_lens:
            run, keepalive, reference_args = _make_case(mode, seq_len)
            run()
            torch.cuda.synchronize()
            max_abs = None
            if args.check_correctness:
                from op_tests.triton_tests.attention.test_unified_attention import (
                    ref_paged_attn,
                )

                reference = ref_paged_attn(**reference_args)
                actual = keepalive[3]
                max_abs = float((actual.float() - reference.float()).abs().max())
                torch.testing.assert_close(
                    actual.float(), reference.float(), atol=0.15, rtol=0.15
                )
            samples = [float(triton.testing.do_bench_cudagraph(run)) for _ in range(args.repeats)]
            row = {
                "mode": mode,
                "seq_len": seq_len,
                "median_ms": statistics.median(samples),
                "p95_ms": max(samples),
                "samples_ms": samples,
                "max_abs": max_abs,
            }
            report["results"].append(row)
            print(
                f"{mode:7s} seq={seq_len:5d} "
                f"median={row['median_ms'] * 1000:.3f} us "
                f"p95={row['p95_ms'] * 1000:.3f} us max_abs={max_abs}"
            )
            del keepalive
            torch.cuda.empty_cache()

    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
