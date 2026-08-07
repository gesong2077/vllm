#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Tune the GDN chunk-delta-h kernel for Qwen3.x TP2 on gfx1201."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from vllm.model_executor.layers.fla.ops.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_kernel_h_blockdim64,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5))
    return ordered[index]


def _time_ms(fn, warmup: int, iterations: int, repeats: int) -> list[float]:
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


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 4608, 8192])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("This benchmark is specialized for Radeon R9700")

    # Qwen3.6-27B: 48 GDN layers. TP2 shards the 48 value/query heads and 16
    # key heads evenly, while both head dimensions remain 128.
    batch, heads, key_heads, key_dim, value_dim, chunk = 1, 24, 8, 128, 128, 64
    configs = [
        (bv, warps, stages)
        for bv in (32, 64)
        for warps in (2, 4)
        for stages in (1, 2, 3)
    ]
    # Bypass the autotuner while retaining its outer heuristic wrapper. This
    # makes every candidate explicit and records raw timings for acceptance.
    kernel = chunk_gated_delta_rule_fwd_kernel_h_blockdim64.fn.fn
    report = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "batch": batch,
            "heads_tp2": heads,
            "key_heads_tp2": key_heads,
            "key_dim": key_dim,
            "value_dim": value_dim,
            "chunk_size": chunk,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
        },
        "results": [],
    }
    print("tokens  BV warps stages  median_ms   p95_ms")

    for tokens in args.tokens:
        num_chunks = triton.cdiv(tokens, chunk)
        k = torch.zeros(
            (batch, tokens, key_heads, key_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        u = torch.empty(
            (batch, tokens, heads, value_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        w = torch.zeros(
            (batch, tokens, heads, key_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        g = torch.zeros((batch, tokens, heads), dtype=torch.float32, device="cuda")
        h = torch.empty(
            (batch, num_chunks, heads, value_dim, key_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        h0 = torch.zeros(
            (batch, heads, value_dim, key_dim), dtype=torch.float32, device="cuda"
        )
        ht = torch.empty_like(h0)
        v_new = torch.empty_like(u)

        for bv, warps, stages in configs:
            grid = (triton.cdiv(value_dim, bv), batch * heads)

            def run() -> None:
                kernel[grid](
                    k=k,
                    v=u,
                    w=w,
                    v_new=v_new,
                    g=g,
                    gk=None,
                    h=h,
                    h0=h0,
                    ht=ht,
                    cu_seqlens=None,
                    chunk_offsets=None,
                    T=tokens,
                    H=heads,
                    Hg=key_heads,
                    K=key_dim,
                    V=value_dim,
                    BT=chunk,
                    T_BUCKET=0 if tokens <= chunk else 1,
                    BV=bv,
                    USE_G=True,
                    USE_GK=False,
                    USE_INITIAL_STATE=True,
                    STORE_FINAL_STATE=True,
                    SAVE_NEW_VALUE=True,
                    IS_VARLEN=False,
                    USE_EXP2=False,
                    num_warps=warps,
                    num_stages=stages,
                )

            try:
                raw_ms = _time_ms(run, args.warmup, args.iterations, args.repeats)
                median_ms = statistics.median(raw_ms)
                p95_ms = _percentile(raw_ms, 0.95)
                error = None
                print(
                    f"{tokens:6d} {bv:3d} {warps:5d} {stages:6d} "
                    f"{median_ms:10.3f} {p95_ms:9.3f}"
                )
            except Exception as exc:
                raw_ms = []
                median_ms = p95_ms = None
                error = f"{type(exc).__name__}: {exc}"
                print(f"{tokens:6d} {bv:3d} {warps:5d} {stages:6d} ERROR {error}")
            report["results"].append(
                {
                    "tokens": tokens,
                    "bv": bv,
                    "num_warps": warps,
                    "num_stages": stages,
                    "raw_ms": raw_ms,
                    "median_ms": median_ms,
                    "p95_ms": p95_ms,
                    "error": error,
                }
            )

        del k, u, w, g, h, h0, ht, v_new
        torch.cuda.empty_cache()

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
