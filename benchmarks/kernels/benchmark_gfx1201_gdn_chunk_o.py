#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Tune the GDN output kernel for Qwen3.x TP2 on gfx1201."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from vllm.model_executor.layers.fla.ops.chunk_o import chunk_fwd_kernel_o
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
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 512, 4608, 8192])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not current_platform.is_rocm():
        raise RuntimeError("This benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("This benchmark is specialized for Radeon R9700")

    batch, heads, key_heads, key_dim, value_dim, chunk = 1, 24, 8, 128, 128, 64
    configs = [
        (bk, bv, warps, stages)
        for bk in (32, 64)
        for bv in (32, 64)
        for warps in (2, 4, 8)
        for stages in (2, 3, 4)
    ]
    kernel = chunk_fwd_kernel_o.fn.fn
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
    print("tokens  BK  BV warps stages  median_ms   p95_ms")

    for tokens in args.tokens:
        num_chunks = triton.cdiv(tokens, chunk)
        q = torch.zeros(
            (batch, tokens, key_heads, key_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        k = torch.zeros_like(q)
        v = torch.zeros(
            (batch, tokens, heads, value_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        h = torch.zeros(
            (batch, num_chunks, heads, value_dim, key_dim),
            dtype=torch.bfloat16,
            device="cuda",
        )
        g = torch.zeros((batch, tokens, heads), dtype=torch.float32, device="cuda")
        output = torch.empty_like(v)

        for bk, bv, warps, stages in configs:
            grid = (triton.cdiv(value_dim, bv), num_chunks, batch * heads)

            def run() -> None:
                kernel[grid](
                    q=q,
                    k=k,
                    v=v,
                    h=h,
                    g=g,
                    o=output,
                    cu_seqlens=None,
                    chunk_indices=None,
                    scale=key_dim**-0.5,
                    T=tokens,
                    H=heads,
                    Hg=key_heads,
                    K=key_dim,
                    V=value_dim,
                    BT=chunk,
                    BK=bk,
                    BV=bv,
                    USE_G=True,
                    IS_VARLEN=False,
                    num_warps=warps,
                    num_stages=stages,
                )

            try:
                raw_ms = _time_ms(run, args.warmup, args.iterations, args.repeats)
                median_ms = statistics.median(raw_ms)
                p95_ms = _percentile(raw_ms, 0.95)
                error = None
                print(
                    f"{tokens:6d} {bk:3d} {bv:3d} {warps:5d} {stages:6d} "
                    f"{median_ms:10.3f} {p95_ms:9.3f}"
                )
            except Exception as exc:
                raw_ms = []
                median_ms = p95_ms = None
                error = f"{type(exc).__name__}: {exc}"
                print(
                    f"{tokens:6d} {bk:3d} {bv:3d} {warps:5d} {stages:6d} "
                    f"ERROR {error}"
                )
            report["results"].append(
                {
                    "tokens": tokens,
                    "bk": bk,
                    "bv": bv,
                    "num_warps": warps,
                    "num_stages": stages,
                    "raw_ms": raw_ms,
                    "median_ms": median_ms,
                    "p95_ms": p95_ms,
                    "error": error,
                }
            )

        del q, k, v, h, g, output
        torch.cuda.empty_cache()

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
