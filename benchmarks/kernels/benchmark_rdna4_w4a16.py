#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Microbenchmark for RDNA4 native W4A16 Qwen TP2 GEMM shapes.

Example:
  python benchmarks/kernels/benchmark_rdna4_w4a16.py --m 512 1024 2048 4096
"""

import argparse
import os
import statistics
from collections.abc import Callable

import torch

from vllm import _custom_ops as ops

# (name, K, N, calls in the 64-layer TP2 model)
QWEN_TP2_SHAPES = (
    ("attn_qkv", 5120, 4096, 16),
    ("attn_o_gdn_o", 3072, 5120, 64),
    ("gdn_qkvz", 5120, 8192, 48),
    ("mlp_gate_up", 5120, 17408, 64),
    ("mlp_down", 8704, 5120, 64),
)


def _timed_ms(fn: Callable[[], torch.Tensor]) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def _median_ms(
    fn: Callable[[], torch.Tensor], warmup: int, repeats: int
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    return statistics.median(_timed_ms(fn) for _ in range(repeats))


def _make_quantized_inputs(
    m: int, k: int, n: int, group_size: int, dtype: torch.dtype
) -> tuple[torch.Tensor, ...]:
    a = torch.randn((m, k), dtype=dtype, device="cuda")
    qweight = torch.randint(
        -(2**31), 2**31 - 1, (k // 8, n), dtype=torch.int32, device="cuda"
    )
    qzeros = torch.full(
        (k // group_size, n // 8),
        0x77777777,
        dtype=torch.int32,
        device="cuda",
    )
    scales = (torch.rand((k // group_size, n), device="cuda") * 0.05).to(dtype)
    empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")
    return a, qweight, qzeros, scales, empty_idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--m", type=int, nargs="+", default=[128, 512, 1024, 2048, 4096, 8192]
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=41)
    parser.add_argument("--modes", nargs="+", default=["legacy", "auto"])
    parser.add_argument("--torch-mm", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A ROCm GPU is required")

    dtype = getattr(torch, args.dtype)
    totals: dict[tuple[str, int], list[float]] = {}
    torch.manual_seed(1)

    for name, k, n, calls in QWEN_TP2_SHAPES:
        for m in args.m:
            inputs = _make_quantized_inputs(m, k, n, args.group_size, dtype)
            a, qweight, qzeros, scales, empty_idx = inputs
            flops = 2 * m * k * n

            for mode in args.modes:
                os.environ["VLLM_ROCM_RDNA4_W4A16_KERNEL"] = mode
                fn = lambda: ops.gptq_gemm_rdna4_wmma(  # noqa: E731
                    a, qweight, qzeros, scales, empty_idx, False
                )
                elapsed_ms = _median_ms(fn, args.warmup, args.repeats)
                tflops = flops / (elapsed_ms / 1000) / 1e12
                total_flops, total_ms = totals.setdefault((mode, m), [0.0, 0.0])
                totals[(mode, m)] = [
                    total_flops + flops * calls,
                    total_ms + elapsed_ms * calls,
                ]
                print(
                    f"{mode:9s} {name:14s} M={m:5d} "
                    f"kernel={elapsed_ms:8.4f} ms TFLOPS={tflops:7.2f}"
                )

            empty_ms = _median_ms(
                lambda: torch.empty((m, n), dtype=dtype, device="cuda"),
                args.warmup,
                args.repeats,
            )
            print(f"output_init {name:14s} M={m:5d} time={empty_ms:8.4f} ms")

            if args.torch_mm:
                dense = torch.randn((k, n), dtype=dtype, device="cuda")
                mm_ms = _median_ms(
                    lambda: torch.mm(a, dense), args.warmup, args.repeats
                )
                print(
                    f"torch.mm  {name:14s} M={m:5d} kernel={mm_ms:8.4f} ms "
                    f"TFLOPS={flops / (mm_ms / 1000) / 1e12:7.2f}"
                )
                del dense
            del inputs, a, qweight, qzeros, scales, empty_idx

    print("\nQwen TP2 weighted totals (split-K=1):")
    total_calls = sum(shape[3] for shape in QWEN_TP2_SHAPES)
    for mode in args.modes:
        for m in args.m:
            total_flops, total_ms = totals[(mode, m)]
            weighted_tflops = total_flops / (total_ms / 1000) / 1e12
            layer_tokens_s = m / (total_ms / total_calls / 1000)
            print(
                f"{mode:9s} M={m:5d} weighted={weighted_tflops:7.2f} TFLOPS "
                f"layer_tokens/s={layer_tokens_s:10.0f}"
            )


if __name__ == "__main__":
    main()
