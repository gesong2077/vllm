# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark the gfx1201 TP-sharded Qwen BF16 LM head."""

from __future__ import annotations

import argparse
import os
import statistics

import torch

import vllm._custom_ops as ops
from vllm.utils.platform_utils import num_compute_units


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--vocab-shard", type=int, default=124160)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    return parser.parse_args()


def elapsed_ms(fn, repeats: int) -> list[float]:
    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def main() -> None:
    args = parse_args()
    torch.manual_seed(7)
    activation = torch.randn(
        args.batch, args.hidden_size, device="cuda", dtype=torch.bfloat16
    )
    weight = torch.randn(
        args.vocab_shard, args.hidden_size, device="cuda", dtype=torch.bfloat16
    )

    def kernel() -> torch.Tensor:
        return ops.wvSplitK(weight, activation, num_compute_units(), None)

    reference = torch.nn.functional.linear(activation, weight)
    candidate = kernel()
    torch.testing.assert_close(candidate, reference, atol=0.5, rtol=0.02)
    for _ in range(args.warmup):
        kernel()
    torch.cuda.synchronize()
    samples = elapsed_ms(kernel, args.repeats)
    median_ms = statistics.median(samples)
    p95_ms = sorted(samples)[int(0.95 * (len(samples) - 1))]
    weight_gib = weight.numel() * weight.element_size() / 2**30
    bandwidth_gbs = weight.numel() * weight.element_size() / median_ms / 1e6
    config = os.getenv("VLLM_ROCM_GFX1201_BF16_LM_HEAD_CONFIG", "p16_y2_u2")
    print(
        f"config={config} batch={args.batch} shape="
        f"({args.vocab_shard},{args.hidden_size}) weight={weight_gib:.3f} GiB "
        f"median={median_ms:.4f} ms p95={p95_ms:.4f} ms "
        f"weight_bandwidth={bandwidth_gbs:.1f} GB/s"
    )


if __name__ == "__main__":
    main()
