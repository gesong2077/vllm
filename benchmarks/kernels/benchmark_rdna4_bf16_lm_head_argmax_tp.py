# SPDX-License-Identifier: Apache-2.0
"""Benchmark exact TP-local argmax against full-vocabulary all-gather.

Run this benchmark only when the serving process is stopped because the
Qwen3.5-27B TP2 LM-head shard occupies about 1.2 GiB on each GPU::

    torchrun --standalone --nproc-per-node=2 \
      benchmarks/kernels/benchmark_rdna4_bf16_lm_head_argmax_tp.py

The benchmark reports both the complete BF16 LM-head path and postprocessing
alone.  The local path is exact for an unmodified, contiguous, rank-sharded
vocabulary: each rank finds its local maximum and all-gathers only one
``(value, global_token_id)`` pair per row.
"""

from __future__ import annotations

import argparse
import os
import statistics
from collections.abc import Callable

import torch
import torch.distributed as dist

import vllm._custom_ops as ops
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
    tensor_model_parallel_all_gather,
)
from vllm.utils.platform_utils import num_compute_units


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--vocab-shard", type=int, default=124160)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    return parser.parse_args()


def _time_ms(fn: Callable[[], torch.Tensor], repeats: int) -> list[float]:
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


def _summarize(samples: list[float]) -> tuple[float, float]:
    return (
        statistics.median(samples),
        sorted(samples)[int(0.95 * (len(samples) - 1))],
    )


def main() -> None:
    args = parse_args()
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("Run with torchrun --standalone --nproc-per-node=2")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size < 2:
        raise ValueError("This benchmark requires at least two TP ranks")

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    config = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=world_size)
    )
    with set_current_vllm_config(config):
        init_distributed_environment()
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    # Identical hidden state and deterministic rank-local weights make the
    # correctness comparison reproducible without materializing a reference
    # model checkpoint.
    torch.manual_seed(7)
    hidden_states = torch.randn(
        args.batch, args.hidden_size, dtype=torch.bfloat16, device=device
    )
    torch.manual_seed(1009 + rank)
    weight = torch.randn(
        args.vocab_shard,
        args.hidden_size,
        dtype=torch.bfloat16,
        device=device,
    )
    cu_count = num_compute_units(local_rank)

    def lm_head() -> torch.Tensor:
        return ops.wvSplitK(weight, hidden_states, cu_count, None)

    def full_argmax_from(local_logits: torch.Tensor) -> torch.Tensor:
        gathered = tensor_model_parallel_all_gather(local_logits, dim=-1)
        return gathered.float().argmax(dim=-1)

    def local_argmax_from(local_logits: torch.Tensor) -> torch.Tensor:
        local_values, local_indices = local_logits.max(dim=-1)
        global_indices = local_indices + rank * args.vocab_shard
        # Token IDs below 2**24 are represented exactly as float32. Qwen3.5's
        # approximately 248K-token vocabulary is comfortably inside the limit.
        if args.vocab_shard * world_size >= 2**24:
            raise ValueError("float32 pair packing requires vocab_size < 2**24")
        local_pair = torch.stack(
            (local_values.float(), global_indices.float()), dim=-1
        )
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1).view(
            args.batch, world_size, 2
        )
        best_rank = gathered[..., 0].argmax(dim=-1, keepdim=True)
        return gathered[..., 1].gather(-1, best_rank).squeeze(-1).long()

    def full_end_to_end() -> torch.Tensor:
        return full_argmax_from(lm_head())

    def local_end_to_end() -> torch.Tensor:
        return local_argmax_from(lm_head())

    local_logits = lm_head()
    expected = full_argmax_from(local_logits)
    actual = local_argmax_from(local_logits)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    for _ in range(args.warmup):
        full_end_to_end()
        local_end_to_end()
        full_argmax_from(local_logits)
        local_argmax_from(local_logits)
    torch.cuda.synchronize()
    dist.barrier()

    measurements = {
        "full_e2e": _summarize(_time_ms(full_end_to_end, args.repeats)),
        "local_e2e": _summarize(_time_ms(local_end_to_end, args.repeats)),
        "full_post": _summarize(
            _time_ms(lambda: full_argmax_from(local_logits), args.repeats)
        ),
        "local_post": _summarize(
            _time_ms(lambda: local_argmax_from(local_logits), args.repeats)
        ),
    }
    all_measurements: list[dict[str, tuple[float, float]] | None] = [
        None for _ in range(world_size)
    ]
    dist.all_gather_object(all_measurements, measurements)

    if rank == 0:
        print(
            f"batch={args.batch} tp={world_size} local_shape="
            f"({args.vocab_shard},{args.hidden_size})"
        )
        assert all(item is not None for item in all_measurements)
        for rank_idx, item in enumerate(all_measurements):
            assert item is not None
            full_e2e, local_e2e = item["full_e2e"], item["local_e2e"]
            full_post, local_post = item["full_post"], item["local_post"]
            print(
                f"rank={rank_idx} full_e2e={full_e2e[0]:.4f}/"
                f"{full_e2e[1]:.4f}ms local_e2e={local_e2e[0]:.4f}/"
                f"{local_e2e[1]:.4f}ms delta={full_e2e[0]-local_e2e[0]:.4f}ms "
                f"full_post={full_post[0]:.4f}/{full_post[1]:.4f}ms "
                f"local_post={local_post[0]:.4f}/{local_post[1]:.4f}ms"
            )


if __name__ == "__main__":
    main()
