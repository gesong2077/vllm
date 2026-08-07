# SPDX-License-Identifier: Apache-2.0
"""Benchmark strict TP greedy decode in eager mode and a HIP graph.

This is a benchmark-only companion to
``benchmark_rdna4_bf16_lm_head_argmax_tp.py``.  It preserves the strict
greedy path used as the reference there:

``BF16 LM head -> TP full-vocabulary all-gather -> FP32 -> argmax``.

In particular, this benchmark does not replace the full-vocabulary
collective with a rank-local maximum.  It captures both the complete path
and each stage independently, verifies exact token IDs (including changing
graph inputs), and uses alternating ABBA/BAAB measurement blocks to reduce
clock and temperature drift.

Run only after the serving process has stopped.  The default TP2 LM-head
weight occupies about 1.2 GiB on each GPU::

    torchrun --standalone --nproc-per-node=2 \
      benchmarks/kernels/benchmark_rdna4_bf16_lm_head_greedy_graph_tp.py \
      --output-json /tmp/rdna4-greedy-graph.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

import vllm._custom_ops as ops
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    graph_capture,
    init_distributed_environment,
    initialize_model_parallel,
    tensor_model_parallel_all_gather,
)
from vllm.utils.platform_utils import num_compute_units

TensorFn = Callable[[], torch.Tensor]


@dataclass
class CapturedStage:
    graph: torch.cuda.CUDAGraph
    output: torch.Tensor

    def replay(self) -> torch.Tensor:
        self.graph.replay()
        return self.output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare eager and HIP-graph strict TP greedy decode."
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument("--vocab-shard", type=int, default=124160)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Warmup calls for each stage and execution mode.",
    )
    parser.add_argument(
        "--iterations-per-block",
        type=int,
        default=100,
        help="Calls timed by each A or B block.",
    )
    parser.add_argument(
        "--abba-groups",
        type=int,
        default=15,
        help="ABBA/BAAB groups; each mode gets two samples per group.",
    )
    parser.add_argument(
        "--correctness-replays",
        type=int,
        default=64,
        help="Exact full-path token checks per original and zero input.",
    )
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    positive_args = {
        "batch": args.batch,
        "hidden_size": args.hidden_size,
        "vocab_shard": args.vocab_shard,
        "warmup": args.warmup,
        "iterations_per_block": args.iterations_per_block,
        "abba_groups": args.abba_groups,
        "correctness_replays": args.correctness_replays,
    }
    for name, value in positive_args.items():
        if value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.batch > 5:
        parser.error("wvSplitK supports decode batch sizes from 1 through 5")
    return args


def _cross_rank_max(value: float) -> float:
    values = [0.0 for _ in range(dist.get_world_size())]
    dist.all_gather_object(values, value)
    return max(values)


def _p95(values: list[float]) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))
    return ordered[index]


def _time_block_ms(fn: TensorFn, iterations: int) -> float:
    # Keep ranks on the same ABBA block so collective launch skew is included
    # but cannot make one rank start the next block early.
    dist.barrier()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return _cross_rank_max(start.elapsed_time(end) / iterations)


def _measure_abba(
    eager: TensorFn,
    graph: TensorFn,
    *,
    warmup: int,
    iterations_per_block: int,
    groups: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        eager()
    torch.cuda.synchronize()
    dist.barrier()
    for _ in range(warmup):
        graph()
    torch.cuda.synchronize()
    dist.barrier()

    samples: dict[str, list[float]] = {"eager": [], "graph": []}
    for group_index in range(groups):
        # Alternating ABBA and BAAB removes a persistent first/last-position
        # advantage while retaining two adjacent B/A observations per group.
        order = (
            ("eager", "graph", "graph", "eager")
            if group_index % 2 == 0
            else ("graph", "eager", "eager", "graph")
        )
        for mode in order:
            fn = eager if mode == "eager" else graph
            samples[mode].append(_time_block_ms(fn, iterations_per_block))

    eager_median = statistics.median(samples["eager"])
    graph_median = statistics.median(samples["graph"])
    return {
        "eager_median_ms": eager_median,
        "eager_p95_ms": _p95(samples["eager"]),
        "graph_median_ms": graph_median,
        "graph_p95_ms": _p95(samples["graph"]),
        "speedup": eager_median / graph_median,
        "raw_eager_ms": samples["eager"],
        "raw_graph_ms": samples["graph"],
    }


def _capture_stage(fn: TensorFn, device: torch.device) -> CapturedStage:
    # Initialize lazy kernels and the RCCL communicator outside capture.
    fn()
    torch.cuda.synchronize()
    dist.barrier()
    with graph_capture(device=device) as context:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=context.stream):
            output = fn()
    torch.cuda.synchronize()
    dist.barrier()
    return CapturedStage(graph=graph, output=output)


def _assert_token_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    if actual.dtype != torch.long:
        raise AssertionError(f"expected int64 token IDs, got {actual.dtype}")
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _assert_rank_consensus(tokens: torch.Tensor) -> None:
    local_tokens = tokens.cpu().tolist()
    rank_tokens: list[list[int] | None] = [None] * dist.get_world_size()
    dist.all_gather_object(rank_tokens, local_tokens)
    if any(candidate != local_tokens for candidate in rank_tokens):
        raise AssertionError(f"token IDs differ across TP ranks: {rank_tokens}")


def _validate_captures(
    *,
    args: argparse.Namespace,
    rank: int,
    hidden_states: torch.Tensor,
    stage_local_logits: torch.Tensor,
    stage_full_logits: torch.Tensor,
    lm_head: TensorFn,
    vocab_collective: TensorFn,
    fp32_argmax: TensorFn,
    full_path: TensorFn,
    captured: dict[str, CapturedStage],
) -> tuple[torch.Tensor, float]:
    original_hidden = hidden_states.clone()
    zero_hidden = torch.zeros_like(hidden_states)
    original_local_logits = stage_local_logits.clone()
    original_full_logits = stage_full_logits.clone()

    eager_token = full_path()
    eager_stage_token = fp32_argmax()
    _assert_token_exact(eager_stage_token, eager_token)
    _assert_rank_consensus(eager_token)

    # Check every independently captured boundary before changing its input.
    for stage in captured.values():
        stage.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured["collective"].output,
        tensor_model_parallel_all_gather(stage_local_logits, dim=-1),
        rtol=0,
        atol=0,
    )
    _assert_token_exact(captured["fp32_argmax"].output, eager_stage_token)
    _assert_token_exact(captured["full_path"].output, eager_token)

    # A zero hidden state has an unambiguous strict-greedy answer: every
    # bias-free logit is zero and torch.argmax selects global token zero.
    # Alternating it with the original input catches a graph that accidentally
    # reuses stale LM-head or collective data.
    hidden_states.zero_()
    zero_token = full_path()
    torch.testing.assert_close(zero_token, torch.zeros_like(zero_token), rtol=0, atol=0)
    for replay_index in range(args.correctness_replays * 2):
        expected = eager_token if replay_index % 2 == 0 else zero_token
        hidden_states.copy_(
            original_hidden if replay_index % 2 == 0 else zero_hidden
        )
        captured["full_path"].replay()
        torch.cuda.synchronize()
        _assert_token_exact(captured["full_path"].output, expected)

    hidden_states.zero_()
    captured["lm_head"].replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured["lm_head"].output,
        torch.zeros_like(captured["lm_head"].output),
        rtol=0,
        atol=0,
    )

    # Verify that the graph all-gather reads the registered input address on
    # every replay instead of returning capture-time contents.
    stage_local_logits.fill_(-3)
    local_peak = (17 + 97 * rank) % args.vocab_shard
    stage_local_logits[:, local_peak] = float(rank + 1)
    expected_gather = tensor_model_parallel_all_gather(stage_local_logits, dim=-1)
    captured["collective"].replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured["collective"].output, expected_gather, rtol=0, atol=0
    )

    # Verify strict first-maximum token IDs at the FP32/argmax boundary.
    stage_full_logits.fill_(-4)
    rows = torch.arange(args.batch, device=stage_full_logits.device)
    known_tokens = (17 + rows * 104729) % stage_full_logits.shape[-1]
    stage_full_logits[rows, known_tokens] = 9
    captured["fp32_argmax"].replay()
    torch.cuda.synchronize()
    _assert_token_exact(captured["fp32_argmax"].output, known_tokens.long())

    # Restore the timing inputs and verify the graph once more.
    hidden_states.copy_(original_hidden)
    stage_local_logits.copy_(original_local_logits)
    stage_full_logits.copy_(original_full_logits)
    for stage in captured.values():
        stage.replay()
    torch.cuda.synchronize()
    _assert_token_exact(captured["fp32_argmax"].output, eager_stage_token)
    _assert_token_exact(captured["full_path"].output, eager_token)

    # wvSplitK may use a reduction order that is not bitwise deterministic;
    # report its graph/eager delta while token IDs remain the strict gate.
    eager_local_logits = lm_head()
    torch.cuda.synchronize()
    max_lm_head_abs_diff = (
        (captured["lm_head"].output.float() - eager_local_logits.float())
        .abs()
        .max()
        .item()
    )
    return eager_token, max_lm_head_abs_diff


def _print_results(results: dict[str, dict[str, Any]], batch: int) -> None:
    print("stage                 eager med/p95       graph med/p95       speedup")
    for name, result in results.items():
        print(
            f"{name:20s} "
            f"{result['eager_median_ms']:8.4f}/{result['eager_p95_ms']:8.4f} ms "
            f"{result['graph_median_ms']:8.4f}/{result['graph_p95_ms']:8.4f} ms "
            f"{result['speedup']:7.3f}x"
        )

    eager_stage_sum = sum(
        results[name]["eager_median_ms"]
        for name in ("lm_head", "collective", "fp32_argmax")
    )
    graph_stage_sum = sum(
        results[name]["graph_median_ms"]
        for name in ("lm_head", "collective", "fp32_argmax")
    )
    full = results["full_path"]
    print(
        f"stage_sum            {eager_stage_sum:8.4f} ms        "
        f"{graph_stage_sum:8.4f} ms"
    )
    print(
        "full_path per row   "
        f"{full['eager_median_ms'] * 1000 / batch:.2f} us eager, "
        f"{full['graph_median_ms'] * 1000 / batch:.2f} us graph"
    )


def main() -> None:
    args = parse_args()
    if "RANK" not in os.environ or "WORLD_SIZE" not in os.environ:
        raise RuntimeError("Run with torchrun --standalone --nproc-per-node=2")
    if torch.version.hip is None:
        raise RuntimeError("This benchmark requires a ROCm/HIP PyTorch build")

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 2:
        raise ValueError(f"This gfx1201 benchmark requires TP2, got TP{world_size}")

    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(device)
    torch.set_default_device(device)
    torch.set_grad_enabled(False)
    config = VllmConfig(
        parallel_config=ParallelConfig(tensor_parallel_size=world_size)
    )
    with set_current_vllm_config(config):
        init_distributed_environment()
        initialize_model_parallel(tensor_model_parallel_size=world_size)

    hidden_generator = torch.Generator(device=device).manual_seed(args.seed)
    hidden_states = torch.randn(
        args.batch,
        args.hidden_size,
        dtype=torch.bfloat16,
        device=device,
        generator=hidden_generator,
    )
    weight_generator = torch.Generator(device=device).manual_seed(
        args.seed + 1009 + rank
    )
    weight = torch.randn(
        args.vocab_shard,
        args.hidden_size,
        dtype=torch.bfloat16,
        device=device,
        generator=weight_generator,
    )
    cu_count = num_compute_units(local_rank)

    def lm_head() -> torch.Tensor:
        return ops.wvSplitK(weight, hidden_states, cu_count, None)

    stage_local_logits = lm_head().clone()

    def vocab_collective() -> torch.Tensor:
        return tensor_model_parallel_all_gather(stage_local_logits, dim=-1)

    stage_full_logits = vocab_collective().clone()

    def fp32_argmax() -> torch.Tensor:
        return stage_full_logits.float().argmax(dim=-1)

    def full_path() -> torch.Tensor:
        local_logits = lm_head()
        full_logits = tensor_model_parallel_all_gather(local_logits, dim=-1)
        return full_logits.float().argmax(dim=-1)

    captured = {
        "lm_head": _capture_stage(lm_head, device),
        "collective": _capture_stage(vocab_collective, device),
        "fp32_argmax": _capture_stage(fp32_argmax, device),
        "full_path": _capture_stage(full_path, device),
    }
    reference_token, max_lm_head_abs_diff = _validate_captures(
        args=args,
        rank=rank,
        hidden_states=hidden_states,
        stage_local_logits=stage_local_logits,
        stage_full_logits=stage_full_logits,
        lm_head=lm_head,
        vocab_collective=vocab_collective,
        fp32_argmax=fp32_argmax,
        full_path=full_path,
        captured=captured,
    )

    eager_stages = {
        "lm_head": lm_head,
        "collective": vocab_collective,
        "fp32_argmax": fp32_argmax,
        "full_path": full_path,
    }
    results = {
        name: _measure_abba(
            eager_stages[name],
            captured[name].replay,
            warmup=args.warmup,
            iterations_per_block=args.iterations_per_block,
            groups=args.abba_groups,
        )
        for name in eager_stages
    }

    measured_calls = 2 * args.abba_groups * args.iterations_per_block
    report: dict[str, Any] = {
        "metadata": {
            "batch": args.batch,
            "hidden_size": args.hidden_size,
            "vocab_shard": args.vocab_shard,
            "global_vocab_size": args.vocab_shard * world_size,
            "tp_size": world_size,
            "seed": args.seed,
            "warmup": args.warmup,
            "iterations_per_block": args.iterations_per_block,
            "abba_groups": args.abba_groups,
            "measured_calls_per_mode_per_stage": measured_calls,
            "correctness_replays_per_input": args.correctness_replays,
            "device": torch.cuda.get_device_name(device),
            "torch_version": torch.__version__,
            "hip_version": torch.version.hip,
            "path": "BF16 LM head -> TP all-gather -> FP32 -> argmax",
        },
        "correctness": {
            "token_ids_exact": True,
            "rank_consensus": True,
            "reference_token_ids": reference_token.cpu().tolist(),
            "lm_head_graph_eager_max_abs_diff": max_lm_head_abs_diff,
        },
        "results": results,
    }

    if rank == 0:
        metadata = report["metadata"]
        print(
            f"device={metadata['device']} batch={args.batch} tp={world_size} "
            f"local_weight=({args.vocab_shard},{args.hidden_size})"
        )
        print(
            f"ABBA groups={args.abba_groups}, iterations/block="
            f"{args.iterations_per_block}, measured calls/mode/stage={measured_calls}"
        )
        print(
            "correctness=exact token IDs across eager/graph/changing inputs; "
            f"tokens={report['correctness']['reference_token_ids']}"
        )
        _print_results(results, args.batch)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n"
            )
            print(f"wrote {args.output_json}")

    dist.barrier()


if __name__ == "__main__":
    main()
