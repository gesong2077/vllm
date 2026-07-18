#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Compare RDNA4 QuickReduce against PyNccl on Qwen TP2 shapes.

Run with:
  VLLM_ROCM_QUICK_REDUCE_QUANTIZATION=FP \
  VLLM_ROCM_QUICK_REDUCE_MAX_SIZE_BYTES_MB=64 \
  torchrun --standalone --nproc-per-node=2 \
    benchmarks/kernels/benchmark_rdna4_quick_reduce.py
"""

import argparse
import os

import torch
import torch.distributed as dist

from vllm.distributed.device_communicators.custom_all_reduce import CustomAllreduce
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.quick_all_reduce import QuickAllReduce


def _time_ms(fn, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    dist.barrier()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    local_ms = start.elapsed_time(end) / iterations

    timings = [None] * dist.get_world_size()
    dist.all_gather_object(timings, local_ms)
    return max(timings)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hidden-size", type=int, default=5120)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[512, 768, 1024, 2048, 3328, 4096],
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16"], default="bfloat16"
    )
    args = parser.parse_args()

    os.environ.setdefault("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "FP")
    dist.init_process_group(backend="gloo")
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError("This RDNA4 benchmark currently requires world size 2")

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device)
    group = dist.group.WORLD
    quick = QuickAllReduce(group=group, device=device)
    pynccl = PyNcclCommunicator(group=group, device=device)
    # Match CudaCommunicator's production Navi allocation.
    custom = CustomAllreduce(group=group, device=device, max_size=96 * 1024 * 1024)
    if quick.disabled or pynccl.disabled or custom.disabled:
        raise RuntimeError("QuickReduce, CustomAllreduce, and PyNccl are required")

    dtype = getattr(torch, args.dtype)
    if rank == 0:
        print(
            f"dtype={args.dtype} hidden={args.hidden_size} "
            f"cast_bf16={quick.use_fp16_kernels} "
            f"quick_regime={quick.qr_quant_level.name}"
        )
        print(
            "tokens  size_mib  eligible  qr_rel_l2  quick_ms  custom_ms  pynccl_ms  "
            "best_speedup"
        )

    try:
        for tokens in args.tokens:
            generator = torch.Generator(device=device).manual_seed(1000 + rank)
            inp = torch.randn(
                (tokens, args.hidden_size),
                dtype=dtype,
                device=device,
                generator=generator,
            )
            eligible = quick.should_quick_allreduce(inp)
            quick_out = torch.empty_like(inp)
            custom_out = torch.empty_like(inp)
            pynccl_out = torch.empty_like(inp)

            if eligible:
                quick.quick_all_reduce(inp, out=quick_out)
            custom.all_reduce(inp, out=custom_out)
            pynccl.all_reduce(inp, out_tensor=pynccl_out)
            torch.accelerator.synchronize()
            if not eligible:
                quick_rel_l2 = float("nan")
            elif quick.qr_quant_level.name != "FP":
                quick_rel_l2 = (
                    (quick_out.float() - pynccl_out.float()).norm()
                    / pynccl_out.float().norm().clamp_min(1e-12)
                ).item()
                if not torch.isfinite(quick_out).all() or quick_rel_l2 > 0.2:
                    raise AssertionError(
                        f"QuickReduce error too large: rel_l2={quick_rel_l2}"
                    )
            elif quick.use_fp16_kernels and dtype == torch.bfloat16:
                torch.testing.assert_close(
                    quick_out, pynccl_out, atol=2e-2, rtol=2e-2
                )
                quick_rel_l2 = (
                    (quick_out.float() - pynccl_out.float()).norm()
                    / pynccl_out.float().norm().clamp_min(1e-12)
                ).item()
            else:
                torch.testing.assert_close(quick_out, pynccl_out)
                quick_rel_l2 = 0.0
            torch.testing.assert_close(custom_out, pynccl_out)
            quick_ms = (
                _time_ms(
                    lambda: quick.quick_all_reduce(inp, out=quick_out),
                    args.warmup,
                    args.iterations,
                )
                if eligible
                else float("nan")
            )
            pynccl_ms = _time_ms(
                lambda: pynccl.all_reduce(inp, out_tensor=pynccl_out),
                args.warmup,
                args.iterations,
            )
            custom_ms = _time_ms(
                lambda: custom.all_reduce(inp, out=custom_out),
                args.warmup,
                args.iterations,
            )
            if rank == 0:
                size_mib = inp.numel() * inp.element_size() / (1024 * 1024)
                best_ms = min(quick_ms, custom_ms) if eligible else custom_ms
                print(
                    f"{tokens:6d}  {size_mib:8.2f}  {str(eligible):>8s}  "
                    f"{quick_rel_l2:9.3e}  "
                    f"{quick_ms:8.4f}  "
                    f"{custom_ms:9.4f}  {pynccl_ms:9.4f}  "
                    f"{pynccl_ms / best_ms:7.3f}x"
                )
    finally:
        quick.close()
        custom.close()
        pynccl.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
