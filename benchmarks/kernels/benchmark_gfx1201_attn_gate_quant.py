# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark gfx1201 Qwen attention gate + FP8 group quant fusion."""

import argparse
import statistics

import torch
import triton
import triton.language as tl

import vllm._C  # noqa: F401
from aiter.ops.triton.quant import fused_sigmoid_mul_fp8_group_quant
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
)
from vllm.platforms import current_platform


@triton.jit
def _gate_reference_kernel(x, gate, out, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    xv = tl.load(x + offsets, mask=mask).to(tl.float32)
    gv = tl.load(gate + offsets, mask=mask).to(tl.float32)
    tl.store(out + offsets, xv * tl.sigmoid(gv), mask=mask)


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", nargs="+", type=int, default=[1, 2, 4, 8, 32, 512, 2048, 8192]
    )
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument(
        "--graph",
        action="store_true",
        help="Capture each candidate before timing (matches decode CUDA Graphs)",
    )
    args = parser.parse_args()

    props = torch.cuda.get_device_properties(0)
    if "gfx1201" not in getattr(props, "gcnArchName", ""):
        raise RuntimeError("This benchmark is intentionally restricted to gfx1201")

    dtype = current_platform.fp8_dtype()
    fp8_min, fp8_max = get_fp8_min_max()
    mode = "graph" if args.graph else "eager"
    print(f"device={props.name} arch={props.gcnArchName} fp8={dtype} mode={mode}")
    print("M     reference_us  fused_us  speedup  exact")

    for m in args.tokens:
        torch.manual_seed(20260719 + m)
        x = (2 * torch.randn(m, 3072, device="cuda")).to(torch.bfloat16)
        gate = (3 * torch.randn_like(x, dtype=torch.float32)).to(torch.bfloat16)
        gated = torch.empty_like(x)
        ref_q = torch.empty_like(x, dtype=dtype)
        ref_s = torch.empty((m, 24), device="cuda", dtype=torch.float32)
        fused_q = torch.empty_like(x, dtype=dtype)
        fused_s = torch.empty((m, 24), device="cuda", dtype=torch.float32)

        def reference() -> None:
            _gate_reference_kernel[(triton.cdiv(x.numel(), 256),)](
                x, gate, gated, x.numel(), BLOCK=256, num_warps=1
            )
            torch.ops._C.per_token_group_fp8_quant(
                gated,
                ref_q,
                ref_s,
                128,
                1e-10,
                fp8_min,
                fp8_max,
                False,
                False,
                False,
            )

        def fused() -> tuple[torch.Tensor, torch.Tensor]:
            return fused_sigmoid_mul_fp8_group_quant(
                x,
                gate,
                group_size=128,
                eps=1e-10,
                out_dtype=dtype,
                fp8_min=fp8_min,
                fp8_max=fp8_max,
                out_q=fused_q,
                out_s=fused_s,
            )

        for _ in range(args.warmup):
            reference()
            fused_q, fused_s = fused()
        torch.cuda.synchronize()
        exact = torch.equal(ref_q.float(), fused_q.float()) and torch.equal(
            ref_s, fused_s
        )

        reference_timed = reference
        fused_timed = fused
        if args.graph:
            reference_graph = torch.cuda.CUDAGraph()
            fused_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(reference_graph):
                reference()
            with torch.cuda.graph(fused_graph):
                fused()
            reference_timed = reference_graph.replay
            fused_timed = fused_graph.replay

        ref_samples: list[float] = []
        fused_samples: list[float] = []
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(args.repeats):
            start.record()
            reference_timed()
            end.record()
            end.synchronize()
            ref_samples.append(start.elapsed_time(end) * 1000)
            start.record()
            fused_timed()
            end.record()
            end.synchronize()
            fused_samples.append(start.elapsed_time(end) * 1000)

        ref_med = statistics.median(ref_samples)
        fused_med = statistics.median(fused_samples)
        print(
            f"{m:<5d} {ref_med:>12.3f} {fused_med:>9.3f} "
            f"{ref_med / fused_med:>7.3f}x  {exact} "
            f"(p95 { _percentile(fused_samples, 0.95):.3f} us)"
        )


if __name__ == "__main__":
    main()
