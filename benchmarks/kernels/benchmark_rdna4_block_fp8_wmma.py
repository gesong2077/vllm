# SPDX-License-Identifier: Apache-2.0
"""Benchmark the standalone gfx1201 block-FP8 WMMA prototype.

The extension is JIT-built into PyTorch's cache and is not part of vLLM's
production extension or kernel selection. The default shape is Qwen3.6 TP2's
attention/GDN output projection (N=5120, K=3072).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    w8a8_triton_block_scaled_mm,
)


THIS_DIR = Path(__file__).resolve().parent
SOURCE = THIS_DIR / "rdna4_block_fp8_wmma_prototype.cu"


def build_extension(verbose: bool):
    return load(
        name="rdna4_block_fp8_wmma_prototype",
        sources=[str(SOURCE)],
        extra_cflags=["-O3", "-std=c++17"],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--offload-arch=gfx1201",
            # PyTorch's extension defaults disable half conversions, while
            # ROCm 7.2's rocWMMA vector declarations instantiate them even
            # when this kernel itself only uses FP8 and FP32 fragments.
            "-U__HIP_NO_HALF_OPERATORS__",
            "-U__HIP_NO_HALF_CONVERSIONS__",
        ],
        with_cuda=True,
        verbose=verbose,
    )


def make_inputs(m: int, n: int, k: int):
    # Values are deliberately modest so correctness tolerances measure the
    # accumulation/scaling implementation rather than FP8 saturation.
    a = (torch.randn((m, k), device="cuda", dtype=torch.float32) * 0.5).to(
        torch.float8_e4m3fn
    )
    b = (torch.randn((n, k), device="cuda", dtype=torch.float32) * 0.5).to(
        torch.float8_e4m3fn
    )
    a_scale = (
        torch.rand((m, k // 128), device="cuda", dtype=torch.float32) * 0.015
        + 0.005
    )
    b_scale = (
        torch.rand((n // 128, k // 128), device="cuda", dtype=torch.float32)
        * 0.015
        + 0.005
    ).to(torch.bfloat16)
    return a, b, a_scale, b_scale


def bench_ms(fn, warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(repeat):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return float(torch.tensor(samples).median())


def correctness_check(ext) -> None:
    # Small but multi-block shape exercises row-varying A scales, two N-scale
    # groups, and two K-scale blocks.
    a, b, a_scale, b_scale = make_inputs(64, 256, 256)
    actual = ext.block_fp8_wmma(a, b, a_scale, b_scale)
    expected = w8a8_triton_block_scaled_mm(
        a, b, a_scale, b_scale, [128, 128], torch.bfloat16
    )
    torch.cuda.synchronize()
    diff = (actual.float() - expected.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    ref_max = expected.float().abs().max().item()
    print(
        f"correctness: max_abs={max_abs:.6g}, mean_abs={mean_abs:.6g}, "
        f"ref_max={ref_max:.6g}"
    )
    if not torch.allclose(actual.float(), expected.float(), rtol=0.03, atol=2e-3):
        raise AssertionError("WMMA prototype does not match the Triton reference")


def diagnostic_check(ext) -> None:
    for value in (0.0, 1.0):
        a = torch.full(
            (32, 128), value, device="cuda", dtype=torch.float8_e4m3fn
        )
        b = torch.full(
            (128, 128), value, device="cuda", dtype=torch.float8_e4m3fn
        )
        a_scale = torch.ones((32, 1), device="cuda", dtype=torch.float32)
        b_scale = torch.ones((1, 1), device="cuda", dtype=torch.bfloat16)
        out = ext.block_fp8_wmma(a, b, a_scale, b_scale)
        torch.cuda.synchronize()
        print(
            f"diagnostic value={value}: nan={out.isnan().sum().item()}, "
            f"min={out.nan_to_num().min().item()}, "
            f"max={out.nan_to_num().max().item()}"
        )
        print(out[:4, :8])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=3072)
    parser.add_argument("--m", type=int, nargs="+", default=[512, 4096, 8192])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A visible ROCm GPU is required")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"prototype requires gfx1201, got {arch!r}")
    if args.n % 128 or args.k % 128 or any(m % 32 for m in args.m):
        raise ValueError("requires N%128==0, K%128==0, and every M%32==0")

    # Avoid inheriting architecture lists that make a one-file JIT build emit
    # unrelated code objects.
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx1201"
    # cpp_extension invokes ninja through PATH. The source venv ships ninja,
    # but callers often run its Python binary without activating the venv.
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    ext = build_extension(args.verbose_build)
    if args.diagnostic_only:
        diagnostic_check(ext)
        return
    correctness_check(ext)

    print(f"shape family: N={args.n}, K={args.k}")
    print("M\tHIP-WMMA ms\tTriton ms\tspeedup\tHIP-WMMA TFLOP/s")
    for m in args.m:
        a, b, a_scale, b_scale = make_inputs(m, args.n, args.k)
        hip_fn = lambda: ext.block_fp8_wmma(a, b, a_scale, b_scale)
        triton_fn = lambda: w8a8_triton_block_scaled_mm(
            a, b, a_scale, b_scale, [128, 128], torch.bfloat16
        )
        hip_ms = bench_ms(hip_fn, args.warmup, args.repeat)
        triton_ms = bench_ms(triton_fn, args.warmup, args.repeat)
        tflops = 2.0 * m * args.n * args.k / (hip_ms * 1e9)
        print(
            f"{m}\t{hip_ms:.4f}\t\t{triton_ms:.4f}\t\t"
            f"{triton_ms / hip_ms:.3f}x\t{tflops:.2f}"
        )


if __name__ == "__main__":
    main()
