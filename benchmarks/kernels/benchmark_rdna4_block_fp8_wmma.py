# SPDX-License-Identifier: Apache-2.0
"""Benchmark the standalone gfx1201 block-FP8 rocWMMA prototypes.

The extension is JIT-built into PyTorch's cache and is not part of vLLM's
production extension or kernel selection. The default shape is Qwen3.6 TP2's
attention/GDN output projection (N=5120, K=3072).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    w8a8_triton_block_scaled_mm,
)


THIS_DIR = Path(__file__).resolve().parent
SOURCE_V1 = THIS_DIR / "rdna4_block_fp8_wmma_prototype.cu"
SOURCE_V2 = THIS_DIR / "rdna4_block_fp8_wmma_v2_prototype.cu"


def build_extension(source: Path, module_name: str, verbose: bool):
    return load(
        name=module_name,
        sources=[str(source)],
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


def bench_ms(fn, warmup: int, repeat: int) -> dict[str, float | list[float]]:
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
    return {
        "median_ms": float(torch.tensor(samples).median()),
        "samples_ms": samples,
    }


def correctness_check(name: str, fn) -> dict[str, float]:
    # Small but multi-block shape exercises row-varying A scales, two N-scale
    # groups, and two K-scale blocks.
    a, b, a_scale, b_scale = make_inputs(64, 256, 256)
    actual = fn(a, b, a_scale, b_scale)
    expected = w8a8_triton_block_scaled_mm(
        a, b, a_scale, b_scale, [128, 128], torch.bfloat16
    )
    torch.cuda.synchronize()
    diff = (actual.float() - expected.float()).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    ref_max = expected.float().abs().max().item()
    print(
        f"correctness {name}: max_abs={max_abs:.6g}, "
        f"mean_abs={mean_abs:.6g}, "
        f"ref_max={ref_max:.6g}"
    )
    if not torch.allclose(actual.float(), expected.float(), rtol=0.03, atol=2e-3):
        raise AssertionError(
            f"rocWMMA prototype {name} does not match the Triton reference"
        )
    return {"max_abs": max_abs, "mean_abs": mean_abs, "ref_max": ref_max}


def diagnostic_check(name: str, fn) -> None:
    for value in (0.0, 1.0):
        a = torch.full(
            (64, 128), value, device="cuda", dtype=torch.float8_e4m3fn
        )
        b = torch.full(
            (128, 128), value, device="cuda", dtype=torch.float8_e4m3fn
        )
        a_scale = torch.ones((64, 1), device="cuda", dtype=torch.float32)
        b_scale = torch.ones((1, 1), device="cuda", dtype=torch.bfloat16)
        out = fn(a, b, a_scale, b_scale)
        torch.cuda.synchronize()
        print(
            f"diagnostic {name} value={value}: "
            f"nan={out.isnan().sum().item()}, "
            f"min={out.nan_to_num().min().item()}, "
            f"max={out.nan_to_num().max().item()}"
        )
        print(out[:4, :8])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5120)
    parser.add_argument("--k", type=int, default=3072)
    parser.add_argument("--m", type=int, nargs="+", default=[512, 4608, 8192])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument(
        "--prototype",
        choices=("v1", "v2-4wave", "v2-8wave", "all"),
        default="all",
        help="select the standalone kernel implementation(s)",
    )
    parser.add_argument("--verbose-build", action="store_true")
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("A visible ROCm GPU is required")
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", "")
    if "gfx1201" not in arch:
        raise RuntimeError(f"prototype requires gfx1201, got {arch!r}")
    required_m = 32 if args.prototype == "v1" else 64
    if args.n % 128 or args.k % 128 or any(m % required_m for m in args.m):
        raise ValueError(
            f"requires N%128==0, K%128==0, and every M%{required_m}==0"
        )

    # Avoid inheriting architecture lists that make a one-file JIT build emit
    # unrelated code objects.
    os.environ["PYTORCH_ROCM_ARCH"] = "gfx1201"
    # cpp_extension invokes ninja through PATH. The source venv ships ninja,
    # but callers often run its Python binary without activating the venv.
    os.environ["PATH"] = (
        str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]
    )
    implementations = []
    if args.prototype in ("v1", "all"):
        ext_v1 = build_extension(
            SOURCE_V1,
            "rdna4_block_fp8_wmma_prototype",
            args.verbose_build,
        )
        implementations.append(("v1-32x64-8wave", ext_v1.block_fp8_wmma))
    if args.prototype in ("v2-4wave", "v2-8wave", "all"):
        ext_v2 = build_extension(
            SOURCE_V2,
            "rdna4_block_fp8_wmma_v2_prototype",
            args.verbose_build,
        )
        if args.prototype in ("v2-4wave", "all"):
            implementations.append(
                ("v2-64x128-4wave", ext_v2.block_fp8_wmma_v2_4wave)
            )
        if args.prototype in ("v2-8wave", "all"):
            implementations.append(
                ("v2-64x128-8wave", ext_v2.block_fp8_wmma_v2_8wave)
            )

    if args.diagnostic_only:
        for name, fn in implementations:
            diagnostic_check(name, fn)
        return
    report = {
        "shape": {"N": args.n, "K": args.k, "M": args.m},
        "warmup": args.warmup,
        "repeat": args.repeat,
        "correctness": {},
        "results": [],
    }
    for name, fn in implementations:
        report["correctness"][name] = correctness_check(name, fn)

    print(f"shape family: N={args.n}, K={args.k}")
    print("M\tprototype\t\trocWMMA ms\tTriton ms\tspeedup\trocWMMA TFLOP/s")
    for m in args.m:
        a, b, a_scale, b_scale = make_inputs(m, args.n, args.k)
        triton_fn = lambda: w8a8_triton_block_scaled_mm(
            a, b, a_scale, b_scale, [128, 128], torch.bfloat16
        )
        triton_stats = bench_ms(triton_fn, args.warmup, args.repeat)
        triton_ms = triton_stats["median_ms"]
        for name, fn in implementations:
            rocwmma_fn = lambda fn=fn: fn(a, b, a_scale, b_scale)
            rocwmma_stats = bench_ms(rocwmma_fn, args.warmup, args.repeat)
            rocwmma_ms = rocwmma_stats["median_ms"]
            tflops = 2.0 * m * args.n * args.k / (rocwmma_ms * 1e9)
            row = {
                "M": m,
                "prototype": name,
                "rocwmma": rocwmma_stats,
                "triton": triton_stats,
                "speedup_vs_triton": triton_ms / rocwmma_ms,
                "rocwmma_tflops": tflops,
            }
            report["results"].append(row)
            print(
                f"{m}\t{name:20s}\t{rocwmma_ms:.4f}\t\t{triton_ms:.4f}\t\t"
                f"{triton_ms / rocwmma_ms:.3f}x\t{tflops:.2f}"
            )

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
