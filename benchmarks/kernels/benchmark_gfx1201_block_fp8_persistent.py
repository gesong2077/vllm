#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Benchmark-only persistent block-FP8 GEMM prototype for gfx1201.

The prototype copies the production Triton kernel's exact 128x128 block-scale
math and scalar weight-scale path.  Only tile scheduling changes: a fixed
number of persistent programs walk the output tiles with a configurable
M-grouping policy.  It never participates in runtime dispatch.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
    select_w8a8_block_fp8_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

M = 4608
GROUP_N = 128
GROUP_K = 128
SHAPES = {
    "gate": (17408, 5120),
    "down": (5120, 8704),
}


@triton.jit
def _persistent_block_fp8_kernel(
    A,
    B,
    C,
    As,
    Bs,
    runtime_m,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    stride_As_m: tl.constexpr,
    stride_As_k: tl.constexpr,
    stride_Bs_k: tl.constexpr,
    stride_Bs_n: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    NUM_PROGRAMS: tl.constexpr,
    EVEN_M: tl.constexpr,
):
    program_id = tl.program_id(0)
    num_pid_m = tl.cdiv(runtime_m, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_tiles = num_pid_m * num_pid_n
    tile_id = program_id

    while tile_id < num_tiles:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = tile_id // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + (tile_id % group_size_m)
        pid_n = (tile_id % num_pid_in_group) // group_size_m

        offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        offs_k = tl.arange(0, BLOCK_SIZE_K)
        a_ptrs = A + offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = B + offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
        as_ptrs = As + offs_am * stride_As_m

        # BLOCK_SIZE_N=GROUP_N=128, so one scalar weight scale covers every
        # accumulator column for the current K group.
        offs_bsn = (pid_n * BLOCK_SIZE_N) // 128
        bs_ptr = Bs + offs_bsn * stride_Bs_n
        accumulator = tl.zeros(
            (BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32
        )

        for k_tile in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
            if EVEN_M:
                a = tl.load(a_ptrs)
            else:
                a = tl.load(
                    a_ptrs,
                    mask=offs_am[:, None] < runtime_m,
                    other=0.0,
                )
            b = tl.load(b_ptrs)
            scale_k = (k_tile * BLOCK_SIZE_K) // 128
            a_scale = tl.load(
                as_ptrs + scale_k * stride_As_k,
                mask=offs_am < runtime_m,
                other=0.0,
            )
            b_scale = tl.load(bs_ptr + scale_k * stride_Bs_k)
            accumulator += tl.dot(a, b) * (a_scale * b_scale)[:, None]
            a_ptrs += BLOCK_SIZE_K * stride_ak
            b_ptrs += BLOCK_SIZE_K * stride_bk

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        c_ptrs = C + offs_cm[:, None] * stride_cm + offs_cn[None, :] * stride_cn
        tl.store(
            c_ptrs,
            accumulator.to(tl.bfloat16),
            mask=offs_cm[:, None] < runtime_m,
        )
        tile_id += NUM_PROGRAMS


def _resources(compiled: Any) -> dict[str, Any]:
    metadata = compiled.metadata
    asm = compiled.asm.get("amdgcn", "")

    def find_int(pattern: str) -> int | None:
        match = re.search(pattern, asm)
        return int(match.group(1)) if match else None

    return {
        "vgpr": find_int(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": find_int(r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds_bytes": find_int(r"\.amdhsa_group_segment_fixed_size (\d+)"),
        "triton_shared_bytes": getattr(metadata, "shared", None),
        "num_warps": getattr(metadata, "num_warps", None),
        "num_stages": getattr(metadata, "num_stages", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(
            metadata, "matrix_instr_nonkdim", None
        ),
        "kpack": getattr(metadata, "kpack", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
    }


def _production_config(n: int, k: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, GROUP_N, GROUP_K)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(select_w8a8_block_fp8_config(configs, M))


def _launch_production(
    tensors: dict[str, torch.Tensor], config: dict[str, Any]
) -> Any:
    a, b, c = tensors["a"], tensors["b"], tensors["production_out"]
    a_scale, b_scale = tensors["a_scale"], tensors["b_scale"]
    n, k = b.shape

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(M, meta["BLOCK_SIZE_M"])
            * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
        )

    scalar_b_scale = (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= GROUP_N
        and GROUP_N % config["BLOCK_SIZE_N"] == 0
    )
    return _w8a8_triton_block_scaled_mm[grid](
        a,
        b,
        c,
        a_scale,
        b_scale,
        M,
        n,
        k,
        GROUP_N,
        GROUP_K,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        c.stride(0),
        c.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        EVEN_M=M % config["BLOCK_SIZE_M"] == 0,
        EVEN_N=n % config["BLOCK_SIZE_N"] == 0,
        EVEN_K=k % config["BLOCK_SIZE_K"] == 0,
        CONTIGUOUS_FAST_PATH=True,
        SCALAR_B_SCALE=scalar_b_scale,
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )


def _launch_persistent(
    tensors: dict[str, torch.Tensor], programs: int, group_size_m: int
) -> Any:
    a, b, c = tensors["a"], tensors["b"], tensors["persistent_out"]
    a_scale, b_scale = tensors["a_scale"], tensors["b_scale"]
    n, k = b.shape
    return _persistent_block_fp8_kernel[(programs,)](
        a,
        b,
        c,
        a_scale,
        b_scale,
        M,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        c.stride(0),
        c.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        BLOCK_SIZE_M=64,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=128,
        GROUP_SIZE_M=group_size_m,
        NUM_PROGRAMS=programs,
        EVEN_M=True,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=16,
        waves_per_eu=2,
        kpack=1,
        num_ctas=1,
    )


def _time_ms(
    fn: Callable[[], Any], warmup: int, iterations: int, repeats: int
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    raw_ms = []
    for _ in range(repeats):
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        raw_ms.append(start.elapsed_time(end) / iterations)
    ordered = sorted(raw_ms)
    return {
        "raw_ms": raw_ms,
        "median_ms": statistics.median(raw_ms),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
    }


def _make_tensors(n: int, k: int, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    fp8 = torch.float8_e4m3fn
    limit = torch.finfo(fp8).max
    a = torch.empty((M, k), device="cuda", dtype=torch.float32).uniform_(
        -limit, limit
    ).to(fp8)
    b = torch.empty((n, k), device="cuda", dtype=torch.float32).uniform_(
        -limit, limit
    ).to(fp8)
    return {
        "a": a,
        "b": b,
        "a_scale": torch.empty(
            (M, triton.cdiv(k, GROUP_K)), device="cuda", dtype=torch.float32
        ).uniform_(1.0e-4, 1.0e-2),
        "b_scale": torch.empty(
            (triton.cdiv(n, GROUP_N), triton.cdiv(k, GROUP_K)),
            device="cuda",
            dtype=torch.float32,
        ).uniform_(1.0e-4, 1.0e-2).to(torch.bfloat16),
        "production_out": torch.empty((M, n), device="cuda", dtype=torch.bfloat16),
        "persistent_out": torch.empty((M, n), device="cuda", dtype=torch.bfloat16),
    }


def _sample_error(
    tensors: dict[str, torch.Tensor],
    output_key: str,
    sample_rows: torch.Tensor,
    sample_cols: torch.Tensor,
) -> dict[str, float | int]:
    a = tensors["a"].index_select(0, sample_rows).float()
    b = tensors["b"].index_select(0, sample_cols).float()
    a_scale = tensors["a_scale"].index_select(0, sample_rows).float()
    b_scale = tensors["b_scale"].index_select(
        0, sample_cols // GROUP_N
    ).float()
    reference = torch.zeros(
        (sample_rows.numel(), sample_cols.numel()),
        device="cuda",
        dtype=torch.float32,
    )
    for scale_k, k_start in enumerate(range(0, a.shape[1], GROUP_K)):
        k_end = min(k_start + GROUP_K, a.shape[1])
        reference += (
            a[:, k_start:k_end] @ b[:, k_start:k_end].T
        ) * a_scale[:, scale_k, None] * b_scale[:, scale_k][None, :]
    candidate = (
        tensors[output_key]
        .index_select(0, sample_rows)
        .index_select(1, sample_cols)
        .float()
    )
    diff = candidate - reference.to(torch.bfloat16).float()
    return {
        "max_abs": diff.abs().max().item(),
        "mean_abs": diff.abs().mean().item(),
        "relative_l2": (
            torch.linalg.vector_norm(diff)
            / torch.linalg.vector_norm(reference).clamp_min(1.0e-30)
        ).item(),
        "nan_count": torch.isnan(candidate).sum().item(),
        "inf_count": torch.isinf(candidate).sum().item(),
    }


def _tflops(n: int, k: int, timing_ms: float) -> float:
    return 2 * M * n * k / (timing_ms * 1.0e9)


@torch.inference_mode()
def run(args: argparse.Namespace) -> dict[str, Any]:
    # Keep the prototype launch helpers simple while allowing the benchmark to
    # reproduce the concrete token counts emitted by mamba-cache alignment.
    # Only one M is measured per process, so updating the module-level value is
    # deterministic and happens before any tensor allocation or Triton JIT.
    global M
    M = args.m
    report: dict[str, Any] = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "m": M,
            "block_shape": [GROUP_N, GROUP_K],
            "persistent_tile": [64, 128, 128],
            "program_counts": args.program_counts,
            "group_sizes_m": args.group_sizes_m,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "acceptance": "median and p95 both >3% versus faster baseline",
        },
        "results": [],
    }
    for shape_index, shape_name in enumerate(args.shapes):
        n, k = SHAPES[shape_name]
        tensors = _make_tensors(n, k, args.seed + shape_index)
        production_config = _production_config(n, k)
        production_compiled = _launch_production(tensors, production_config)
        torch.accelerator.synchronize()
        baseline_before = _time_ms(
            lambda: _launch_production(tensors, production_config),
            args.warmup,
            args.iterations,
            args.repeats,
        )
        candidates = []
        sample_rows = torch.linspace(
            0, M - 1, 16, device="cuda", dtype=torch.long
        )
        sample_cols = torch.linspace(
            0, n - 1, 32, device="cuda", dtype=torch.long
        )
        production_error = _sample_error(
            tensors, "production_out", sample_rows, sample_cols
        )
        for programs in args.program_counts:
            for group_size_m in args.group_sizes_m:
                result: dict[str, Any] = {
                    "programs": programs,
                    "group_size_m": group_size_m,
                }
                try:
                    compiled = _launch_persistent(
                        tensors, programs, group_size_m
                    )
                    torch.accelerator.synchronize()
                    result["error"] = _sample_error(
                        tensors,
                        "persistent_out",
                        sample_rows,
                        sample_cols,
                    )
                    result["resources"] = _resources(compiled)
                    result["timing"] = _time_ms(
                        lambda programs=programs, group_size_m=group_size_m: (
                            _launch_persistent(tensors, programs, group_size_m)
                        ),
                        args.warmup,
                        args.iterations,
                        args.repeats,
                    )
                except Exception as exc:
                    result["error_message"] = f"{type(exc).__name__}: {exc}"
                candidates.append(result)

        baseline_after = _time_ms(
            lambda: _launch_production(tensors, production_config),
            args.warmup,
            args.iterations,
            args.repeats,
        )
        baseline_median = min(
            baseline_before["median_ms"], baseline_after["median_ms"]
        )
        baseline_p95 = min(
            baseline_before["p95_ms"], baseline_after["p95_ms"]
        )
        for candidate in candidates:
            if "timing" not in candidate:
                candidate["accepted"] = False
                continue
            timing = candidate["timing"]
            candidate["median_speedup_pct"] = (
                baseline_median / timing["median_ms"] - 1
            ) * 100
            candidate["p95_speedup_pct"] = (
                baseline_p95 / timing["p95_ms"] - 1
            ) * 100
            candidate["tflops"] = _tflops(n, k, timing["median_ms"])
            error = candidate["error"]
            candidate["accepted"] = bool(
                candidate["median_speedup_pct"] > 3.0
                and candidate["p95_speedup_pct"] > 3.0
                and error["nan_count"] == 0
                and error["inf_count"] == 0
                and error["relative_l2"] <= 0.03
            )
        report["results"].append(
            {
                "shape": shape_name,
                "n": n,
                "k": k,
                "production_config": production_config,
                "production_resources": _resources(production_compiled),
                "production_error": production_error,
                "baseline_before": baseline_before,
                "baseline_after": baseline_after,
                "baseline_reference_ms": baseline_median,
                "baseline_tflops": _tflops(n, k, baseline_median),
                "candidates": candidates,
            }
        )
        del tensors
        torch.accelerator.empty_cache()
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m",
        type=int,
        default=M,
        help="Concrete token count (for example the production 448/4160 split)",
    )
    parser.add_argument(
        "--shapes", nargs="+", choices=tuple(SHAPES), default=list(SHAPES)
    )
    parser.add_argument(
        "--program-counts", type=int, nargs="+", default=[32, 64, 128, 256]
    )
    parser.add_argument(
        "--group-sizes-m", type=int, nargs="+", default=[1, 8, 32]
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--list-configs", action="store_true")
    args = parser.parse_args()
    if args.m <= 0 or any(
        value <= 0 for value in args.program_counts + args.group_sizes_m
    ):
        parser.error("M, program counts and group sizes must be positive")
    if args.warmup < 0 or args.iterations <= 0 or args.repeats < 5:
        parser.error("warmup must be non-negative; iterations positive; repeats >=5")
    return args


def main() -> None:
    args = parse_args()
    if args.list_configs:
        print(
            json.dumps(
                {
                    "m": args.m,
                    "shapes": args.shapes,
                    "program_counts": args.program_counts,
                    "group_sizes_m": args.group_sizes_m,
                },
                indent=2,
            )
        )
        return
    if not current_platform.is_rocm():
        raise RuntimeError("ROCm is required")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("benchmark is specialized for Radeon R9700")
    report = run(args)
    rendered = json.dumps(report, indent=2) + "\n"
    print(rendered, end="")
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(rendered)


if __name__ == "__main__":
    main()
