# SPDX-License-Identifier: Apache-2.0
"""Prototype fused Qwen gate_up block-FP8 GEMM + SiLU/mul + FP8 quant.

This file is deliberately independent from the production dispatch.  It
compares one experimental Triton launch with the current two-kernel path:

    w8a8_triton_block_scaled_mm(output_dtype=torch.bfloat16)
    + torch.ops._C.silu_and_mul_per_block_quant

The Qwen3.x-27B TP=2 gate_up projection has N=17408, K=5120 and produces
``gate || up`` with H=8704.  One prototype CTA computes matching 128-column
gate and up groups so the activation tile and activation scales are reused.
The CTA also owns one complete group-128 output quantization domain.

No production code imports this module.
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

import vllm._custom_ops as ops
from vllm import envs
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
    w8a8_triton_block_scaled_mm,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

N = 17408
K = 5120
H = 8704
GROUP_N = 128
GROUP_K = 128


@triton.jit
def _fused_gate_up_silu_quant_kernel(
    A,
    B,
    As,
    Bs,
    Out,
    OutS,
    M,
    H_DIM: tl.constexpr,
    K_DIM: tl.constexpr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_asm: tl.constexpr,
    stride_ask: tl.constexpr,
    stride_bsk: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_om: tl.constexpr,
    stride_on: tl.constexpr,
    stride_osm: tl.constexpr,
    stride_osn: tl.constexpr,
    FP8_MIN: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # GROUP_M ordering keeps several M tiles of the same gate/up weight group
    # adjacent.  pid_n is also exactly the output group-128 scale index.
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = H_DIM // BLOCK_N
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + (pid % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    gate_b_ptrs = (
        B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    )
    up_b_ptrs = gate_b_ptrs + H_DIM * stride_bn
    as_ptrs = As + offs_m * stride_asm

    # BLOCK_N=GROUP_N, hence each B scale is a scalar shared by the CTA.
    gate_bs_ptr = Bs + pid_n * stride_bsn
    up_bs_ptr = Bs + (H_DIM // BLOCK_N + pid_n) * stride_bsn

    gate_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k_group in range(0, K_DIM // BLOCK_K):
        a = tl.load(
            a_ptrs,
            mask=offs_m[:, None] < M,
            other=0.0,
        )
        # N, K and the paired column groups are exact multiples of 128.
        gate_b = tl.load(gate_b_ptrs)
        up_b = tl.load(up_b_ptrs)
        a_s = tl.load(
            as_ptrs + k_group * stride_ask,
            mask=offs_m < M,
            other=0.0,
        )
        gate_b_s = tl.load(gate_bs_ptr + k_group * stride_bsk)
        up_b_s = tl.load(up_bs_ptr + k_group * stride_bsk)

        gate_acc += tl.dot(a, gate_b) * (a_s * gate_b_s)[:, None]
        up_acc += tl.dot(a, up_b) * (a_s * up_b_s)[:, None]
        a_ptrs += BLOCK_K * stride_ak
        gate_b_ptrs += BLOCK_K * stride_bk
        up_b_ptrs += BLOCK_K * stride_bk

    # Preserve the production graph's BF16 boundaries.  The first narrowing
    # is the block-FP8 GEMM output.  The fused activation op then narrows the
    # SiLU result and the multiplication result separately before absmax.
    gate = gate_acc.to(tl.bfloat16).to(tl.float32)
    up = up_acc.to(tl.bfloat16).to(tl.float32)
    silu_gate = gate / (1.0 + tl.exp(-gate))
    narrowed_silu = silu_gate.to(tl.bfloat16).to(tl.float32)
    result = (narrowed_silu * up).to(tl.bfloat16).to(tl.float32)

    absmax = tl.max(tl.abs(result), axis=1)
    scale = tl.maximum(absmax, 1.0e-10) / FP8_MAX
    quant = tl.clamp(result / scale[:, None], FP8_MIN, FP8_MAX).to(
        Out.dtype.element_ty
    )

    out_ptrs = Out + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, quant, mask=offs_m[:, None] < M)
    scale_ptrs = OutS + offs_m * stride_osm + pid_n * stride_osn
    tl.store(scale_ptrs, scale, mask=offs_m < M)


def _prototype_configs(args: argparse.Namespace) -> list[dict[str, int]]:
    return [
        {
            "BLOCK_M": block_m,
            "BLOCK_N": GROUP_N,
            "BLOCK_K": GROUP_K,
            "GROUP_M": args.group_m,
            "num_warps": num_warps,
            "num_stages": args.num_stages,
            "matrix_instr_nonkdim": matrix_instr_nonkdim,
            "waves_per_eu": waves_per_eu,
            "kpack": kpack,
        }
        for block_m in args.block_ms
        for num_warps in args.num_warps
        for matrix_instr_nonkdim in args.matrix_instr_nonkdim
        for waves_per_eu in args.waves_per_eu
        for kpack in args.kpack
    ]


def fused_gate_up_silu_quant(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    config: dict[str, int],
    *,
    return_compiled_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, Any]:
    """Launch the standalone prototype for the fixed Qwen TP2 shape."""
    if a.ndim != 2 or a.shape[1] != K:
        raise ValueError(f"A must have shape [M, {K}], got {tuple(a.shape)}")
    if tuple(b.shape) != (N, K):
        raise ValueError(f"B must have shape [{N}, {K}], got {tuple(b.shape)}")
    if tuple(a_scale.shape) != (a.shape[0], K // GROUP_K):
        raise ValueError("unexpected activation-scale shape")
    if tuple(b_scale.shape) != (N // GROUP_N, K // GROUP_K):
        raise ValueError("unexpected weight-scale shape")
    if config["BLOCK_N"] != GROUP_N or config["BLOCK_K"] != GROUP_K:
        raise ValueError("prototype requires BLOCK_N=BLOCK_K=128")

    m = a.shape[0]
    out = torch.empty((m, H), dtype=a.dtype, device=a.device)
    out_scale = torch.empty((m, H // GROUP_N), dtype=torch.float32, device=a.device)
    fp8_info = torch.finfo(a.dtype)

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(m, meta["BLOCK_M"])
            * triton.cdiv(H, meta["BLOCK_N"]),
        )

    compiled = _fused_gate_up_silu_quant_kernel[grid](
        a,
        b,
        a_scale,
        b_scale,
        out,
        out_scale,
        m,
        H,
        K,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        out.stride(0),
        out.stride(1),
        out_scale.stride(0),
        out_scale.stride(1),
        FP8_MIN=fp8_info.min,
        FP8_MAX=fp8_info.max,
        **config,
    )
    if return_compiled_kernel:
        return out, out_scale, compiled
    return out, out_scale


def production_chain(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Current production semantic and performance baseline."""
    gate_up = w8a8_triton_block_scaled_mm(
        a, b, a_scale, b_scale, [GROUP_N, GROUP_K], torch.bfloat16
    )
    return ops.silu_and_mul_per_block_quant(
        gate_up,
        group_size=GROUP_N,
        quant_dtype=a.dtype,
        is_scale_transposed=False,
    )


def _compiled_resources(compiled_kernel: Any) -> dict[str, Any]:
    metadata = compiled_kernel.metadata
    asm = compiled_kernel.asm.get("amdgcn", "")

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
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
    }


def _baseline_gemm_resources(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compile the selected production GEMM config and expose its metadata."""
    configs = get_w8a8_block_fp8_configs(N, K, GROUP_N, GROUP_K)
    if configs:
        config = configs[min(configs, key=lambda anchor: abs(anchor - a.shape[0]))]
    else:
        config = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 32,
            "num_warps": 4,
            "num_stages": 2,
        }

    c = torch.empty((a.shape[0], N), dtype=torch.bfloat16, device=a.device)

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(a.shape[0], meta["BLOCK_SIZE_M"])
            * triton.cdiv(N, meta["BLOCK_SIZE_N"]),
        )

    is_r9700 = current_platform.get_device_name().endswith("R9700")
    scalar_b_scale = (
        is_r9700
        and envs.VLLM_ROCM_GFX1201_BLOCK_FP8_SCALAR_B_SCALE
        and config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= GROUP_N
        and GROUP_N % config["BLOCK_SIZE_N"] == 0
    )
    compiled = _w8a8_triton_block_scaled_mm[grid](
        a,
        b,
        c,
        a_scale,
        b_scale,
        a.shape[0],
        N,
        K,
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
        EVEN_M=a.shape[0] % config["BLOCK_SIZE_M"] == 0,
        EVEN_N=True,
        EVEN_K=True,
        CONTIGUOUS_FAST_PATH=(
            is_r9700 and envs.VLLM_ROCM_GFX1201_BLOCK_FP8_FASTPATH
        ),
        SCALAR_B_SCALE=scalar_b_scale,
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )
    return dict(config), _compiled_resources(compiled)


def _time_cuda(
    fn: Callable[[], tuple[torch.Tensor, torch.Tensor]],
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    result = None
    for _ in range(warmup):
        result = fn()
    torch.accelerator.synchronize()
    del result

    latencies_ms: list[float] = []
    for _ in range(iterations):
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        result = fn()
        end.record()
        end.synchronize()
        latencies_ms.append(start.elapsed_time(end))
        del result

    ordered = sorted(latencies_ms)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    median_ms = statistics.median(latencies_ms)
    return {
        "median_ms": median_ms,
        "p95_ms": ordered[p95_index],
        "samples_ms": latencies_ms,
    }


@torch.no_grad()
def _numerical_error(
    reference_q: torch.Tensor,
    reference_s: torch.Tensor,
    candidate_q: torch.Tensor,
    candidate_s: torch.Tensor,
    chunk_rows: int = 128,
) -> dict[str, float]:
    """Compute quantized, scale and dequantized error without huge temporaries."""
    scale_diff = (candidate_s - reference_s).abs()
    scale_denom = reference_s.abs().clamp_min(1.0e-12)
    scale_max_abs = scale_diff.max().item()
    scale_max_rel = (scale_diff / scale_denom).max().item()

    mismatch = 0
    elements = 0
    dequant_max_abs = 0.0
    dequant_sum_abs = 0.0
    reference_sum_abs = 0.0
    for row_start in range(0, reference_q.shape[0], chunk_rows):
        row_end = min(row_start + chunk_rows, reference_q.shape[0])
        ref_q = reference_q[row_start:row_end]
        cand_q = candidate_q[row_start:row_end]
        mismatch += (ref_q != cand_q).sum().item()
        elements += ref_q.numel()

        ref_scale = reference_s[row_start:row_end].repeat_interleave(
            GROUP_N, dim=1
        )
        cand_scale = candidate_s[row_start:row_end].repeat_interleave(
            GROUP_N, dim=1
        )
        ref_dequant = ref_q.float() * ref_scale
        cand_dequant = cand_q.float() * cand_scale
        diff = (cand_dequant - ref_dequant).abs()
        dequant_max_abs = max(dequant_max_abs, diff.max().item())
        dequant_sum_abs += diff.sum().item()
        reference_sum_abs += ref_dequant.abs().sum().item()

    return {
        "fp8_mismatch_fraction": mismatch / elements,
        "scale_max_abs": scale_max_abs,
        "scale_max_rel": scale_max_rel,
        "dequant_max_abs": dequant_max_abs,
        "dequant_mean_abs": dequant_sum_abs / elements,
        "dequant_relative_l1": dequant_sum_abs / max(reference_sum_abs, 1.0e-30),
    }


def _make_fp8_values(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    # Integer-valued FP8 inputs make setup cheap and keep accumulation in a
    # model-like, non-saturating range once the random block scales are applied.
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(dtype)


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not (current_platform.is_rocm() or current_platform.is_cuda()):
        raise RuntimeError("this benchmark requires a CUDA-like accelerator")
    if H * 2 != N or H % GROUP_N or K % GROUP_K:
        raise AssertionError("fixed Qwen shape must be divisible by block size")

    torch.manual_seed(args.seed)
    fp8_dtype = current_platform.fp8_dtype()
    b = _make_fp8_values((N, K), fp8_dtype)
    # The Qwen3.6 FP8 checkpoint stores block weight scales as BF16; retain
    # that boundary in both the production reference and the fused candidate.
    b_scale = torch.empty(
        (N // GROUP_N, K // GROUP_K), device="cuda", dtype=torch.float32
    ).uniform_(args.scale_min, args.scale_max).to(torch.bfloat16)

    report: dict[str, Any] = {
        "shape": {"N": N, "K": K, "H": H},
        "dtype": str(fp8_dtype),
        "device": current_platform.get_device_name(),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "results": [],
    }
    configs = _prototype_configs(args)

    for m in args.m:
        a = _make_fp8_values((m, K), fp8_dtype)
        a_scale = torch.empty(
            (m, K // GROUP_K), device="cuda", dtype=torch.float32
        ).uniform_(args.scale_min, args.scale_max)

        reference_q, reference_s = production_chain(a, b, a_scale, b_scale)
        baseline_config, baseline_resources = _baseline_gemm_resources(
            a, b, a_scale, b_scale
        )
        torch.accelerator.synchronize()
        baseline_timing = _time_cuda(
            lambda: production_chain(a, b, a_scale, b_scale),
            args.warmup,
            args.iterations,
        )
        baseline_timing["gemm_equivalent_tflops"] = (
            2.0 * m * N * K / (baseline_timing["median_ms"] * 1.0e9)
        )
        m_result: dict[str, Any] = {
            "M": m,
            "baseline": {
                **baseline_timing,
                "gemm_config": baseline_config,
                "gemm_resources": baseline_resources,
                "note": (
                    "resources cover GEMM; the following C++ quant kernel is separate"
                ),
            },
            "candidates": [],
        }

        for config in configs:
            candidate: dict[str, Any] = {"config": config}
            try:
                candidate_q, candidate_s, compiled = fused_gate_up_silu_quant(
                    a,
                    b,
                    a_scale,
                    b_scale,
                    config,
                    return_compiled_kernel=True,
                )
                torch.accelerator.synchronize()
                candidate["resources"] = _compiled_resources(compiled)
                candidate["error"] = _numerical_error(
                    reference_q, reference_s, candidate_q, candidate_s
                )
                timing = _time_cuda(
                    lambda config=config: fused_gate_up_silu_quant(
                        a, b, a_scale, b_scale, config
                    ),
                    args.warmup,
                    args.iterations,
                )
                timing["gemm_equivalent_tflops"] = (
                    2.0 * m * N * K / (timing["median_ms"] * 1.0e9)
                )
                timing["speedup_vs_baseline"] = (
                    baseline_timing["median_ms"] / timing["median_ms"]
                )
                candidate["timing"] = timing
                del candidate_q, candidate_s
            except Exception as exc:  # compile/resource failures are data
                candidate["error_message"] = f"{type(exc).__name__}: {exc}"
            m_result["candidates"].append(candidate)

        report["results"].append(m_result)
        del reference_q, reference_s, a, a_scale
        torch.accelerator.empty_cache()

    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _csv_ints(value: str) -> list[int]:
    try:
        parsed = [int(item) for item in value.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not parsed or any(item <= 0 for item in parsed):
        raise argparse.ArgumentTypeError("values must be positive integers")
    return parsed


def _csv_nonnegative_ints(value: str) -> list[int]:
    try:
        parsed = [int(item) for item in value.split(",") if item]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not parsed or any(item < 0 for item in parsed):
        raise argparse.ArgumentTypeError("values must be non-negative integers")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=_csv_ints, default=[512, 4608, 8192])
    parser.add_argument("--block-ms", type=_csv_ints, default=[32, 64])
    parser.add_argument("--num-warps", type=_csv_ints, default=[4, 8])
    parser.add_argument("--group-m", type=int, default=8)
    parser.add_argument("--num-stages", type=int, default=1)
    parser.add_argument(
        "--matrix-instr-nonkdim", type=_csv_nonnegative_ints, default=[0]
    )
    parser.add_argument("--waves-per-eu", type=_csv_nonnegative_ints, default=[0])
    parser.add_argument("--kpack", type=_csv_ints, default=[1])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scale-min", type=float, default=0.005)
    parser.add_argument("--scale-max", type=float, default=0.02)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="print candidate configs and exit without touching the GPU",
    )
    args = parser.parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        parser.error("--iterations must be positive and --warmup non-negative")
    if args.scale_min <= 0 or args.scale_max <= args.scale_min:
        parser.error("require 0 < --scale-min < --scale-max")
    if any(block_m not in (32, 64) for block_m in args.block_ms):
        parser.error("this prototype currently supports --block-ms 32 and 64")
    if any(warps not in (4, 8) for warps in args.num_warps):
        parser.error("this prototype currently supports --num-warps 4 and 8")
    if any(value not in (0, 16) for value in args.matrix_instr_nonkdim):
        parser.error("--matrix-instr-nonkdim supports 0 and 16")
    if any(value not in (0, 2, 4) for value in args.waves_per_eu):
        parser.error("--waves-per-eu supports 0, 2 and 4")
    if any(value not in (1, 2) for value in args.kpack):
        parser.error("--kpack supports 1 and 2")
    return args


def main() -> None:
    args = parse_args()
    if args.list_configs:
        print(json.dumps(_prototype_configs(args), indent=2))
        return
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
