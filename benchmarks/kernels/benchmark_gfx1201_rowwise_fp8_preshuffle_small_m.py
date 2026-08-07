#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prototype a small-M FP8 GEMM that consumes AITER's shuffled weight.

The production AITER bpreshuffle GEMM is substantially faster for Gemma's
prefill shapes, but CK has no gfx1201 solution for two projections below
M=256.  This benchmark evaluates a layout-compatible Triton fallback without
duplicating the model weight.  It deliberately does not modify runtime
dispatch.
"""

from __future__ import annotations

import argparse
import itertools
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


@triton.jit
def _preshuffled_ptpc_fp8_kernel(
    a_ptr,
    w_ptr,
    a_scale_ptr,
    w_scale_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    # shuffle_weight(N, K), layout=(16, 16), stores logical W[n, k] as
    # [n//16, k//32, (k%32)//16, n%16, k%16].  Keep the address expression
    # here so both the candidate and AITER large-M path consume identical
    # one-time-prepared bytes.
    n_block = offs_n // 16
    n_inner = offs_n % 16
    k_blocks = K // 32
    for k0 in range(0, K, BLOCK_K):
        logical_k = k0 + offs_k
        k_block = logical_k // 32
        k_half = (logical_k % 32) // 16
        k_inner = logical_k % 16
        w_offsets = (
            ((((n_block[None, :] * k_blocks + k_block[:, None]) * 2
               + k_half[:, None]) * 16 + n_inner[None, :]) * 16)
            + k_inner[:, None]
        )
        a = tl.load(
            a_ptr + offs_m[:, None] * K + logical_k[None, :],
            mask=(offs_m[:, None] < M) & (logical_k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_ptr + w_offsets,
            mask=(logical_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, w, acc, out_dtype=tl.float32)

    a_scale = tl.load(a_scale_ptr + offs_m, mask=offs_m < M, other=0.0)
    w_scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc *= a_scale[:, None] * w_scale[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


@triton.jit
def _preshuffled_ptpc_fp8_physical_kernel(
    a_ptr,
    w_ptr,
    a_scale_ptr,
    w_scale_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Load each shuffled 16x16 weight block as one contiguous transaction."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * 16 + tl.arange(0, 16)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, 16), tl.float32)

    # One N block contains K/16 consecutive physical 16x16 blocks.  Loading
    # BLOCK_K*16 consecutive values avoids the gather pattern in the generic
    # address expression; the only permutation is then a register transpose.
    n_block_base = pid_n * K * 16
    physical_offsets = tl.arange(0, BLOCK_K * 16)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(
            a_ptr + offs_m[:, None] * K + (k0 + offs_k)[None, :],
            mask=offs_m[:, None] < M,
            other=0.0,
        )
        physical = tl.load(w_ptr + n_block_base + k0 * 16 + physical_offsets)
        # Physical order is [K/16, N_inner, K_inner]; dot needs
        # [K/16, K_inner, N_inner].
        physical = tl.reshape(physical, (BLOCK_K // 16, 16, 16))
        logical = tl.trans(physical, 0, 2, 1)
        logical = tl.reshape(logical, (BLOCK_K, 16))
        acc = tl.dot(a, logical, acc, out_dtype=tl.float32)

    a_scale = tl.load(a_scale_ptr + offs_m, mask=offs_m < M, other=0.0)
    w_scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc *= a_scale[:, None] * w_scale[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def _launch(
    a: torch.Tensor,
    shuffled_w: torch.Tensor,
    a_scale: torch.Tensor,
    w_scale: torch.Tensor,
    out: torch.Tensor,
    config: dict[str, int],
) -> Any:
    m, k = a.shape
    n = shuffled_w.shape[0]
    if config.get("physical", 0):
        return _preshuffled_ptpc_fp8_physical_kernel[
            (triton.cdiv(m, config["BLOCK_M"]), triton.cdiv(n, 16))
        ](
            a,
            shuffled_w,
            a_scale,
            w_scale,
            out,
            M=m,
            N=n,
            K=k,
            BLOCK_M=config["BLOCK_M"],
            BLOCK_K=config["BLOCK_K"],
            num_warps=config["num_warps"],
            num_stages=1,
            waves_per_eu=config["waves_per_eu"],
            matrix_instr_nonkdim=16,
            kpack=1,
        )
    return _preshuffled_ptpc_fp8_kernel[
        (triton.cdiv(m, config["BLOCK_M"]), triton.cdiv(n, config["BLOCK_N"]))
    ](
        a,
        shuffled_w,
        a_scale,
        w_scale,
        out,
        M=m,
        N=n,
        K=k,
        BLOCK_M=config["BLOCK_M"],
        BLOCK_N=config["BLOCK_N"],
        BLOCK_K=config["BLOCK_K"],
        num_warps=config["num_warps"],
        num_stages=1,
        waves_per_eu=config["waves_per_eu"],
        matrix_instr_nonkdim=16,
        kpack=1,
    )


def _event_ms(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.Event(enable_timing=True)
    end = torch.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _median_ms(fn: Callable[[], Any], iterations: int, repeats: int) -> float:
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    return statistics.median(_event_ms(fn, iterations) for _ in range(repeats))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", nargs="+", type=int, default=[1, 4, 8, 32, 128, 256])
    parser.add_argument("--shape", nargs=2, type=int, action="append", metavar=("N", "K"))
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    shapes = args.shape or [(5376, 4096), (5376, 10752)]

    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    if "gfx1201" not in props.gcnArchName:
        raise RuntimeError(f"requires gfx1201, got {props.gcnArchName}")
    from aiter.ops.shuffle import shuffle_weight

    fp8 = current_platform.fp8_dtype()
    configs = [
        {
            "BLOCK_M": bm,
            "BLOCK_N": bn,
            "BLOCK_K": bk,
            "num_warps": nw,
            "waves_per_eu": waves,
        }
        for bm, bn, bk, nw, waves in itertools.product(
            (16, 32), (32, 64, 128), (32, 64, 128), (4, 8), (0, 1, 2)
        )
        if not (nw == 8 and bm * bn < 2048)
    ]
    configs += [
        {
            "BLOCK_M": bm,
            "BLOCK_N": 16,
            "BLOCK_K": bk,
            "num_warps": nw,
            "waves_per_eu": waves,
            "physical": 1,
        }
        for bm, bk, nw, waves in itertools.product(
            (16, 32), (32, 64, 128), (4, 8), (0, 1, 2)
        )
    ]
    report: dict[str, Any] = {"arch": props.gcnArchName, "points": []}
    for n, k in shapes:
        logical_w = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8).to(fp8)
        shuffled_w = shuffle_weight(logical_w.contiguous())
        w_scale = torch.empty((n, 1), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02)
        one = torch.ones(1, device="cuda", dtype=torch.float32)
        for m in args.m:
            a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8).to(fp8)
            a_scale = torch.empty((m, 1), device="cuda", dtype=torch.float32).uniform_(0.005, 0.02)

            def baseline() -> torch.Tensor:
                raw = torch._scaled_mm(
                    a, logical_w.t(), scale_a=one, scale_b=one, out_dtype=torch.float32
                )
                return (raw * a_scale * w_scale.t()).bfloat16()

            reference = baseline()
            rows = []
            for config in configs:
                out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
                candidate = lambda config=config, out=out: _launch(
                    a, shuffled_w, a_scale, w_scale, out, config
                )
                row: dict[str, Any] = {"config": config}
                try:
                    compiled = candidate()
                    torch.cuda.synchronize()
                    row["allclose"] = bool(
                        torch.allclose(out.float(), reference.float(), rtol=0.02, atol=2e-4)
                    )
                    row["max_abs"] = float((out.float() - reference.float()).abs().max())
                    if row["allclose"]:
                        row["median_ms"] = _median_ms(
                            candidate, args.iterations, args.repeats
                        )
                        asm = compiled.asm.get("amdgcn", "")
                        row["wmma_count"] = asm.count("v_wmma_")
                except Exception as exc:
                    row["error"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)
            valid = sorted((r for r in rows if "median_ms" in r), key=lambda r: r["median_ms"])
            baseline_ms = _median_ms(baseline, args.iterations, args.repeats)
            best = valid[0] if valid else None
            point = {
                "M": m,
                "N": n,
                "K": k,
                "baseline_ms": baseline_ms,
                "best": best,
                "speedup": baseline_ms / best["median_ms"] if best else None,
                "top": valid[:5],
                "failures": sum("error" in r for r in rows),
            }
            report["points"].append(point)
            print(
                f"M={m} N={n} K={k}: baseline={baseline_ms:.4f} ms "
                f"best={best['median_ms'] if best else None} "
                f"speedup={point['speedup']}",
                flush=True,
            )
            del a, a_scale, reference
        del logical_w, shuffled_w, w_scale
        torch.cuda.empty_cache()
    if args.json_output:
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
