#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Prototype low-VGPR block-FP8 scale accumulation on gfx1201.

This is deliberately a benchmark-only experiment.  It fixes the candidate
geometry at BM128/BN128/BK128 and compares the production Triton kernel with:

* ``dot_then_fmac``: the usual per-K dot fragment, but with an explicitly tied
  ``v_fmac_f32`` destination for ``acc += dot * row_scale``;
* ``scale_recurrence``: keep the accumulator in the previous K block's scale
  domain, change basis with ``previous_scale / current_scale``, and feed that
  fragment directly to ``tl.dot(..., acc=...)``.  This removes the live dot
  result fragment from the K loop.  The final accumulator is converted back to
  the true scale domain once after the loop.
* ``fast_scale_recurrence``: the same recurrence with gfx1201's approximate
  vector reciprocal.  It tests whether precise division is the dependency-chain
  bottleneck while retaining the same low-register dataflow.

No production config or kernel is modified.  A candidate is recommendable only
when all five Qwen3.6 TP2 shapes are finite, sampled-allclose at rtol=3%, and
the alternating paired median is at least 3% faster than production.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _w8a8_triton_block_scaled_mm,
    get_w8a8_block_fp8_configs,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

BLOCK = 128
SHAPES = (
    (17408, 5120),
    (5120, 8704),
    (8192, 5120),
    (7168, 5120),
    (5120, 3072),
)


@triton.jit
def _gfx1201_block_fp8_scale_recurrence_kernel(
    A,
    B,
    C,
    As,
    Bs,
    M,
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
    GROUP_SIZE_M: tl.constexpr,
    MODE: tl.constexpr,
):
    BLOCK_M: tl.constexpr = 128
    BLOCK_N: tl.constexpr = 128
    BLOCK_K: tl.constexpr = 128

    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n = tl.cdiv(N, BLOCK_N)
    programs_per_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // programs_per_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (pid % group_m)
    pid_n = (pid % programs_per_group) // group_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = A + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn
    as_ptrs = As + offs_m * stride_As_m

    # BN=group_n=128, hence one scalar weight scale covers the whole tile.
    # Keeping this pointer scalar is essential: broadcasting a repeated Bs
    # vector was one source of register pressure in earlier BM128 prototypes.
    bs_ptr = Bs + pid_n * stride_Bs_n

    accumulator = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    previous_scale = tl.full((BLOCK_M,), 1.0, tl.float32)
    # This prototype intentionally requires M/N/K to be multiples of 128, as
    # are M=4608 and all five target shapes.  Matching production's contiguous
    # fast path matters: carrying redundant masks through the K loop costs
    # several percent and would invalidate a close kernel comparison.
    for k_block in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        b = tl.load(b_ptrs)
        a_scale = tl.load(as_ptrs + k_block * stride_As_k).to(tl.float32)
        b_scale = tl.load(bs_ptr + k_block * stride_Bs_k).to(tl.float32)
        current_scale = a_scale * b_scale

        if MODE == 0:
            # Explicit tied destination.  The first input has LLVM constraint
            # ``0`` and aliases output $0, so v_fmac reads and overwrites the
            # accumulator register instead of allocating a second result.
            dot = tl.dot(a, b)
            accumulator = tl.inline_asm_elementwise(
                asm="v_fmac_f32_e32 $0, $2, $3",
                constraints="=v,0,v,v",
                args=[accumulator, dot, current_scale[:, None]],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
        else:
            # If U_(i-1) is in scale S_(i-1), then
            #   U_i = U_(i-1) * S_(i-1)/S_i + dot_i
            # is in scale S_i.  tl.dot consumes the re-based accumulator
            # directly, avoiding a separately live dot output fragment.
            if k_block == 0:
                rebased = accumulator
            else:
                if MODE == 2:
                    ratio = tl.inline_asm_elementwise(
                        asm=(
                            "v_rcp_f32_e32 $0, $2\n"
                            "v_mul_f32_e32 $0, $1, $0"
                        ),
                        constraints="=v,v,v",
                        args=[previous_scale, current_scale],
                        dtype=tl.float32,
                        is_pure=True,
                        pack=1,
                    )
                else:
                    ratio = previous_scale / current_scale
                rebased = accumulator * ratio[:, None]
            accumulator = tl.dot(a, b, acc=rebased)
            previous_scale = current_scale

        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk

    if MODE != 0:
        accumulator *= previous_scale[:, None]

    c = accumulator.to(tl.bfloat16)
    c_ptrs = C + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(c_ptrs, c)


def _production_config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(configs[min(configs, key=lambda anchor: abs(anchor - m))])


def _production_scalar(config: dict[str, Any]) -> bool:
    return (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= BLOCK
        and BLOCK % config["BLOCK_SIZE_N"] == 0
    )


def _launch_production(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[0]

    def grid(meta: dict[str, Any]) -> tuple[int]:
        return (
            triton.cdiv(m, meta["BLOCK_SIZE_M"])
            * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
        )

    return _w8a8_triton_block_scaled_mm[grid](
        a,
        b,
        output,
        a_scale,
        b_scale,
        m,
        n,
        k,
        BLOCK,
        BLOCK,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        output.stride(0),
        output.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        EVEN_M=m % config["BLOCK_SIZE_M"] == 0,
        EVEN_N=n % config["BLOCK_SIZE_N"] == 0,
        EVEN_K=k % config["BLOCK_SIZE_K"] == 0,
        CONTIGUOUS_FAST_PATH=True,
        SCALAR_B_SCALE=_production_scalar(config),
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )


def _launch_candidate(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
    mode: int,
) -> Any:
    m, k = a.shape
    n = b.shape[0]
    grid = (triton.cdiv(m, BLOCK) * triton.cdiv(n, BLOCK),)
    return _gfx1201_block_fp8_scale_recurrence_kernel[grid](
        a,
        b,
        output,
        a_scale,
        b_scale,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(1),
        b.stride(0),
        output.stride(0),
        output.stride(1),
        a_scale.stride(0),
        a_scale.stride(1),
        b_scale.stride(1),
        b_scale.stride(0),
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        MODE=mode,
        num_warps=8,
        num_stages=1,
        matrix_instr_nonkdim=config["matrix_instr_nonkdim"],
        waves_per_eu=config["waves_per_eu"],
        kpack=config["kpack"],
        num_ctas=1,
    )


def _find_int(asm: str, pattern: str) -> int | None:
    match = re.search(pattern, asm)
    return int(match.group(1)) if match else None


def _resources(compiled: Any) -> dict[str, Any]:
    asm = compiled.asm.get("amdgcn", "")
    metadata = compiled.metadata
    return {
        "vgpr": _find_int(asm, r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": _find_int(asm, r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds_bytes": _find_int(
            asm, r"\.amdhsa_group_segment_fixed_size (\d+)"
        ),
        "private_segment_bytes": _find_int(
            asm, r"\.amdhsa_private_segment_fixed_size (\d+)"
        ),
        "scratch_loads": len(re.findall(r"\bscratch_load_", asm)),
        "scratch_stores": len(re.findall(r"\bscratch_store_", asm)),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
        "fmac_instructions": len(re.findall(r"\bv_fmac_f32\b", asm)),
        "fma_instructions": len(re.findall(r"\bv_fma_f32\b", asm)),
        "div_instructions": len(re.findall(r"\bv_(?:div|rcp)_f32\b", asm)),
        "num_warps": getattr(metadata, "num_warps", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _timed(
    fn: Callable[[], Any], warmup: int, iterations: int, repeats: int
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    raw = []
    for _ in range(repeats):
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        raw.append(start.elapsed_time(end) / iterations)
    return {
        "median_ms": statistics.median(raw),
        "p95_ms": _percentile(raw, 0.95),
        "raw_ms": raw,
    }


def _paired(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    warmup: int,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        baseline()
        candidate()
    torch.accelerator.synchronize()

    def once(fn: Callable[[], Any]) -> float:
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

    baseline_raw = []
    candidate_raw = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(once(candidate))
            baseline_raw.append(once(baseline))
        else:
            baseline_raw.append(once(baseline))
            candidate_raw.append(once(candidate))
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_median_ms": baseline_ms,
        "candidate_median_ms": candidate_ms,
        "speedup": baseline_ms / candidate_ms,
    }


def _sample_error(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rows: torch.Tensor,
    cols: torch.Tensor,
) -> dict[str, Any]:
    got = actual.index_select(0, rows).index_select(1, cols).float()
    ref = expected.index_select(0, rows).index_select(1, cols).float()
    diff = (got - ref).abs()
    finite = torch.isfinite(got)
    return {
        "max_abs": diff.max().item(),
        "mean_abs": diff.mean().item(),
        "max_rel": (diff / ref.abs().clamp_min(1e-3)).max().item(),
        "allclose_rtol_3pct": bool(
            torch.allclose(got, ref, rtol=0.03, atol=2e-3)
        ),
        "nan_count": int(torch.isnan(got).sum().item()),
        "inf_count": int(torch.isinf(got).sum().item()),
        "finite": bool(finite.all()),
    }


def _make_fp8(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(dtype)


def _configs(group_m: int) -> list[dict[str, int]]:
    return [
        {
            "GROUP_SIZE_M": group_m,
            "matrix_instr_nonkdim": matrix_instr,
            "waves_per_eu": waves,
            "kpack": kpack,
        }
        for matrix_instr in (0, 16)
        for waves in (0, 1, 2)
        for kpack in (1, 2)
    ]


def _run_shape(
    n: int,
    k: int,
    args: argparse.Namespace,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    m = args.m
    a = _make_fp8((m, k), fp8_dtype)
    b = _make_fp8((n, k), fp8_dtype)
    # Strictly positive scales are representative of a serialized block-FP8
    # checkpoint and are required by the scale-domain recurrence.
    a_scale = torch.empty(
        (m, triton.cdiv(k, BLOCK)), device="cuda", dtype=torch.float32
    ).uniform_(args.scale_min, args.scale_max)
    b_scale = torch.empty(
        (triton.cdiv(n, BLOCK), triton.cdiv(k, BLOCK)),
        device="cuda",
        dtype=torch.float32,
    ).uniform_(args.scale_min, args.scale_max)
    b_scale = b_scale.to(
        {
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }[args.weight_scale_dtype]
    )
    production_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    candidate_output = torch.empty_like(production_output)

    production_config = _production_config(n, k, m)
    production_fn = lambda: _launch_production(
        a, b, a_scale, b_scale, production_output, production_config
    )
    production_compiled = production_fn()
    torch.accelerator.synchronize()
    production_timing = _timed(
        production_fn, args.warmup, args.iterations, args.repeats
    )
    production_timing["tflops"] = (
        2.0 * m * n * k / (production_timing["median_ms"] * 1.0e9)
    )

    rows = torch.linspace(0, m - 1, 16, device="cuda").long()
    cols = torch.linspace(0, n - 1, 32, device="cuda").long()
    group_m = int(production_config.get("GROUP_SIZE_M", 8))
    candidates = []
    modes = (
        ("dot_then_fmac", 0),
        ("scale_recurrence", 1),
        ("fast_scale_recurrence", 2),
    )
    for mode_name, mode in modes:
        for config in _configs(group_m):
            entry: dict[str, Any] = {
                "mode": mode_name,
                "config": config,
            }
            candidate_fn = lambda mode=mode, config=config: _launch_candidate(
                a, b, a_scale, b_scale, candidate_output, config, mode
            )
            try:
                compiled = candidate_fn()
                torch.accelerator.synchronize()
                entry["resources"] = _resources(compiled)
                entry["correctness"] = _sample_error(
                    candidate_output, production_output, rows, cols
                )
                if not (
                    entry["correctness"]["finite"]
                    and entry["correctness"]["allclose_rtol_3pct"]
                ):
                    entry["rejected"] = "correctness"
                else:
                    timing = _timed(
                        candidate_fn,
                        args.warmup,
                        args.iterations,
                        args.repeats,
                    )
                    timing["tflops"] = (
                        2.0 * m * n * k / (timing["median_ms"] * 1.0e9)
                    )
                    timing["screen_speedup"] = (
                        production_timing["median_ms"] / timing["median_ms"]
                    )
                    entry["timing"] = timing
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
            candidates.append(entry)

    valid = [entry for entry in candidates if "timing" in entry]
    if not valid:
        best = None
    else:
        best = min(valid, key=lambda entry: entry["timing"]["median_ms"])
        best_mode = dict(modes)[best["mode"]]
        best_fn = lambda: _launch_candidate(
            a,
            b,
            a_scale,
            b_scale,
            candidate_output,
            best["config"],
            best_mode,
        )
        verification = _paired(
            production_fn,
            best_fn,
            args.verify_warmup,
            args.verify_iterations,
            args.verify_repeats,
        )
        verification["candidate_tflops"] = (
            2.0 * m * n * k / (verification["candidate_median_ms"] * 1.0e9)
        )
        verification["production_tflops"] = (
            2.0 * m * n * k / (verification["baseline_median_ms"] * 1.0e9)
        )
        verification["passes_3pct"] = verification["speedup"] >= 1.03
        best = {
            "mode": best["mode"],
            "config": best["config"],
            "resources": best["resources"],
            "correctness": best["correctness"],
            "screen_timing": best["timing"],
            "verification": verification,
        }

    result = {
        "M": m,
        "N": n,
        "K": k,
        "production": {
            "config": production_config,
            "resources": _resources(production_compiled),
            "timing": production_timing,
        },
        "candidates": candidates,
        "best": best,
    }
    del a, b, a_scale, b_scale, production_output, candidate_output
    torch.accelerator.empty_cache()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=4608)
    parser.add_argument("--shape", type=int, choices=range(5), nargs="+")
    parser.add_argument("--scale-min", type=float, default=0.005)
    parser.add_argument("--scale-max", type=float, default=0.02)
    parser.add_argument(
        "--weight-scale-dtype",
        choices=("bfloat16", "float32"),
        default="bfloat16",
        help="Qwen3.6-27B-FP8 serializes block weight scales as BF16",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--verify-warmup", type=int, default=5)
    parser.add_argument("--verify-iterations", type=int, default=8)
    parser.add_argument("--verify-repeats", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.m <= 0 or args.m % BLOCK:
        parser.error("--m must be a positive multiple of 128")
    if not 0 < args.scale_min <= args.scale_max:
        parser.error("scale range must be positive and ordered")
    counts = (
        args.warmup,
        args.iterations,
        args.repeats,
        args.verify_warmup,
        args.verify_iterations,
        args.verify_repeats,
    )
    if min(counts) <= 0:
        parser.error("all warmup/iteration/repeat values must be positive")
    return args


def main() -> None:
    args = parse_args()
    if not current_platform.is_rocm():
        raise RuntimeError("this benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("this benchmark is specialized for Radeon R9700")
    torch.manual_seed(args.seed)
    fp8_dtype = current_platform.fp8_dtype()
    selected = SHAPES if args.shape is None else tuple(SHAPES[i] for i in args.shape)
    report: dict[str, Any] = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "fp8_dtype": str(fp8_dtype),
            "weight_scale_dtype": args.weight_scale_dtype,
            "geometry": "BM128_BN128_BK128_8warps_stage1",
            "m": args.m,
            "scale_range": [args.scale_min, args.scale_max],
            "acceptance": "finite + rtol<=3% + paired median speedup>=3% on all shapes",
        },
        "results": [],
    }
    for n, k in selected:
        print(f"testing M={args.m} N={n} K={k}", flush=True)
        result = _run_shape(n, k, args, fp8_dtype)
        report["results"].append(result)
        best = result["best"]
        if best is None:
            print("  no correct candidate", flush=True)
        else:
            verify = best["verification"]
            print(
                f"  best={best['mode']} speedup={verify['speedup']:.4f} "
                f"tflops={verify['candidate_tflops']:.2f} "
                f"vgpr={best['resources']['vgpr']} "
                f"passes_3pct={verify['passes_3pct']}",
                flush=True,
            )

    bests = [result["best"] for result in report["results"]]
    report["recommend_integration"] = bool(
        len(bests) == len(SHAPES)
        and all(
            best is not None
            and best["correctness"]["finite"]
            and best["correctness"]["allclose_rtol_3pct"]
            and best["verification"]["passes_3pct"]
            for best in bests
        )
    )
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")
    else:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
