#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Screen low-risk gfx1201 block-FP8 production-config refinements.

This benchmark deliberately excludes the previously rejected large-CTA,
persistent, schedule-hint and generic AITER blockscale paths.  It retains the
production tile at every (M, N, K) point and explores only:

* tile launch ordering (GROUP_SIZE_M),
* unswept AMD compiler occupancy values and overflow sanitization,
* a second software-pipeline stage on the unchanged production geometry.

Denormal flushing is available only as an explicit diagnostic; it is excluded
from the default production-candidate set because it changes floating-point
semantics.

It never writes a production tuning JSON.  A candidate is reported as accepted
only after full-output correctness and an alternating paired verification
>=3%; ``--stress-correctness`` adds finite-extreme and NaN/Inf scale cases.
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
    select_w8a8_block_fp8_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton

BLOCK = 128
SHAPE_COUNTS = {
    (17408, 5120): 64,  # MLP gate_up, every layer
    (5120, 8704): 64,  # MLP down, every layer
    (8192, 5120): 48,  # GDN qkvz
    (7168, 5120): 16,  # full-attention qkv+gate
    (5120, 3072): 64,  # TP2 attention/GDN output projection
}
GROUP_SWEEP = (1, 2, 4, 8, 16, 32, 64)


def _canonical(config: dict[str, Any], opaque: bool) -> tuple[Any, ...]:
    return tuple(sorted(config.items())) + (("opaque_combined_scale", opaque),)


def _production_config(n: int, k: int, m: int) -> dict[str, Any]:
    configs = get_w8a8_block_fp8_configs(n, k, BLOCK, BLOCK)
    if not configs:
        raise RuntimeError(f"missing production config for N={n}, K={k}")
    return dict(select_w8a8_block_fp8_config(configs, m))


def _uses_scalar_b_scale(config: dict[str, Any]) -> bool:
    return (
        config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= BLOCK
        and BLOCK % config["BLOCK_SIZE_N"] == 0
    )


def _launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
    opaque: bool,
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
        SCALAR_B_SCALE=_uses_scalar_b_scale(config),
        OPAQUE_COMBINED_SCALE=opaque and _uses_scalar_b_scale(config),
        **config,
    )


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
        "num_warps": getattr(metadata, "num_warps", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def _time(
    fn: Callable[[], Any],
    iterations: int,
    repeats: int,
    warmup: int = 3,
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


def _paired_time(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(5):
        baseline()
        candidate()
    torch.accelerator.synchronize()
    baseline_raw = []
    candidate_raw = []

    def once(fn: Callable[[], Any]) -> float:
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) / iterations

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


def _compiler_candidates(
    base: dict[str, Any], include_allow_flush_denorm: bool
) -> list[dict[str, Any]]:
    """One-factor hints plus a few production-geometry combinations.

    The broad gfx1201 searches already covered the useful neighbouring output
    tiles.  Keep this pass on the deployed geometry and only revisit compiler
    decisions that can plausibly move after restoring the 300 W COMPUTE
    profile.  In particular, stage two had not been tested on every selected
    BM128 production point.
    """
    candidates = []

    def add(**updates: Any) -> None:
        candidate = dict(base)
        candidate.update(updates)
        candidates.append(candidate)

    for waves in (0, 1, 2, 3, 4):
        add(waves_per_eu=waves)
    # Triton's AMD matmul lowering explicitly limits kpack to 1 or 2: kpack=2
    # already maps to the largest LDS vector read (ds_read_b128).
    # kpack=1/2 was already covered by both the wave-occupancy sweep and the
    # dedicated BM128 BF16-scale experiment.  Neither produced a verified 3%
    # win, so it is intentionally not repeated here.
    add(sanitize_overflow=False)
    if include_allow_flush_denorm:
        add(allow_flush_denorm=True)

    # Do not reopen the rejected geometry search.  A deeper software pipeline
    # is tested only on the exact production tile, with conservative occupancy
    # hints.  Stage three would require 48 KiB for these K tiles and is outside
    # this low-risk pass.
    if base.get("num_stages", 1) == 1:
        for waves in (0, 1, 2):
            add(num_stages=2, waves_per_eu=waves)
            if include_allow_flush_denorm:
                add(num_stages=2, waves_per_eu=waves, allow_flush_denorm=True)

    unique = {}
    for candidate in candidates:
        unique[tuple(sorted(candidate.items()))] = candidate
    return list(unique.values())


def _bm64_stage2_candidates(base: dict[str, Any]) -> list[dict[str, Any]]:
    """Test the high-occupancy BM64/stage-two RDNA4 cross product.

    This is intentionally a narrow benchmark-only experiment for the large-M
    Qwen 3.6 shapes.  A 64x128 output tile uses four waves and makes the B
    block scale scalar within the CTA; two pipeline stages can then overlap
    the next A/B tile load.  The only compiler choice varied here is whether
    Triton is allowed to use a non-K matrix-instruction dimension of 16.
    """
    return [
        {
            **base,
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 128,
            "num_warps": 4,
            "num_stages": 2,
            "waves_per_eu": 1,
            "matrix_instr_nonkdim": matrix_instr_nonkdim,
        }
        for matrix_instr_nonkdim in (0, 16)
    ]


def _schedule_hint_candidates(base: dict[str, Any]) -> list[dict[str, Any]]:
    """Recheck LLVM scheduling hints after refreshing Triton 0f380657.

    The installed compiler previously contained a stale mix of Python files
    and libtriton.  Keep this benchmark-only phase separate from the ordinary
    low-risk compiler search so an experimental attention scheduler can never
    enter a tuning table accidentally.
    """
    return [
        {**base, "schedule_hint": hint}
        for hint in (
            "attention",
            "memory-bound-attention",
            "attention,memory-bound-attention",
        )
    ]


def _bn64_candidates(base: dict[str, Any]) -> list[dict[str, Any]]:
    """Screen smaller-N exact block-scale tiles on RDNA4.

    The existing gfx1201 search covered BN=128/256. BN=64 halves the FP32
    accumulator footprint and may permit another resident wave, while still
    staying wholly inside one 128-column weight-scale group. Keep this as a
    benchmark-only candidate until it clears the same correctness/3% gate.
    """
    candidates = []

    def add(
        *,
        block_m: int,
        warps: int,
        stages: int,
        waves: int,
        group_m: int,
        matrix_nonk: int,
    ) -> None:
        candidates.append(
            {
                **base,
                "BLOCK_SIZE_M": block_m,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": group_m,
                "num_warps": warps,
                "num_stages": stages,
                "waves_per_eu": waves,
                "matrix_instr_nonkdim": matrix_nonk,
                "kpack": 1,
                "num_ctas": 1,
            }
        )

    for waves in (0, 1, 2):
        for group_m in (8, 32):
            for matrix_nonk in (0, 16):
                add(
                    block_m=64,
                    warps=4,
                    stages=1,
                    waves=waves,
                    group_m=group_m,
                    matrix_nonk=matrix_nonk,
                )
    for matrix_nonk in (0, 16):
        add(
            block_m=64,
            warps=4,
            stages=2,
            waves=1,
            group_m=8,
            matrix_nonk=matrix_nonk,
        )
        add(
            block_m=32,
            warps=4,
            stages=1,
            waves=2,
            group_m=8,
            matrix_nonk=matrix_nonk,
        )
        add(
            block_m=128,
            warps=8,
            stages=1,
            waves=0,
            group_m=8,
            matrix_nonk=matrix_nonk,
        )
    return candidates


def _scheduling_candidates(
    base: dict[str, Any],
    include_opaque_combined_scale: bool,
) -> list[tuple[dict[str, Any], bool]]:
    opaque_values = (
        (False, True)
        if include_opaque_combined_scale and _uses_scalar_b_scale(base)
        else (False,)
    )
    return [
        ({**base, "GROUP_SIZE_M": group}, opaque)
        for group in GROUP_SWEEP
        for opaque in opaque_values
    ]


def _iterations(m: int) -> int:
    if m <= 32:
        return 80
    if m <= 512:
        return 20
    if m <= 2048:
        return 8
    return 3


def _make_fp8(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
    return torch.randint(-8, 9, shape, device="cuda", dtype=torch.int8).to(dtype)


def _full_correctness(
    actual: torch.Tensor,
    expected: torch.Tensor,
    rows_per_chunk: int = 128,
) -> dict[str, Any]:
    """Compare a large GEMM output without materializing a full-size diff."""
    max_abs = 0.0
    abs_sum = 0.0
    elements = 0
    nan_count = 0
    expected_nan_count = 0
    inf_count = 0
    expected_inf_count = 0
    special_mask_equal = True
    inf_sign_equal = True
    allclose = True
    for row in range(0, actual.shape[0], rows_per_chunk):
        actual_chunk = actual[row : row + rows_per_chunk].float()
        expected_chunk = expected[row : row + rows_per_chunk].float()
        actual_nan = actual_chunk.isnan()
        expected_nan = expected_chunk.isnan()
        actual_inf = actual_chunk.isinf()
        expected_inf = expected_chunk.isinf()
        nan_count += int(actual_nan.sum().item())
        expected_nan_count += int(expected_nan.sum().item())
        inf_count += int(actual_inf.sum().item())
        expected_inf_count += int(expected_inf.sum().item())
        special_mask_equal = special_mask_equal and bool(
            torch.equal(actual_nan, expected_nan)
            and torch.equal(actual_inf, expected_inf)
        )
        both_inf = actual_inf & expected_inf
        if both_inf.any():
            inf_sign_equal = inf_sign_equal and bool(
                torch.equal(
                    actual_chunk[both_inf].signbit(),
                    expected_chunk[both_inf].signbit(),
                )
            )
        finite = actual_chunk.isfinite() & expected_chunk.isfinite()
        if finite.any():
            actual_finite = actual_chunk[finite]
            expected_finite = expected_chunk[finite]
            diff = (actual_finite - expected_finite).abs()
            max_abs = max(max_abs, diff.max().item())
            abs_sum += diff.sum().item()
            elements += diff.numel()
            allclose = allclose and bool(
                torch.allclose(
                    actual_finite,
                    expected_finite,
                    rtol=0.03,
                    atol=2e-3,
                )
            )
        # A finite/non-finite mismatch is not represented in ``finite``.
        allclose = allclose and bool(
            torch.equal(actual_chunk.isfinite(), expected_chunk.isfinite())
        )
    return {
        "max_abs": max_abs,
        "mean_abs": abs_sum / max(elements, 1),
        "nan_count": nan_count,
        "expected_nan_count": expected_nan_count,
        "inf_count": inf_count,
        "expected_inf_count": expected_inf_count,
        "special_mask_equal": special_mask_equal,
        "inf_sign_equal": inf_sign_equal,
        "allclose": allclose and special_mask_equal and inf_sign_equal,
    }


def _stress_scale_correctness(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    baseline_output: torch.Tensor,
    candidate_output: torch.Tensor,
) -> dict[str, dict[str, Any]]:
    """Exercise finite extremes and NaN/Inf propagation, then restore scales."""
    saved_a_scale = a_scale.clone()
    saved_b_scale = b_scale.clone()
    results = {}
    try:
        a_values = torch.tensor(
            [0.0, 2.0**-20, 2.0**-10, 0.005, 0.02, 1.0, 16.0],
            dtype=a_scale.dtype,
            device=a_scale.device,
        )
        b_values = torch.tensor(
            [0.0, 2.0**-10, 0.005, 0.02, 1.0, 16.0],
            dtype=b_scale.dtype,
            device=b_scale.device,
        )
        a_index = (
            torch.arange(a_scale.numel(), device=a_scale.device)
            % a_values.numel()
        )
        b_index = (
            torch.arange(b_scale.numel(), device=b_scale.device)
            % b_values.numel()
        )
        a_scale.copy_(a_values[a_index].view_as(a_scale))
        b_scale.copy_(b_values[b_index].view_as(b_scale))
        baseline()
        candidate()
        torch.accelerator.synchronize()
        results["finite_extremes"] = _full_correctness(
            candidate_output, baseline_output
        )

        a_scale.fill_(0.01)
        b_scale.fill_(0.01)
        a_scale[::257, 0] = float("inf")
        a_scale[1::257, 1] = float("nan")
        b_scale[0, 0] = float("inf")
        b_scale[1, 1] = float("nan")
        baseline()
        candidate()
        torch.accelerator.synchronize()
        results["nan_inf"] = _full_correctness(candidate_output, baseline_output)
    finally:
        a_scale.copy_(saved_a_scale)
        b_scale.copy_(saved_b_scale)
    return results


def _screen_point(
    m: int,
    n: int,
    k: int,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    args: argparse.Namespace,
    fp8_dtype: torch.dtype,
) -> dict[str, Any]:
    a = _make_fp8((m, k), fp8_dtype)
    a_scale = torch.empty(
        (m, k // BLOCK), device="cuda", dtype=torch.float32
    ).uniform_(0.005, 0.02)
    baseline_output = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
    candidate_output = torch.empty_like(baseline_output)
    base = _production_config(n, k, m)
    base_opaque = False

    baseline_fn = lambda: _launch(
        a, b, a_scale, b_scale, baseline_output, base, base_opaque
    )
    baseline_compiled = baseline_fn()
    torch.accelerator.synchronize()
    rows = torch.linspace(0, m - 1, min(m, 16), device="cuda").long()
    cols = torch.linspace(0, n - 1, min(n, 32), device="cuda").long()
    baseline_sample = baseline_output.index_select(0, rows).index_select(1, cols)

    candidates: list[tuple[dict[str, Any], bool]] = []
    if args.phase in ("scheduling", "all"):
        candidates.extend(
            _scheduling_candidates(base, args.include_opaque_combined_scale)
        )
    if args.phase in ("compiler", "all"):
        # Compiler candidates keep production launch ordering and arithmetic.
        candidates.extend(
            (config, False)
            for config in _compiler_candidates(
                base, args.include_allow_flush_denorm
            )
        )
    if args.phase == "bm64-stage2":
        candidates.extend(
            (config, False) for config in _bm64_stage2_candidates(base)
        )
    if args.phase == "schedule-hint":
        candidates.extend(
            (config, False) for config in _schedule_hint_candidates(base)
        )
    if args.phase == "bn64":
        candidates.extend((config, False) for config in _bn64_candidates(base))
    if args.phase == "tuned-report":
        config = args.tuned_candidates.get((m, n, k))
        if config is None and args.candidate_anchor_nearest:
            anchors = [
                (anchor_m, candidate)
                for (anchor_m, anchor_n, anchor_k), candidate in (
                    args.tuned_candidates.items()
                )
                if (anchor_n, anchor_k) == (n, k)
            ]
            if anchors:
                _, config = min(anchors, key=lambda row: abs(row[0] - m))
        if config is not None:
            candidates.append((dict(config), False))

    unique = {}
    for config, opaque in candidates:
        unique[_canonical(config, opaque)] = (config, opaque)
    unique.pop(_canonical(base, False), None)

    iterations = args.iterations or _iterations(m)
    baseline_before = _time(
        baseline_fn, iterations, args.screen_repeats, warmup=5
    )
    screened = []
    for config, opaque in unique.values():
        candidate_fn = lambda config=config, opaque=opaque: _launch(
            a,
            b,
            a_scale,
            b_scale,
            candidate_output,
            config,
            opaque,
        )
        entry: dict[str, Any] = {"config": config, "opaque": opaque}
        try:
            compiled = candidate_fn()
            torch.accelerator.synchronize()
            sample = candidate_output.index_select(0, rows).index_select(1, cols)
            diff = (sample.float() - baseline_sample.float()).abs()
            entry["correctness"] = {
                "max_abs": diff.max().item(),
                "mean_abs": diff.mean().item(),
                "nan_count": int(sample.isnan().sum().item()),
                "allclose": bool(
                    torch.allclose(
                        sample.float(), baseline_sample.float(), rtol=0.03, atol=2e-3
                    )
                ),
            }
            if not entry["correctness"]["allclose"]:
                entry["rejected"] = "incorrect"
            else:
                entry["resources"] = _resources(compiled)
                entry["timing"] = _time(
                    candidate_fn,
                    iterations,
                    args.screen_repeats,
                )
        except Exception as exc:  # compile/resource rejection is expected here
            entry["rejected"] = f"{type(exc).__name__}: {exc}"
        screened.append(entry)

    baseline_after = _time(
        baseline_fn, iterations, args.screen_repeats, warmup=1
    )
    baseline_reference_ms = statistics.median(
        [baseline_before["median_ms"], baseline_after["median_ms"]]
    )
    valid = [entry for entry in screened if "timing" in entry]
    best = min(valid, key=lambda entry: entry["timing"]["median_ms"], default=None)

    # Screening is intentionally cheap and therefore noisy.  Verify several
    # leading candidates rather than allowing one lucky screen result to hide
    # the second-best (but repeatable) configuration.
    verification_rows = []
    eligible = sorted(
        (
            entry
            for entry in valid
            if baseline_reference_ms / entry["timing"]["median_ms"]
            >= args.screen_speedup
        ),
        key=lambda entry: entry["timing"]["median_ms"],
    )[: args.verify_top_k]
    for entry in eligible:
        candidate_config = entry["config"]
        candidate_opaque = entry["opaque"]
        candidate_fn = (
            lambda config=candidate_config, opaque=candidate_opaque: _launch(
                a,
                b,
                a_scale,
                b_scale,
                candidate_output,
                config,
                opaque,
            )
        )
        baseline_fn()
        candidate_fn()
        torch.accelerator.synchronize()
        full_correctness = _full_correctness(candidate_output, baseline_output)
        if not full_correctness["allclose"]:
            verification_rows.append(
                {
                    "config": candidate_config,
                    "opaque": candidate_opaque,
                    "resources": entry["resources"],
                    "full_correctness": full_correctness,
                    "accepted": False,
                    "rejected": "full-output correctness",
                }
            )
            continue
        stress_correctness = None
        if args.stress_correctness:
            stress_correctness = _stress_scale_correctness(
                baseline_fn,
                candidate_fn,
                a_scale,
                b_scale,
                baseline_output,
                candidate_output,
            )
            if not all(row["allclose"] for row in stress_correctness.values()):
                verification_rows.append(
                    {
                        "config": candidate_config,
                        "opaque": candidate_opaque,
                        "resources": entry["resources"],
                        "full_correctness": full_correctness,
                        "stress_correctness": stress_correctness,
                        "accepted": False,
                        "rejected": "scale-stress correctness",
                    }
                )
                continue
        paired = _paired_time(
            baseline_fn,
            candidate_fn,
            iterations,
            args.verify_repeats,
        )
        verification_rows.append(
            {
                "config": candidate_config,
                "opaque": candidate_opaque,
                "resources": entry["resources"],
                "full_correctness": full_correctness,
                "stress_correctness": stress_correctness,
                "paired": paired,
                "accepted": paired["speedup"] >= args.min_speedup,
            }
        )

    accepted_rows = [row for row in verification_rows if row["accepted"]]
    selected = max(
        accepted_rows,
        key=lambda row: row["paired"]["speedup"],
        default=None,
    )
    accepted = selected is not None
    verification = (
        selected
        if selected is not None
        else max(
            (row for row in verification_rows if "paired" in row),
            key=lambda row: row["paired"]["speedup"],
            default=None,
        )
    )
    paired_baselines = [
        row["paired"]["baseline_median_ms"]
        for row in verification_rows
        if "paired" in row
    ]
    fallback_baseline_ms = statistics.median(
        [baseline_reference_ms, *paired_baselines]
    )
    if selected is not None:
        baseline_ms = selected["paired"]["baseline_median_ms"]
        chosen_ms = selected["paired"]["candidate_median_ms"]
    else:
        baseline_ms = fallback_baseline_ms
        chosen_ms = fallback_baseline_ms
    flops = 2.0 * m * n * k
    result = {
        "M": m,
        "N": n,
        "K": k,
        "production_config": base,
        "production_resources": _resources(baseline_compiled),
        "baseline_before": baseline_before,
        "baseline_after": baseline_after,
        "baseline_ms": baseline_ms,
        "baseline_tflops": flops / (baseline_ms * 1e9),
        "best_screened": best,
        "verification": verification,
        "verification_rows": verification_rows,
        "accepted": accepted,
        "chosen_ms": chosen_ms,
        "chosen_tflops": flops / (chosen_ms * 1e9),
        "screened": screened if args.keep_all else None,
    }
    print(
        f"M={m} N={n} K={k} baseline={result['baseline_tflops']:.2f} "
        f"chosen={result['chosen_tflops']:.2f} TFLOP/s accepted={accepted} "
        f"speedup={(baseline_ms / chosen_ms):.3f}x"
    )
    return result


def _weighted_summary(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    summaries = []
    for m in sorted({result["M"] for result in results}):
        points = {
            (result["N"], result["K"]): result
            for result in results
            if result["M"] == m
        }
        if set(points) != set(SHAPE_COUNTS):
            continue
        total_flops = sum(
            count * 2.0 * m * n * k
            for (n, k), count in SHAPE_COUNTS.items()
        )
        baseline_seconds = sum(
            SHAPE_COUNTS[shape] * points[shape]["baseline_ms"] / 1000
            for shape in SHAPE_COUNTS
        )
        chosen_seconds = sum(
            SHAPE_COUNTS[shape] * points[shape]["chosen_ms"] / 1000
            for shape in SHAPE_COUNTS
        )
        summaries.append(
            {
                "M": m,
                "baseline_weighted_tflops": total_flops / baseline_seconds / 1e12,
                "chosen_weighted_tflops": total_flops / chosen_seconds / 1e12,
                "speedup": baseline_seconds / chosen_seconds,
                "accepted_points": sum(points[shape]["accepted"] for shape in points),
            }
        )
    return summaries


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--m", nargs="+", type=int, default=[32, 512, 2048, 4096, 4608, 8192]
    )
    parser.add_argument(
        "--shape",
        nargs=2,
        type=int,
        action="append",
        metavar=("N", "K"),
    )
    parser.add_argument(
        "--phase",
        choices=(
            "scheduling",
            "compiler",
            "bm64-stage2",
            "schedule-hint",
            "bn64",
            "tuned-report",
            "all",
        ),
        default="all",
    )
    parser.add_argument(
        "--candidate-report",
        type=Path,
        action="append",
        help=(
            "benchmark_w8a8_block_fp8.py report containing isolated tuning "
            "winners; used only with --phase tuned-report"
        ),
    )
    parser.add_argument(
        "--candidate-anchor-nearest",
        action="store_true",
        help=(
            "diagnostic: apply the nearest report winner to requested M values "
            "that are not explicitly present in the report"
        ),
    )
    parser.add_argument("--screen-repeats", type=int, default=3)
    parser.add_argument("--verify-repeats", type=int, default=7)
    parser.add_argument(
        "--iterations",
        type=int,
        help="kernel launches per timing sample (defaults to an M-based value)",
    )
    parser.add_argument("--verify-top-k", type=int, default=3)
    parser.add_argument("--screen-speedup", type=float, default=1.02)
    parser.add_argument("--min-speedup", type=float, default=1.03)
    parser.add_argument("--keep-all", action="store_true")
    parser.add_argument("--stress-correctness", action="store_true")
    parser.add_argument(
        "--include-allow-flush-denorm",
        action="store_true",
        help="diagnostic only; excluded by default because it changes FP semantics",
    )
    parser.add_argument(
        "--include-opaque-combined-scale",
        action="store_true",
        help="diagnostic only; the prior scalar-scale sweep rejected this path",
    )
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument(
        "--weight-scale-dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="checkpoint weight scales are BF16; FP32 is diagnostic only",
    )
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()
    if args.iterations is not None and args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.phase == "tuned-report" and not args.candidate_report:
        parser.error("--phase tuned-report requires --candidate-report")
    args.tuned_candidates = {}
    for report_path in args.candidate_report or ():
        rows = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            parser.error(f"candidate report must contain a list: {report_path}")
        for row in rows:
            key = (int(row["M"]), int(row["N"]), int(row["K"]))
            args.tuned_candidates[key] = dict(row["config"])

    torch.cuda.set_device(args.device_index)
    props = torch.cuda.get_device_properties(args.device_index)
    if "gfx1201" not in getattr(props, "gcnArchName", ""):
        raise RuntimeError(f"requires gfx1201, got {props.gcnArchName}")
    fp8_dtype = current_platform.fp8_dtype()
    if fp8_dtype != torch.float8_e4m3fn:
        raise RuntimeError(f"validated Qwen checkpoint requires E4M3FN, got {fp8_dtype}")
    weight_scale_dtype = {
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[args.weight_scale_dtype]

    shapes = (
        [tuple(shape) for shape in args.shape]
        if args.shape
        else list(SHAPE_COUNTS)
    )
    torch.manual_seed(args.seed)
    results = []
    for n, k in shapes:
        b = _make_fp8((n, k), fp8_dtype)
        b_scale = torch.empty(
            (n // BLOCK, k // BLOCK), device="cuda", dtype=torch.float32
        ).uniform_(0.005, 0.02)
        b_scale = b_scale.to(weight_scale_dtype)
        for m in sorted(set(args.m)):
            results.append(
                _screen_point(m, n, k, b, b_scale, args, fp8_dtype)
            )
        del b, b_scale
        torch.cuda.empty_cache()

    summary = _weighted_summary(results)
    for row in summary:
        print(
            f"weighted M={row['M']}: {row['baseline_weighted_tflops']:.2f} -> "
            f"{row['chosen_weighted_tflops']:.2f} TFLOP/s "
            f"({row['speedup']:.3f}x, accepted points={row['accepted_points']})"
        )
    report_args = dict(vars(args))
    # pathlib values are not JSON serializable.
    report_args["json_output"] = (
        str(args.json_output) if args.json_output else None
    )
    report_args["candidate_report"] = [
        str(path) for path in args.candidate_report or ()
    ]
    report_args["tuned_candidates"] = {
        ",".join(str(value) for value in key): config
        for key, config in args.tuned_candidates.items()
    }
    report = {"args": report_args, "results": results, "weighted": summary}
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
