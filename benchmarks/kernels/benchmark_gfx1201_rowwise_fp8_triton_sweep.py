#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Tune fused per-token/per-channel FP8 GEMM geometry on gfx1201.

This screens the existing generic ``scaled_mm_kernel`` with a preallocated
BF16 output.  The arithmetic contract matches compressed-tensors FP8_DYNAMIC:
one activation scale per token and one static scale per output channel.  No
model name or checkpoint-specific metadata participates in selection.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

from vllm.model_executor.layers.quantization.compressed_tensors.triton_scaled_mm import (
    scaled_mm_kernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def _launch(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    m, k = a.shape
    n = b.shape[1]
    grid = lambda meta: (
        triton.cdiv(m, meta["BLOCK_SIZE_M"])
        * triton.cdiv(n, meta["BLOCK_SIZE_N"]),
    )
    return scaled_mm_kernel[grid](
        a,
        b,
        a_scale,
        b_scale,
        output,
        None,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        output.stride(0),
        output.stride(1),
        tl.float32,
        BLOCK_SIZE_SCALE_A=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_SCALE_B=config["BLOCK_SIZE_N"],
        **config,
    )


def _resources(compiled: Any) -> dict[str, Any]:
    asm = compiled.asm.get("amdgcn", "")
    find = lambda pattern: (
        int(match.group(1)) if (match := re.search(pattern, asm)) else None
    )
    return {
        "vgpr": find(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": find(r"\.amdhsa_next_free_sgpr (\d+)"),
        "lds": find(r"\.amdhsa_group_segment_fixed_size (\d+)"),
        "wmma": len(re.findall(r"\bv_wmma_", asm)),
    }


def _once(fn: Callable[[], Any], iterations: int) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def _samples(
    fn: Callable[[], Any], *, warmup: int, iterations: int, repeats: int
) -> list[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    return [_once(fn, iterations) for _ in range(repeats)]


def _paired(
    baseline: Callable[[], Any],
    candidate: Callable[[], Any],
    *,
    iterations: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(7):
        baseline()
        candidate()
    torch.cuda.synchronize()
    baseline_raw = []
    candidate_raw = []
    for repeat in range(repeats):
        if repeat % 2:
            candidate_raw.append(_once(candidate, iterations))
            baseline_raw.append(_once(baseline, iterations))
        else:
            baseline_raw.append(_once(baseline, iterations))
            candidate_raw.append(_once(candidate, iterations))
    baseline_ms = statistics.median(baseline_raw)
    candidate_ms = statistics.median(candidate_raw)
    return {
        "baseline_raw_ms": baseline_raw,
        "candidate_raw_ms": candidate_raw,
        "baseline_ms": baseline_ms,
        "candidate_ms": candidate_ms,
        "speedup": baseline_ms / candidate_ms,
    }


def _configs() -> list[dict[str, Any]]:
    configs = []
    for bm, bn, bk, warps, stages, waves, nonk in itertools.product(
        (16, 32, 64, 128),
        (32, 64, 128, 256),
        (64, 128, 256),
        (4, 8),
        (1,),
        (0, 1, 2),
        (0, 16),
    ):
        # Keep the first search bounded to plausible wave/tile combinations.
        if bm * bn > 16384 or bm * bn < 1024:
            continue
        if warps == 8 and bm * bn < 4096:
            continue
        if warps == 4 and bm * bn > 16384:
            continue
        configs.append(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "num_warps": warps,
                "num_stages": stages,
                "waves_per_eu": waves,
                "matrix_instr_nonkdim": nonk,
                "kpack": 1,
                "num_ctas": 1,
            }
        )
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=4608)
    parser.add_argument("--n", type=int, default=21504)
    parser.add_argument("--k", type=int, default=5376)
    parser.add_argument("--screen-iterations", type=int, default=2)
    parser.add_argument("--screen-repeats", type=int, default=5)
    parser.add_argument("--verify-iterations", type=int, default=3)
    parser.add_argument("--verify-repeats", type=int, default=21)
    parser.add_argument("--verify-top-k", type=int, default=5)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    args = parser.parse_args()

    torch.cuda.set_device(args.device_index)
    arch = torch.cuda.get_device_properties(args.device_index).gcnArchName
    if "gfx1201" not in arch:
        raise RuntimeError(f"requires gfx1201, got {arch!r}")
    fp8 = current_platform.fp8_dtype()
    a = torch.randint(-8, 9, (args.m, args.k), device="cuda", dtype=torch.int8).to(fp8)
    b = torch.randint(-8, 9, (args.n, args.k), device="cuda", dtype=torch.int8).to(fp8).t()
    a_scale = torch.empty((args.m, 1), device="cuda").uniform_(0.005, 0.02)
    b_scale = torch.empty((args.n, 1), device="cuda").uniform_(0.005, 0.02)
    one = torch.ones(1, device="cuda")
    reference = (
        torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.float32)
        * a_scale
        * b_scale.t()
    ).bfloat16()
    output = torch.empty_like(reference)

    next_power_of_2_m = max(32, triton.next_power_of_2(args.m))
    if next_power_of_2_m <= 32:
        tile = (64, 64, 256) if args.n < 8192 else (64, 128, 256)
    elif next_power_of_2_m <= 64:
        tile = (64, 64, 256)
    elif next_power_of_2_m <= 128:
        tile = (64, 128, 128)
    else:
        tile = (128, 128, 128)
    baseline_config = {
        "BLOCK_SIZE_M": tile[0],
        "BLOCK_SIZE_N": tile[1],
        "BLOCK_SIZE_K": tile[2],
        "num_warps": 4,
        "num_stages": 2,
        "waves_per_eu": 0,
        "matrix_instr_nonkdim": 0,
        "kpack": 1,
        "num_ctas": 1,
    }
    baseline = lambda: _launch(a, b, a_scale, b_scale, output, baseline_config)
    baseline_compiled = baseline()
    torch.cuda.synchronize()
    candidates = []
    for index, config in enumerate(_configs()):
        candidate_output = torch.empty_like(output)
        candidate = lambda config=config, candidate_output=candidate_output: _launch(
            a, b, a_scale, b_scale, candidate_output, config
        )
        row: dict[str, Any] = {"config": config}
        try:
            compiled = candidate()
            torch.cuda.synchronize()
            diff = (candidate_output.float() - reference.float()).abs()
            row["correctness"] = {
                "allclose": bool(
                    torch.allclose(candidate_output.float(), reference.float(), rtol=0.02, atol=2e-4)
                ),
                "max_abs": diff.max().item(),
                "mean_abs": diff.mean().item(),
            }
            if not row["correctness"]["allclose"]:
                row["rejected"] = "correctness"
            else:
                row["resources"] = _resources(compiled)
                raw = _samples(
                    candidate,
                    warmup=3,
                    iterations=args.screen_iterations,
                    repeats=args.screen_repeats,
                )
                row["screen_raw_ms"] = raw
                row["screen_ms"] = statistics.median(raw)
        except Exception as exc:
            row["rejected"] = f"{type(exc).__name__}: {exc}"
        candidates.append(row)
        if (index + 1) % 20 == 0:
            valid = [entry for entry in candidates if "screen_ms" in entry]
            best_ms = min((entry["screen_ms"] for entry in valid), default=math.inf)
            print(f"screened {index + 1}/{len(_configs())}, best={best_ms:.4f} ms", flush=True)

    valid = sorted(
        (row for row in candidates if "screen_ms" in row),
        key=lambda row: row["screen_ms"],
    )
    verification = []
    for row in valid[: args.verify_top_k]:
        candidate_output = torch.empty_like(output)
        config = row["config"]
        candidate = lambda: _launch(a, b, a_scale, b_scale, candidate_output, config)
        paired = _paired(
            baseline,
            candidate,
            iterations=args.verify_iterations,
            repeats=args.verify_repeats,
        )
        verification.append({"config": config, "resources": row["resources"], **paired})

    flops = 2.0 * args.m * args.n * args.k
    for row in verification:
        row["baseline_tflops"] = flops / (row["baseline_ms"] * 1e9)
        row["candidate_tflops"] = flops / (row["candidate_ms"] * 1e9)
    result = {
        "arch": arch,
        "M": args.m,
        "N": args.n,
        "K": args.k,
        "baseline_config": baseline_config,
        "baseline_resources": _resources(baseline_compiled),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "verification": verification,
    }
    print(json.dumps({**result, "candidates": None}, indent=2))
    if args.json_output:
        args.json_output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
