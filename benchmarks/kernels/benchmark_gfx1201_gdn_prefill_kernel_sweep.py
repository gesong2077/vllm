#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sweep undecorated Triton kernels in the Qwen TP2 GDN prefill path.

The production entry points are wrapped as ``Heuristics(Autotuner(JITFunction))``.
Calling them with extra meta-parameters does not reliably force a candidate:
the autotuner can still replace it.  This benchmark deliberately unwraps exactly
two ``.fn`` levels and launches the underlying ``JITFunction`` directly.

The benchmark does not modify production tuning tables or dispatch.  It covers
the Qwen3.x-27B TP2 shapes H=24, Hg=8, K=V=128, BT=64, variable-length metadata,
and defaults to T=4608/8192.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.fla.ops.chunk_scaled_dot_kkt import (
    chunk_scaled_dot_kkt_fwd,
    chunk_scaled_dot_kkt_fwd_kernel,
)
from vllm.model_executor.layers.fla.ops.index import prepare_chunk_indices
from vllm.model_executor.layers.fla.ops.solve_tril import (
    FLA_TRIL_PRECISION,
    merge_16x16_to_64x64_inverse_kernel,
    solve_tril,
)
from vllm.model_executor.layers.fla.ops.utils import FLA_CHUNK_SIZE
from vllm.model_executor.layers.fla.ops.wy_fast import (
    recompute_w_u_fwd,
    recompute_w_u_fwd_kernel,
)
from vllm.platforms import current_platform

BATCH = 1
H = 24
HG = 8
K = 128
V = 128
BT = 64


def _undecorated_jit(kernel: Any, name: str) -> Any:
    """Return JITFunction from Heuristics(Autotuner(JITFunction))."""
    if type(kernel).__name__ != "Heuristics":
        raise TypeError(f"{name}: expected Heuristics, got {type(kernel).__name__}")
    autotuner = kernel.fn
    if type(autotuner).__name__ != "Autotuner":
        raise TypeError(
            f"{name}: expected inner Autotuner, got {type(autotuner).__name__}"
        )
    jit = autotuner.fn
    if type(jit).__name__ != "JITFunction":
        raise TypeError(f"{name}: expected JITFunction, got {type(jit).__name__}")
    return jit


DOT_JIT = _undecorated_jit(chunk_scaled_dot_kkt_fwd_kernel, "scaled_dot_kkt")
WU_JIT = _undecorated_jit(recompute_w_u_fwd_kernel, "recompute_w_u")
SOLVE_JIT = _undecorated_jit(
    merge_16x16_to_64x64_inverse_kernel, "solve_tril_bt64"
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
        "triton_shared_bytes": getattr(metadata, "shared", None),
        "num_warps": getattr(metadata, "num_warps", None),
        "num_stages": getattr(metadata, "num_stages", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
    }


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _time_ms(
    fn: Callable[[], Any], warmup: int, iterations: int, repeats: int
) -> dict[str, Any]:
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()

    raw_ms: list[float] = []
    for _ in range(repeats):
        start = torch.Event(enable_timing=True)
        end = torch.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            fn()
        end.record()
        end.synchronize()
        raw_ms.append(start.elapsed_time(end) / iterations)
    return {
        "median_ms": statistics.median(raw_ms),
        "p95_ms": _percentile(raw_ms, 0.95),
        "raw_ms": raw_ms,
    }


@torch.no_grad()
def _tensor_error(
    candidate: torch.Tensor, reference: torch.Tensor, chunk_tokens: int = 256
) -> dict[str, float | int]:
    max_abs = 0.0
    sum_abs = 0.0
    ref_sum_abs = 0.0
    elements = 0
    nan_count = 0
    inf_count = 0
    for start in range(0, reference.shape[1], chunk_tokens):
        end = min(start + chunk_tokens, reference.shape[1])
        cand = candidate[:, start:end].float()
        ref = reference[:, start:end].float()
        diff = (cand - ref).abs()
        max_abs = max(max_abs, diff.max().item())
        sum_abs += diff.sum().item()
        ref_sum_abs += ref.abs().sum().item()
        elements += diff.numel()
        nan_count += torch.isnan(cand).sum().item()
        inf_count += torch.isinf(cand).sum().item()
    return {
        "max_abs": max_abs,
        "mean_abs": sum_abs / elements,
        "relative_l1": sum_abs / max(ref_sum_abs, 1.0e-30),
        "nan_count": nan_count,
        "inf_count": inf_count,
    }


def _make_inputs(tokens: int) -> dict[str, torch.Tensor]:
    device = "cuda"
    k = torch.empty(
        (BATCH, tokens, HG, K), device=device, dtype=torch.bfloat16
    ).normal_(mean=0.0, std=0.05)
    v = torch.empty(
        (BATCH, tokens, H, V), device=device, dtype=torch.bfloat16
    ).normal_(mean=0.0, std=0.05)
    beta = torch.empty(
        (BATCH, tokens, H), device=device, dtype=torch.float32
    ).uniform_(0.25, 0.75)

    # A small negative chunk-local cumulative gate resembles the production
    # log-sigmoid cumsum while avoiding underflow in synthetic long sequences.
    gate_position = torch.arange(tokens, device=device, dtype=torch.float32) % BT
    g = (-0.01 * gate_position)[None, :, None].expand(BATCH, tokens, H).contiguous()
    cu_seqlens = torch.tensor([0, tokens], device=device, dtype=torch.int32)
    chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    return {
        "k": k,
        "v": v,
        "beta": beta,
        "g": g,
        "cu_seqlens": cu_seqlens,
        "chunk_indices": chunk_indices,
    }


def _launch_dot(
    inputs: dict[str, torch.Tensor],
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    tokens = inputs["k"].shape[1]
    nt = len(inputs["chunk_indices"])
    return DOT_JIT[(nt, BATCH * H)](
        k=inputs["k"],
        beta=inputs["beta"],
        g=inputs["g"],
        A=output,
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        T=tokens,
        H=H,
        Hg=HG,
        K=K,
        BT=BT,
        BK=config["BK"],
        IS_VARLEN=True,
        USE_G=True,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )


def _launch_solve(
    inputs: dict[str, torch.Tensor],
    a_dot: torch.Tensor,
    output: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    tokens = inputs["k"].shape[1]
    nt = len(inputs["chunk_indices"])
    # gfx1201 has no TMA tensor descriptors.  Explicitly supply the heuristic
    # value because this launch bypasses both Heuristics and Autotuner.
    return SOLVE_JIT[(nt, BATCH * H)](
        A=a_dot,
        Ai=output,
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        T=tokens,
        H=H,
        BT=BT,
        USE_TMA=False,
        IS_VARLEN=True,
        DOT_PRECISION=config["precision"],
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )


def _launch_wu(
    inputs: dict[str, torch.Tensor],
    a_solved: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    config: dict[str, Any],
) -> Any:
    tokens = inputs["k"].shape[1]
    nt = len(inputs["chunk_indices"])
    return WU_JIT[(nt, BATCH * H)](
        k=inputs["k"],
        v=inputs["v"],
        beta=inputs["beta"],
        w=w,
        u=u,
        A=a_solved,
        g=inputs["g"],
        cu_seqlens=inputs["cu_seqlens"],
        chunk_indices=inputs["chunk_indices"],
        T=tokens,
        H=H,
        Hg=HG,
        K=K,
        V=V,
        BT=BT,
        BK=config["BK"],
        BV=config["BV"],
        IS_VARLEN=True,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )


def _dot_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {"BK": bk, "num_warps": warps, "num_stages": stages}
        for bk, warps, stages in itertools.product(
            args.dot_bks, args.dot_warps, args.dot_stages
        )
    ]


def _solve_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {"precision": precision, "num_warps": warps, "num_stages": stages}
        for precision, warps, stages in itertools.product(
            args.solve_precisions, args.solve_warps, args.solve_stages
        )
    ]


def _wu_configs(args: argparse.Namespace) -> list[dict[str, Any]]:
    return [
        {
            "BK": bk,
            "BV": bv,
            "num_warps": warps,
            "num_stages": stages,
        }
        for bk, bv, warps, stages in itertools.product(
            args.wu_bks, args.wu_bvs, args.wu_warps, args.wu_stages
        )
    ]


def _sweep_dot(
    inputs: dict[str, torch.Tensor],
    reference: torch.Tensor,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    output = torch.empty_like(reference)
    results = []
    for config in _dot_configs(args):
        result: dict[str, Any] = {"config": config}
        try:
            compiled = _launch_dot(inputs, output, config)
            torch.accelerator.synchronize()
            result["resources"] = _resources(compiled)
            result["error"] = _tensor_error(output, reference)
            result["timing"] = _time_ms(
                lambda config=config: _launch_dot(inputs, output, config),
                args.warmup,
                args.iterations,
                args.repeats,
            )
        except Exception as exc:  # compilation/resource errors are results
            result["error_message"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
    return results


def _sweep_solve(
    inputs: dict[str, torch.Tensor],
    a_dot: torch.Tensor,
    reference: torch.Tensor,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    # The solve kernel writes the lower-triangular inverse only; production
    # starts from zeros so the unused upper triangle has defined semantics.
    output = torch.zeros_like(reference)
    results = []
    for config in _solve_configs(args):
        result: dict[str, Any] = {"config": config}
        try:
            compiled = _launch_solve(inputs, a_dot, output, config)
            torch.accelerator.synchronize()
            result["resources"] = _resources(compiled)
            result["error"] = _tensor_error(output, reference)
            result["timing"] = _time_ms(
                lambda config=config: _launch_solve(
                    inputs, a_dot, output, config
                ),
                args.warmup,
                args.iterations,
                args.repeats,
            )
        except Exception as exc:
            result["error_message"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
    return results


def _sweep_wu(
    inputs: dict[str, torch.Tensor],
    a_solved: torch.Tensor,
    reference_w: torch.Tensor,
    reference_u: torch.Tensor,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    w = torch.empty_like(reference_w)
    u = torch.empty_like(reference_u)
    results = []
    for config in _wu_configs(args):
        result: dict[str, Any] = {"config": config}
        try:
            compiled = _launch_wu(inputs, a_solved, w, u, config)
            torch.accelerator.synchronize()
            result["resources"] = _resources(compiled)
            result["error"] = {
                "w": _tensor_error(w, reference_w),
                "u": _tensor_error(u, reference_u),
            }
            result["timing"] = _time_ms(
                lambda config=config: _launch_wu(
                    inputs, a_solved, w, u, config
                ),
                args.warmup,
                args.iterations,
                args.repeats,
            )
        except Exception as exc:
            result["error_message"] = f"{type(exc).__name__}: {exc}"
        results.append(result)
    return results


def _public_baselines(
    inputs: dict[str, torch.Tensor],
    a_dot: torch.Tensor,
    a_solved: torch.Tensor,
    args: argparse.Namespace,
) -> dict[str, Any]:
    baselines = {}
    if "dot" in args.ops:
        baselines["dot"] = _time_ms(
            lambda: chunk_scaled_dot_kkt_fwd(
                k=inputs["k"],
                beta=inputs["beta"],
                g=inputs["g"],
                cu_seqlens=inputs["cu_seqlens"],
                chunk_indices=inputs["chunk_indices"],
                chunk_size=BT,
                output_dtype=torch.float32,
            ),
            args.warmup,
            args.iterations,
            args.repeats,
        )
    if "solve" in args.ops:
        baselines["solve"] = _time_ms(
            lambda: solve_tril(
                A=a_dot,
                cu_seqlens=inputs["cu_seqlens"],
                chunk_indices=inputs["chunk_indices"],
                output_dtype=torch.bfloat16,
            ),
            args.warmup,
            args.iterations,
            args.repeats,
        )
    if "wu" in args.ops:
        baselines["wu"] = _time_ms(
            lambda: recompute_w_u_fwd(
                k=inputs["k"],
                v=inputs["v"],
                beta=inputs["beta"],
                g_cumsum=inputs["g"],
                A=a_solved,
                cu_seqlens=inputs["cu_seqlens"],
                chunk_indices=inputs["chunk_indices"],
            ),
            args.warmup,
            args.iterations,
            args.repeats,
        )
    return baselines


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not current_platform.is_rocm():
        raise RuntimeError("this benchmark requires ROCm")
    if not current_platform.get_device_name().endswith("R9700"):
        raise RuntimeError("this benchmark is specialized for Radeon R9700")
    if FLA_CHUNK_SIZE != BT:
        raise RuntimeError(f"expected FLA_CHUNK_SIZE={BT}, got {FLA_CHUNK_SIZE}")

    torch.manual_seed(args.seed)
    report: dict[str, Any] = {
        "metadata": {
            "device": current_platform.get_device_name(),
            "shape": {"B": BATCH, "H": H, "Hg": HG, "K": K, "V": V, "BT": BT},
            "tokens": args.tokens,
            "ops": args.ops,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
            "launch_path": "decorated_kernel.fn.fn (direct JITFunction)",
            "production_solve_precision": FLA_TRIL_PRECISION,
            "candidate_timing_scope": "preallocated output, kernel only",
            "public_baseline_scope": "public helper including cached allocation",
        },
        "results": [],
    }

    for tokens in args.tokens:
        inputs = _make_inputs(tokens)
        # Public helpers produce independent numerical references and the two
        # downstream dependencies.  Candidate timings never call these helpers.
        a_dot = chunk_scaled_dot_kkt_fwd(
            k=inputs["k"],
            beta=inputs["beta"],
            g=inputs["g"],
            cu_seqlens=inputs["cu_seqlens"],
            chunk_indices=inputs["chunk_indices"],
            chunk_size=BT,
            output_dtype=torch.float32,
        )
        a_solved = solve_tril(
            A=a_dot,
            cu_seqlens=inputs["cu_seqlens"],
            chunk_indices=inputs["chunk_indices"],
            output_dtype=torch.bfloat16,
        )
        reference_w, reference_u = recompute_w_u_fwd(
            k=inputs["k"],
            v=inputs["v"],
            beta=inputs["beta"],
            g_cumsum=inputs["g"],
            A=a_solved,
            cu_seqlens=inputs["cu_seqlens"],
            chunk_indices=inputs["chunk_indices"],
        )
        torch.accelerator.synchronize()

        token_result: dict[str, Any] = {"tokens": tokens}
        if not args.skip_public_baseline:
            token_result["public_baseline"] = _public_baselines(
                inputs, a_dot, a_solved, args
            )
        if "dot" in args.ops:
            token_result["dot"] = _sweep_dot(inputs, a_dot, args)
        if "solve" in args.ops:
            token_result["solve"] = _sweep_solve(
                inputs, a_dot, a_solved, args
            )
        if "wu" in args.ops:
            token_result["wu"] = _sweep_wu(
                inputs, a_solved, reference_w, reference_u, args
            )
        report["results"].append(token_result)

        del inputs, a_dot, a_solved, reference_w, reference_u
        torch.accelerator.empty_cache()

    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _positive_ints(
    values: list[int], option: str, parser: argparse.ArgumentParser
) -> None:
    if not values or any(value <= 0 for value in values):
        parser.error(f"{option} requires positive integers")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, nargs="+", default=[4608, 8192])
    parser.add_argument(
        "--ops",
        nargs="+",
        choices=("dot", "solve", "wu"),
        default=["dot", "solve", "wu"],
    )
    parser.add_argument("--dot-bks", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--dot-warps", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--dot-stages", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--solve-warps", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--solve-stages", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument(
        "--solve-precisions",
        nargs="+",
        choices=("ieee", "tf32"),
        default=["ieee", "tf32"],
    )
    parser.add_argument("--wu-bks", type=int, nargs="+", default=[64])
    parser.add_argument("--wu-bvs", type=int, nargs="+", default=[64])
    parser.add_argument("--wu-warps", type=int, nargs="+", default=[2, 4, 8])
    parser.add_argument("--wu-stages", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-public-baseline", action="store_true")
    parser.add_argument("--json-output", type=Path)
    parser.add_argument(
        "--list-configs",
        action="store_true",
        help="print the explicit candidate grids and exit without using the GPU",
    )
    args = parser.parse_args()

    for values, option in (
        (args.tokens, "--tokens"),
        (args.dot_bks, "--dot-bks"),
        (args.dot_warps, "--dot-warps"),
        (args.dot_stages, "--dot-stages"),
        (args.solve_warps, "--solve-warps"),
        (args.solve_stages, "--solve-stages"),
        (args.wu_bks, "--wu-bks"),
        (args.wu_bvs, "--wu-bvs"),
        (args.wu_warps, "--wu-warps"),
        (args.wu_stages, "--wu-stages"),
    ):
        _positive_ints(values, option, parser)
    if args.warmup < 0 or args.iterations <= 0 or args.repeats <= 0:
        parser.error("warmup must be non-negative; iterations/repeats must be positive")
    if any(bk not in (32, 64, 128) for bk in args.dot_bks + args.wu_bks):
        parser.error("BK candidates must be 32, 64, or 128")
    if any(bv not in (32, 64, 128) for bv in args.wu_bvs):
        parser.error("BV candidates must be 32, 64, or 128")
    if any(warp not in (1, 2, 4, 8) for warp in args.solve_warps):
        parser.error("solve warp candidates must be 1, 2, 4, or 8")
    if any(
        warp not in (2, 4, 8) for warp in args.dot_warps + args.wu_warps
    ):
        parser.error("dot/wu warp candidates must be 2, 4, or 8")
    return args


def main() -> None:
    args = parse_args()
    if args.list_configs:
        print(
            json.dumps(
                {
                    "dot": _dot_configs(args),
                    "solve": _solve_configs(args),
                    "wu": _wu_configs(args),
                },
                indent=2,
            )
        )
        return
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
