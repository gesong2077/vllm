# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from sglang quantization/tuning_block_wise_kernel.py

import argparse
import json
import multiprocessing as mp
import os
import re
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from triton.compiler.errors import CompilationError

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    _parse_w8a8_block_fp8_config_map,
    _w8a8_triton_block_scaled_mm,
    select_w8a8_block_fp8_config,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.platform_utils import get_device_name_as_file_name

mp.set_start_method("spawn", force=True)

assert current_platform.is_cuda() or current_platform.is_rocm(), (
    "Only support tune w8a8 block fp8 kernel on CUDA/ROCm device."
)

DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "half": torch.half,
    "bfloat16": torch.bfloat16,
}

QWEN3_X_27B_TP2_SHAPES = [
    (17408, 5120),  # MLP gate_up projection
    (5120, 8704),  # MLP down projection
    (8192, 5120),  # GDN qkvz projection
    (7168, 5120),  # full-attention qkv+gate projection
    (5120, 3072),  # full-attention output projection
]


def w8a8_block_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: list[int],
    config: dict[str, Any],
    output_dtype: torch.dtype = torch.float16,
    return_compiled_kernel: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, Any]:
    """This function performs matrix multiplication with
    block-wise quantization.

    It takes two input tensors `A` and `B` with scales `As` and `Bs`.
    The output is returned in the specified `output_dtype`.

    Args:
        A: The input tensor, e.g., activation.
        B: The input tensor, e.g., weight.
        As: The per-token-group quantization scale for `A`.
        Bs: The per-block quantization scale for `B`.
        block_size: The block size for per-block quantization.
                    It should be 2-dim, e.g., [128, 128].
        output_dtype: The dtype of the returned tensor.

    Returns:
        torch.Tensor: The result of matmul.
    """
    assert len(block_size) == 2
    block_n, block_k = block_size[0], block_size[1]

    assert A.shape[-1] == B.shape[-1]
    assert A.shape[:-1] == As.shape[:-1] and A.is_contiguous()
    assert triton.cdiv(A.shape[-1], block_k) == As.shape[-1]
    M = A.numel() // A.shape[-1]

    assert B.ndim == 2 and B.is_contiguous() and Bs.ndim == 2
    N, K = B.shape
    assert triton.cdiv(N, block_n) == Bs.shape[0]
    assert triton.cdiv(K, block_k) == Bs.shape[1]

    C_shape = A.shape[:-1] + (N,)
    C = A.new_empty(C_shape, dtype=output_dtype)

    def grid(META):
        return (
            triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
        )

    if A.dtype == torch.float8_e4m3fn:
        kernel = _w8a8_triton_block_scaled_mm
    else:
        raise RuntimeError("Currently, only support tune w8a8 block fp8 kernel.")

    is_r9700 = current_platform.get_device_name().endswith("R9700")
    use_scalar_b_scale = (
        is_r9700
        and os.getenv(
            "VLLM_ROCM_GFX1201_BLOCK_FP8_SCALAR_B_SCALE", "True"
        ).lower()
        in ("true", "1")
        and config["BLOCK_SIZE_M"] <= 64
        and config["BLOCK_SIZE_N"] <= block_n
        and block_n % config["BLOCK_SIZE_N"] == 0
    )

    compiled_kernel = kernel[grid](
        A,
        B,
        C,
        As,
        Bs,
        M,
        N,
        K,
        block_n,
        block_k,
        A.stride(-2),
        A.stride(-1),
        B.stride(1),
        B.stride(0),
        C.stride(-2),
        C.stride(-1),
        As.stride(-2),
        As.stride(-1),
        Bs.stride(1),
        Bs.stride(0),
        EVEN_M=M % config["BLOCK_SIZE_M"] == 0,
        EVEN_N=N % config["BLOCK_SIZE_N"] == 0,
        EVEN_K=K % config["BLOCK_SIZE_K"] == 0,
        CONTIGUOUS_FAST_PATH=is_r9700,
        SCALAR_B_SCALE=use_scalar_b_scale,
        OPAQUE_COMBINED_SCALE=False,
        **config,
    )

    if return_compiled_kernel:
        return C, compiled_kernel
    return C


def get_compiled_kernel_resources(compiled_kernel: Any) -> dict[str, Any]:
    """Extract the launch metadata and AMD register counts for reporting."""
    metadata = compiled_kernel.metadata
    asm = compiled_kernel.asm.get("amdgcn", "")

    def find_int(pattern: str) -> int | None:
        match = re.search(pattern, asm)
        return int(match.group(1)) if match else None

    return {
        "vgpr": find_int(r"\.amdhsa_next_free_vgpr (\d+)"),
        "sgpr": find_int(r"\.amdhsa_next_free_sgpr (\d+)"),
        "group_segment_bytes": find_int(
            r"\.amdhsa_group_segment_fixed_size (\d+)"
        ),
        "triton_shared_bytes": getattr(metadata, "shared", None),
        "num_warps": getattr(metadata, "num_warps", None),
        "num_stages": getattr(metadata, "num_stages", None),
        "waves_per_eu": getattr(metadata, "waves_per_eu", None),
        "matrix_instr_nonkdim": getattr(metadata, "matrix_instr_nonkdim", None),
        "kpack": getattr(metadata, "kpack", None),
        "num_ctas": getattr(metadata, "num_ctas", None),
        "wmma_instructions": len(re.findall(r"\bv_wmma_", asm)),
    }


def get_configs_compute_bound():
    configs = []
    for num_stages in [2, 3, 4, 5]:
        for block_m in [16, 32, 64, 128, 256]:
            for block_k in [64, 128]:
                for block_n in [32, 64, 128, 256]:
                    for num_warps in [4, 8]:
                        for group_size in [1, 16, 32, 64]:
                            configs.append(
                                {
                                    "BLOCK_SIZE_M": block_m,
                                    "BLOCK_SIZE_N": block_n,
                                    "BLOCK_SIZE_K": block_k,
                                    "GROUP_SIZE_M": group_size,
                                    "num_warps": num_warps,
                                    "num_stages": num_stages,
                                }
                            )
    return configs


def get_configs_rdna4_quick():
    """Compact search space for 128x128 block-FP8 on RDNA4.

    RDNA4 WMMA requires at least 16 rows.  Including that tile is important
    for decode, where the generic 64-row tile repeats a single activation row
    64 times.  The reduced space is also small enough to tune during local
    bring-up instead of spending hours on the generic CUDA-oriented sweep.
    """
    configs = []
    for num_stages in [1, 2]:
        for block_m in [16, 32, 64, 128]:
            for block_n in [128, 256]:
                for num_warps in [4, 8]:
                    for group_size in [1, 8, 32]:
                        configs.append(
                            {
                                "BLOCK_SIZE_M": block_m,
                                "BLOCK_SIZE_N": block_n,
                                "BLOCK_SIZE_K": 128,
                                "GROUP_SIZE_M": group_size,
                                "num_warps": num_warps,
                                "num_stages": num_stages,
                            }
                        )
    return configs


def get_configs_rdna4_prefill():
    """Focused gfx1201 prefill candidates for 128x128 block FP8.

    The current R9700 configs are anchored at 64x128x128/4 waves for large M
    and 64x256x128/8 waves for M=512.  Cached gfx1201 assembly shows those
    kernels use roughly 239 VGPRs/thread.  This space explores smaller tiles
    and explicit AMD scheduling hints without the invalid num_ctas>1 setting
    (Triton reports that gfx1201 does not support multi-CTA launch).

    BLOCK_K=64 remains numerically valid because it divides the 128-wide scale
    group.  Likewise BLOCK_N=64 tiles never cross a 128-wide weight-scale
    group.  Every candidate is still sampled against the current config before
    it is timed.
    """
    geometries = [
        # BLOCK_M, BLOCK_N, BLOCK_K, num_warps
        (32, 128, 128, 4),
        (32, 128, 128, 8),
        # Keep the 256-column activation/scale reuse while halving the
        # per-thread accumulator footprint versus 64x256.  The original
        # focused prefill sweep omitted this cross-product even though it is
        # especially relevant to the short-K, very-wide gate projection.
        (32, 256, 128, 4),
        (32, 256, 128, 8),
        (64, 64, 128, 4),
        (64, 128, 64, 4),
        (64, 128, 64, 8),
        (64, 128, 128, 4),
        (64, 128, 128, 8),
        (64, 256, 128, 8),
        (128, 128, 128, 8),
    ]
    compiler_hints = [
        # matrix_instr_nonkdim, waves_per_eu
        (0, 0),
        (16, 0),
        (0, 2),
        (16, 2),
    ]
    configs = []
    for block_m, block_n, block_k, num_warps in geometries:
        hints = list(compiler_hints)
        # Smaller-register tiles can also plausibly sustain four resident
        # waves/EU; the current 64x128 and 64x256 tiles generally cannot.
        if block_m == 32 or (block_m == 64 and num_warps == 8):
            hints += [(0, 4), (16, 4)]
        for group_size in [8, 32]:
            for matrix_instr_nonkdim, waves_per_eu in hints:
                configs.append(
                    {
                        "BLOCK_SIZE_M": block_m,
                        "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": block_k,
                        "GROUP_SIZE_M": group_size,
                        "num_warps": num_warps,
                        "num_stages": 1,
                        "matrix_instr_nonkdim": matrix_instr_nonkdim,
                        "waves_per_eu": waves_per_eu,
                        "num_ctas": 1,
                    }
                )

    # Stage 2 can hide more of a long K loop, but cached assembly shows a
    # substantial register/shared-memory increase. Restrict it to production
    # anchor geometries instead of multiplying the entire search space.
    for block_n, num_warps in [(128, 4), (256, 8)]:
        for group_size in [8, 32]:
            for matrix_instr_nonkdim in [0, 16]:
                configs.append(
                    {
                        "BLOCK_SIZE_M": 64,
                        "BLOCK_SIZE_N": block_n,
                        "BLOCK_SIZE_K": 128,
                        "GROUP_SIZE_M": group_size,
                        "num_warps": num_warps,
                        "num_stages": 2,
                        "matrix_instr_nonkdim": matrix_instr_nonkdim,
                        "waves_per_eu": 0,
                        "num_ctas": 1,
                    }
                )
    return configs


def get_configs_rdna4_wave_occupancy():
    """Explore gfx1201 tiles and K packing omitted by the first sweep.

    The production 128x128 tile retains good operand reuse but consumes about
    227 VGPRs.  Narrow-N tiles can lower accumulator pressure enough to admit
    another resident wave/block, while ``kpack=2`` changes how Triton packs
    FP8 operands for RDNA WMMA.  Keep this as a separate focused space so the
    reproducible production sweep does not silently grow by hundreds of
    compile candidates.
    """
    geometries = [
        # BLOCK_M, BLOCK_N, BLOCK_K, num_warps
        (16, 128, 128, 2),
        (16, 128, 128, 4),
        (32, 64, 128, 2),
        (32, 64, 128, 4),
        (64, 64, 128, 4),
        (64, 128, 128, 4),
        (128, 64, 128, 4),
        (128, 64, 128, 8),
        (128, 128, 128, 8),
        (256, 64, 128, 8),
    ]
    compiler_hints = [
        # matrix_instr_nonkdim, waves_per_eu
        (0, 0),
        (16, 0),
        (0, 2),
        (16, 2),
    ]
    configs = []
    for block_m, block_n, block_k, num_warps in geometries:
        for group_size in [8, 32]:
            for matrix_instr_nonkdim, waves_per_eu in compiler_hints:
                for kpack in [1, 2]:
                    configs.append(
                        {
                            "BLOCK_SIZE_M": block_m,
                            "BLOCK_SIZE_N": block_n,
                            "BLOCK_SIZE_K": block_k,
                            "GROUP_SIZE_M": group_size,
                            "num_warps": num_warps,
                            "num_stages": 1,
                            "matrix_instr_nonkdim": matrix_instr_nonkdim,
                            "waves_per_eu": waves_per_eu,
                            "kpack": kpack,
                            "num_ctas": 1,
                        }
                    )
    return configs


def get_weight_shapes(tp_size, model):
    if model in ("qwen3_5_27b", "qwen3_6_27b"):
        if tp_size != 2:
            raise ValueError("Qwen3.x-27B tuning shapes currently require TP=2")
        # Runtime (N, K) shapes after TP=2 partitioning.  Duplicate shapes
        # shared by attention and GDN projections are intentionally omitted.
        return QWEN3_X_27B_TP2_SHAPES

    # NOTE(HandH1998): The weight shapes only works for DeepSeek-V3.
    # Modify them, if you tune for another different model.
    # cannot TP
    total = [
        (512 + 64, 7168),
        (2112, 7168),
        ((128 + 64) * 128, 7168),
        (128 * (128 + 128), 512),
        (7168, 16384),
        (7168, 18432),
    ]
    # N can TP
    n_tp = [
        (18432 * 2, 7168),
        ((128 + 64) * 128, 7168),
        (128 * (128 + 128), 512),
        (24576, 1536),
        (12288, 7168),
        (4096, 7168),
    ]
    # K can TP
    k_tp = [(7168, 18432), (7168, 16384), (7168, 2048)]

    weight_shapes = []
    for t in total:
        weight_shapes.append(t)
    for n_t in n_tp:
        new_t = (n_t[0] // tp_size, n_t[1])
        weight_shapes.append(new_t)
    for k_t in k_tp:
        new_t = (k_t[0], k_t[1] // tp_size)
        weight_shapes.append(new_t)
    return weight_shapes


class CandidateIncorrectError(RuntimeError):
    pass


def sample_block_fp8_reference(
    A,
    B,
    As,
    Bs,
    block_size,
    sample_rows,
    sample_cols,
    out_dtype,
):
    """Compute an independent FP32 reference for sampled output elements."""
    block_n, block_k = block_size
    sampled_a = A.index_select(0, sample_rows).float()
    sampled_b = B.index_select(0, sample_cols).float()
    sampled_as = As.index_select(0, sample_rows).float()
    sampled_bs = Bs.index_select(0, sample_cols // block_n).float()
    reference = torch.zeros(
        (sample_rows.numel(), sample_cols.numel()),
        dtype=torch.float32,
        device=A.device,
    )
    for k_group, k_start in enumerate(range(0, A.shape[1], block_k)):
        k_end = min(k_start + block_k, A.shape[1])
        partial = sampled_a[:, k_start:k_end] @ sampled_b[:, k_start:k_end].T
        reference += (
            partial
            * sampled_as[:, k_group, None]
            * sampled_bs[:, k_group][None, :]
        )
    return reference.to(out_dtype)


def benchmark_config(
    A,
    B,
    As,
    Bs,
    block_size,
    config,
    out_dtype=torch.float16,
    num_iters=10,
    reference_sample=None,
    sample_rows=None,
    sample_cols=None,
):
    def run():
        return w8a8_block_matmul(A, B, As, Bs, block_size, config, out_dtype)

    torch.accelerator.synchronize()
    # Compile once, capture actual ISA resource metadata, and sample the
    # output before timing. Sampling catches scale-group mistakes from smaller
    # BLOCK_N/BLOCK_K candidates without a full MxN reference comparison.
    first_output, compiled_kernel = w8a8_block_matmul(
        A,
        B,
        As,
        Bs,
        block_size,
        config,
        out_dtype,
        return_compiled_kernel=True,
    )
    torch.accelerator.synchronize()
    output_sample = first_output.index_select(0, sample_rows).index_select(
        1, sample_cols
    )
    if reference_sample is not None and not torch.allclose(
        output_sample.float(), reference_sample.float(), rtol=0.03, atol=2e-3
    ):
        max_abs = (output_sample.float() - reference_sample.float()).abs().max()
        raise CandidateIncorrectError(
            f"sample differs from current config (max_abs={max_abs.item():.6g})"
        )
    resources = get_compiled_kernel_resources(compiled_kernel)
    del first_output

    # Remaining warmup launches.
    for _ in range(4):
        run()
    torch.accelerator.synchronize()

    start_event = torch.Event(enable_timing=True)
    end_event = torch.Event(enable_timing=True)

    latencies: list[float] = []
    for i in range(num_iters):
        torch.accelerator.synchronize()
        start_event.record()
        run()
        end_event.record()
        end_event.synchronize()
        latencies.append(start_event.elapsed_time(end_event))
    avg = sum(latencies) / num_iters * 1000  # us
    return avg, resources, output_sample


def tune(
    M,
    N,
    K,
    block_size,
    out_dtype,
    search_space,
    input_type,
    baseline_config,
    weight_scale_dtype,
    verification_repeats,
    verification_iters,
    min_speedup,
):
    factor_for_scale = 1e-2

    if input_type == "fp8":
        fp8_info = torch.finfo(torch.float8_e4m3fn)
        fp8_max, fp8_min = fp8_info.max, fp8_info.min

        A_fp32 = (
            (torch.rand(M, K, dtype=torch.float32, device="cuda") - 0.5) * 2 * fp8_max
        )
        A = A_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)

        B_fp32 = (
            (torch.rand(N, K, dtype=torch.float32, device="cuda") - 0.5) * 2 * fp8_max
        )
        B = B_fp32.clamp(min=fp8_min, max=fp8_max).to(torch.float8_e4m3fn)
        del A_fp32, B_fp32
    else:
        raise RuntimeError("Currently, only support tune w8a8 block fp8 kernel.")

    block_n, block_k = block_size[0], block_size[1]
    n_tiles = (N + block_n - 1) // block_n
    k_tiles = (K + block_k - 1) // block_k

    As = torch.rand(M, k_tiles, dtype=torch.float32, device="cuda") * factor_for_scale
    Bs = (
        torch.rand(n_tiles, k_tiles, dtype=torch.float32, device="cuda")
        * factor_for_scale
    ).to(weight_scale_dtype)

    sample_rows = torch.linspace(
        0, M - 1, min(M, 16), device="cuda", dtype=torch.long
    )
    sample_cols = torch.linspace(
        0, N - 1, min(N, 32), device="cuda", dtype=torch.long
    )
    reference_sample = sample_block_fp8_reference(
        A,
        B,
        As,
        Bs,
        block_size,
        sample_rows,
        sample_cols,
        out_dtype,
    )
    baseline_time, baseline_resources, _ = benchmark_config(
        A,
        B,
        As,
        Bs,
        block_size,
        baseline_config,
        out_dtype,
        num_iters=10,
        reference_sample=reference_sample,
        sample_rows=sample_rows,
        sample_cols=sample_cols,
    )

    best_config = baseline_config
    best_time = baseline_time
    best_resources = baseline_resources
    rejected = 0
    for config in tqdm(search_space):
        if config == baseline_config:
            continue
        try:
            kernel_time, resources, _ = benchmark_config(
                A,
                B,
                As,
                Bs,
                block_size,
                config,
                out_dtype,
                num_iters=10,
                reference_sample=reference_sample,
                sample_rows=sample_rows,
                sample_cols=sample_cols,
            )
        except (
            triton.runtime.autotuner.OutOfResources,
            CompilationError,
            CandidateIncorrectError,
        ) as exc:
            # Some configurations may be invalid and fail to compile.
            rejected += 1
            print(f"Rejected config={config}: {exc}")
            continue

        if kernel_time < best_time:
            best_time = kernel_time
            best_config = config
            best_resources = resources

    def verify_config(config):
        timings = []
        resources = None
        for _ in range(verification_repeats):
            timing, resources, _ = benchmark_config(
                A,
                B,
                As,
                Bs,
                block_size,
                config,
                out_dtype,
                num_iters=verification_iters,
                reference_sample=reference_sample,
                sample_rows=sample_rows,
                sample_cols=sample_cols,
            )
            timings.append(timing)
        return statistics.median(timings), resources, timings

    verified_baseline, baseline_resources, baseline_timings = verify_config(
        baseline_config
    )
    if best_config == baseline_config:
        verified_best = verified_baseline
        best_resources = baseline_resources
        best_timings = list(baseline_timings)
    else:
        verified_best, best_resources, best_timings = verify_config(best_config)

    verified_speedup = verified_baseline / verified_best
    if verified_speedup < min_speedup:
        best_config = baseline_config
        verified_best = verified_baseline
        best_resources = baseline_resources
        best_timings = list(baseline_timings)
        verified_speedup = 1.0

    baseline_time = verified_baseline
    best_time = verified_best
    now = datetime.now()
    print(
        f"{now.ctime()}] Completed tuning for M={M}, N={N}, K={K}: "
        f"baseline={baseline_time:.2f}us best={best_time:.2f}us "
        f"verified_speedup={verified_speedup:.3f}x rejected={rejected} "
        f"config={best_config} resources={best_resources}"
    )
    return {
        "M": M,
        "N": N,
        "K": K,
        "config": best_config,
        "best_us": best_time,
        "baseline_us": baseline_time,
        "speedup": verified_speedup,
        "baseline_timings_us": baseline_timings,
        "best_timings_us": best_timings,
        "resources": best_resources,
        "baseline_config": baseline_config,
        "baseline_resources": baseline_resources,
        "rejected": rejected,
    }


def get_config_file_name(
    N,
    K,
    block_n,
    block_k,
    device_name,
    input_type="fp8",
) -> str:
    return (
        f"N={N},K={K},device_name={device_name},dtype={input_type}_w8a8,"
        f"block_shape=[{block_n},{block_k}].json"
    )


def get_fallback_config(block_n, block_k):
    return {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k,
        "GROUP_SIZE_M": 32,
        "num_warps": 4,
        "num_stages": 2,
    }


def load_baseline_config(args, M, N, K):
    file_name = get_config_file_name(
        N,
        K,
        args.block_n,
        args.block_k,
        args.device_name.replace(" ", "_"),
        args.input_type,
    )
    config_path = Path(args.baseline_path) / file_name
    if not config_path.exists():
        print(f"Baseline JSON not found at {config_path}; using fallback config")
        return get_fallback_config(args.block_n, args.block_k)
    with config_path.open() as f:
        configs = _parse_w8a8_block_fp8_config_map(json.load(f))
    return select_w8a8_block_fp8_config(configs, M)


def atomic_write_json(path: Path, value: Any) -> None:
    """Write one complete JSON document, then atomically publish it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(value, temp_file, indent=4)
            temp_file.write("\n")
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def merge_and_save_configs(args, results) -> None:
    """Parent-only merge of worker results into per-shape config JSONs."""
    updates: dict[tuple[int, int], dict[int, dict[str, Any]]] = {}
    for result in results:
        shape = (result["N"], result["K"])
        updates.setdefault(shape, {})[result["M"]] = result["config"]

    for (N, K), shape_updates in updates.items():
        file_name = get_config_file_name(
            N,
            K,
            args.block_n,
            args.block_k,
            args.device_name.replace(" ", "_"),
            args.input_type,
        )
        output_path = Path(args.save_path) / file_name
        merged = {}
        if output_path.exists():
            with output_path.open() as f:
                merged = {int(key): value for key, value in json.load(f).items()}
        merged.update(shape_updates)
        ordered = {str(key): merged[key] for key in sorted(merged)}
        print(f"Parent atomically writing merged configs to {output_path}")
        atomic_write_json(output_path, ordered)

    if args.report_path:
        serializable_results = sorted(
            results, key=lambda item: (item["N"], item["K"], item["M"])
        )
        atomic_write_json(Path(args.report_path), serializable_results)


def get_search_space(name):
    if name == "rdna4_wave_occupancy":
        return get_configs_rdna4_wave_occupancy()
    if name == "rdna4_prefill":
        return get_configs_rdna4_prefill()
    if name == "rdna4_quick":
        return get_configs_rdna4_quick()
    return get_configs_compute_bound()


def tune_on_gpu(args_dict):
    """Run tuning on a specific GPU."""
    gpu_id = args_dict["gpu_id"]
    work_items = args_dict["work_items"]
    args = args_dict["args"]

    torch.accelerator.set_device_index(gpu_id)
    print(f"Starting tuning on GPU {gpu_id} with {len(work_items)} work items")

    block_n = args.block_n
    block_k = args.block_k
    out_dtype = DTYPE_MAP[args.out_dtype]
    input_type = args.input_type
    weight_scale_dtype = DTYPE_MAP[args.weight_scale_dtype]

    search_space = get_search_space(args.search_space)
    search_space = [
        config
        for config in search_space
        if block_k % config["BLOCK_SIZE_K"] == 0
        and (
            block_n % config["BLOCK_SIZE_N"] == 0
            or config["BLOCK_SIZE_N"] % block_n == 0
        )
    ]

    start = time.time()
    results = []
    for M, N, K in tqdm(work_items, desc=f"GPU {gpu_id} - M/N/K"):
        print(f"[GPU {gpu_id}] Tune M={M}, N={N}, K={K}")
        baseline_config = load_baseline_config(args, M, N, K)
        results.append(
            tune(
                M,
                N,
                K,
                [block_n, block_k],
                out_dtype,
                search_space,
                input_type,
                baseline_config,
                weight_scale_dtype,
                args.verification_repeats,
                args.verification_iters,
                args.min_speedup,
            )
        )
        torch.cuda.empty_cache()

    end = time.time()
    print(f"Tuning on GPU {gpu_id} took {end - start:.2f} seconds")
    return results


def distribute_items(items, num_gpus):
    """Round-robin independent M/N/K jobs across workers."""
    return [items[gpu_id::num_gpus] for gpu_id in range(num_gpus)]


def main(args):
    print(args)
    if args.batch_size is not None and args.batch_sizes is not None:
        raise ValueError("--batch-size and --batch-sizes are mutually exclusive")
    search_space = get_search_space(args.search_space)
    if args.print_search_space:
        print(json.dumps(search_space, indent=2))
        print(f"Total candidate configs: {len(search_space)}")
        return

    num_gpus = torch.accelerator.device_count()
    if num_gpus == 0:
        raise RuntimeError("No GPU available for tuning")
    if args.num_gpus is not None:
        num_gpus = min(num_gpus, args.num_gpus)
    print(f"Found {num_gpus} GPUs for parallel tuning")

    torch.cuda.init()

    if args.batch_sizes is not None:
        batch_sizes = args.batch_sizes
    elif args.batch_size is not None:
        batch_sizes = [args.batch_size]
    elif args.model in ("qwen3_5_27b", "qwen3_6_27b"):
        batch_sizes = [512, 4096, 8192]
    else:
        batch_sizes = [
            1,
            2,
            4,
            8,
            16,
            24,
            32,
            48,
            64,
            96,
            128,
            256,
            512,
            1024,
            1536,
            2048,
            3072,
            4096,
        ]

    weight_shapes = (
        [tuple(shape) for shape in args.shape]
        if args.shape
        else get_weight_shapes(args.tp_size, args.model)
    )
    work_items = [
        (M, N, K) for N, K in weight_shapes for M in sorted(set(batch_sizes))
    ]
    num_gpus = min(num_gpus, len(work_items))

    # Workers may tune different M values of the same shape concurrently, but
    # they only return Python records. Only this parent process ever merges or
    # publishes a per-shape JSON file.
    work_per_gpu = distribute_items(work_items, num_gpus)

    process_args = []
    for gpu_id in range(num_gpus):
        process_args.append(
            {
                "gpu_id": gpu_id,
                "work_items": work_per_gpu[gpu_id],
                "args": args,
            }
        )

    ctx = mp.get_context("spawn")
    with ctx.Pool(num_gpus) as pool:
        worker_results = pool.map(tune_on_gpu, process_args)

    results = [result for worker_result in worker_results for result in worker_result]
    merge_and_save_configs(args, results)

    print(f"Multi-GPU tuning completed with {len(results)} M/N/K results")


if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description="""
Tune triton w8a8 block fp8 for DeepSeek-V3/DeepSeek-R1:
    python3 benchmark_w8a8_block_fp8.py --tp-size 8 --input-type fp8
Then copy to model_executor/layers/quantization/utils/configs
        """,
        formatter_class=argparse.RawTextHelpFormatter,
    )

    parser.add_argument("--tp-size", "-tp", type=int, default=8)
    parser.add_argument(
        "--model",
        choices=["deepseek_v3", "qwen3_5_27b", "qwen3_6_27b"],
        default="deepseek_v3",
    )
    parser.add_argument(
        "--search-space",
        choices=[
            "full",
            "rdna4_quick",
            "rdna4_prefill",
            "rdna4_wave_occupancy",
        ],
        default="full",
    )
    parser.add_argument("--input-type", type=str, choices=["fp8"], default="fp8")
    parser.add_argument(
        "--out-dtype",
        type=str,
        choices=["float32", "float16", "bfloat16", "half"],
        default="bfloat16",
    )
    parser.add_argument("--block-n", type=int, default=128)
    parser.add_argument("--block-k", type=int, default=128)
    parser.add_argument("--batch-size", type=int, required=False)
    parser.add_argument("--batch-sizes", type=int, nargs="+")
    parser.add_argument(
        "--shape",
        type=int,
        nargs=2,
        action="append",
        metavar=("N", "K"),
        help="Limit tuning to one or more explicit weight shapes.",
    )
    parser.add_argument("--num-gpus", type=int)
    parser.add_argument(
        "--device-name",
        default="AMD Radeon R9700",
        help="Device name embedded in baseline/output JSON filenames.",
    )
    parser.add_argument(
        "--baseline-path",
        default=str(
            Path(__file__).resolve().parents[2]
            / "vllm/model_executor/layers/quantization/utils/configs"
        ),
    )
    parser.add_argument(
        "--weight-scale-dtype",
        choices=["float32", "bfloat16"],
        default="bfloat16",
        help="Match Qwen checkpoint weight_scale dtype; activation scales stay fp32.",
    )
    parser.add_argument("--save-path", type=str, default="./")
    parser.add_argument("--report-path", type=str)
    parser.add_argument(
        "--verification-repeats",
        type=int,
        default=5,
        help="Median repetitions used to accept the winning configuration.",
    )
    parser.add_argument(
        "--verification-iters",
        type=int,
        default=20,
        help="Timed launches in each final verification repetition.",
    )
    parser.add_argument(
        "--min-speedup",
        type=float,
        default=1.03,
        help="Minimum verified speedup required to publish a new config.",
    )
    parser.add_argument("--print-search-space", action="store_true")
    args = parser.parse_args()

    if args.min_speedup < 1.0:
        parser.error("--min-speedup is a ratio and must be at least 1.0")
    if args.verification_repeats < 1 or args.verification_iters < 1:
        parser.error("verification repeats and iterations must be positive")

    main(args)
