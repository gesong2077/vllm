# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCm MoE kernel dispatcher.

Selects architecture-specific native HIP MoE kernels in priority order.
Falls back to the Triton WNA16 path when no native kernel is available.
"""

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


def is_supported(weight_quant) -> bool:
    """Check if a native ROCm MoE kernel is available for this config."""
    if weight_quant.num_bits != 4:
        return False

    from vllm.platforms.rocm import on_gfx1100, on_gfx12x

    # RDNA3 keeps its established automatic dispatch.  The shared HIP kernel
    # is correct and faster for small/medium Laguna shapes on RDNA4, but its
    # current large-prefill schedule can trail the generic Triton kernel.
    # Keep RDNA4 explicitly opt-in until a hybrid weight layout is available.
    use_rdna4 = on_gfx12x() and envs.VLLM_ROCM_USE_RDNA4_MOE
    return (
        (on_gfx1100() or use_rdna4)
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna3")
    )


def make_method(weight_quant, input_quant, moe_config):
    """Create the native ROCm MoE method. Call only after is_supported()."""
    from vllm.platforms.rocm import on_gfx1100, on_gfx12x

    if on_gfx1100() or on_gfx12x():
        from .compressed_tensors_moe_wna16_rdna3 import (
            CompressedTensorsWNA16RDNA3MoEMethod,
        )

        logger.info_once(
            "Using CompressedTensorsWNA16RDNA3MoEMethod "
            "(native RDNA3/RDNA4 HIP kernel)"
        )
        return CompressedTensorsWNA16RDNA3MoEMethod(
            weight_quant, input_quant, moe_config
        )

    # Future: CDNA, etc.
    raise RuntimeError("is_supported() returned True but no kernel matched")
