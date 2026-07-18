# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A16 GPTQ kernel for AMD RDNA4 (gfx12xx) - fp16 + bf16.

This reuses the RDNA W4A16 implementation from ``csrc/rocm/q_gemm_rdna3.cu``
and exposes it as ``torch.ops._rocm_C.gptq_gemm_rdna4`` for gfx12 builds.
The op keeps the scalar dense path for small-M decode and dispatches M >= 16
to the gfx12 WMMA prefill path.
"""

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.mixed_precision.rdna3_w4a16 import (
    RDNA3W4A16LinearKernel,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types


class RDNA4W4A16LinearKernel(RDNA3W4A16LinearKernel):
    """RDNA4/gfx12 W4A16 kernel sharing RDNA3's weight layout."""

    SUPPORTED_QUANT_TYPES = [scalar_types.uint4b8, scalar_types.uint4]

    @classmethod
    def get_min_capability(cls) -> int:
        # ROCm gates via on_gfx12x() in can_implement.
        return 60

    @classmethod
    def can_implement(cls, c: MPLinearLayerConfig) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "RDNA4 W4A16 kernel is ROCm-only"

        from vllm.platforms.rocm import on_gfx12x

        if not on_gfx12x():
            return False, "RDNA4 W4A16 kernel requires gfx12xx"

        if not (
            hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna4")
        ):
            return (
                False,
                "torch.ops._rocm_C.gptq_gemm_rdna4 missing - rebuild C++ extension",
            )

        if c.act_type not in (torch.float16, torch.bfloat16):
            return False, "RDNA4 W4A16 kernel only supports fp16 and bf16"

        if c.weight_type not in cls.SUPPORTED_QUANT_TYPES:
            return (
                False,
                f"Quant type ({c.weight_type}) not supported by "
                f"RDNA4 W4A16 kernel; supported: {cls.SUPPORTED_QUANT_TYPES}",
            )

        if c.group_size == 0 or c.group_size < -1:
            return (
                False,
                f"Invalid RDNA4 W4A16 group size: {c.group_size}",
            )

        group_size = c.full_weight_shape[0] if c.group_size == -1 else c.group_size
        if c.full_weight_shape[0] % group_size != 0:
            return (
                False,
                f"Group size ({c.group_size}) does not evenly divide K "
                f"({c.full_weight_shape[0]})",
            )

        if c.partition_weight_shape[1] % 8 != 0:
            return (
                False,
                "Output features must be a multiple of 8 for the RDNA4 "
                "W4A16 kernel (qzeros packing)",
            )

        if c.has_g_idx and c.partition_weight_shape[0] != c.full_weight_shape[0]:
            return (
                False,
                "Act-order with TP-partitioned input features is not "
                "supported by the RDNA4 W4A16 kernel",
            )

        return True, None

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        c = self.config

        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (c.partition_weight_shape[1],)

        w_q, w_s, w_zp, w_g_idx = self._get_weight_params(layer)

        assert w_zp is not None, "Zero points are required by RDNA4 W4A16"
        assert w_g_idx is not None, "g_idx tensor (possibly empty) required"

        use_v2_format = not c.weight_type.has_bias()
        output = ops.gptq_gemm_rdna4(
            x_2d, w_q, w_zp, w_s, w_g_idx, use_v2_format
        )

        if bias is not None:
            output.add_(bias)
        return output.reshape(out_shape)
