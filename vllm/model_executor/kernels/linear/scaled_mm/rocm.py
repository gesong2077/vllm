# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import direct_register_custom_op

from .ScaledMMLinearKernel import (
    FP8ScaledMMLinearKernel,
    FP8ScaledMMLinearLayerConfig,
)


def rocm_per_tensor_float_w8a8_scaled_mm_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    As: torch.Tensor,
    Bs: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    if (
        A.shape[0] <= 8
        and B.shape[0] % 16 == 0  # M TODO: needed?
        and B.shape[1] % 16 == 0  # K
        and ((bias is None) or (bias.dtype == out_dtype))
    ):
        output = ops.wvSplitKQ(
            B.t(),
            A,
            out_dtype,
            As,
            Bs,
            num_compute_units(),
            bias,
        )
    # Fallback
    else:
        output = torch._scaled_mm(
            A,
            B,
            out_dtype=out_dtype,
            scale_a=As,
            scale_b=Bs,
            bias=bias,
        )
    return output


def rocm_per_tensor_float_w8a8_scaled_mm_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    As: torch.Tensor,
    Bs: torch.Tensor,
    bias: torch.Tensor,
) -> torch.Tensor:
    return A.new_empty((*A.shape[:-1], B.shape[1]), dtype=out_dtype)


def rocm_per_token_channel_float_w8a8_scaled_mm_impl(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    As: torch.Tensor,
    Bs: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """gfx12 skinny FP8 GEMM for PT activations and PC row-major weights.

    ``B`` follows the torch scaled-mm ``[K, N]`` view contract.  Its transpose
    recovers the checkpoint's contiguous ``[N, K]`` allocation without a copy,
    allowing mixed-layout Dense FP8 models to use the RDNA4 streamer for decode
    while retaining their existing large-M prefill backend and weight layout.
    """
    weight = B.t()
    if (
        A.shape[0] <= 8
        and B.shape[0] % 32 == 0
        and B.shape[1] % 16 == 0
        and weight.is_contiguous()
        and out_dtype in (torch.bfloat16, torch.float16)
        and (bias is None or bias.dtype == out_dtype)
    ):
        return ops.wvSplitKQRowMajorPTPC(
            weight,
            A,
            out_dtype,
            As.reshape(-1).contiguous(),
            Bs.reshape(-1).contiguous(),
            num_compute_units(),
            bias,
        )

    # Keep the large-M dispatch inside the opaque op.  vLLM exports one
    # dynamic-token graph using an 8192-token example, so a Python branch in
    # apply_scaled_mm would otherwise be fixed to the prefill path and never
    # reach the skinny kernel during decode.
    #
    # hipBLASLt on gfx1201 supports rowwise A and columnwise B scales directly
    # when producing BF16.  Besides being substantially faster for large/wide
    # GEMMs, this avoids materializing several MxN FP32 tensors.  The latter can
    # otherwise OOM at an 8192-token prefill even when the GEMM itself fits.
    # For smaller or relatively narrow GEMMs the FP32-accumulate path is still
    # faster, so retain it with allocation-free in-place broadcast scaling.
    m = A.shape[0]
    n = B.shape[1]
    if out_dtype == torch.bfloat16 and (
        (m >= 1024 and n >= 8192) or m >= 8192
    ):
        return torch._scaled_mm(
            A,
            B,
            scale_a=As.reshape(-1, 1),
            scale_b=Bs.reshape(1, -1),
            out_dtype=out_dtype,
            bias=bias,
        )

    one = torch.ones(1, dtype=torch.float32, device=A.device)
    output = torch._scaled_mm(
        A,
        B,
        scale_a=one,
        scale_b=one,
        out_dtype=torch.float32,
    )
    output.mul_(As.reshape(-1, 1))
    output.mul_(Bs.reshape(1, -1))
    if bias is not None:
        output.add_(bias)
    return output.to(out_dtype)


def rocm_per_token_channel_float_w8a8_scaled_mm_fake(
    A: torch.Tensor,
    B: torch.Tensor,
    out_dtype: torch.dtype,
    As: torch.Tensor,
    Bs: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return A.new_empty((*A.shape[:-1], B.shape[1]), dtype=out_dtype)


if current_platform.is_rocm():
    direct_register_custom_op(
        op_name="rocm_per_tensor_float_w8a8_scaled_mm_impl",
        op_func=rocm_per_tensor_float_w8a8_scaled_mm_impl,
        fake_impl=rocm_per_tensor_float_w8a8_scaled_mm_fake,
    )
    direct_register_custom_op(
        op_name="rocm_per_token_channel_float_w8a8_scaled_mm_impl",
        op_func=rocm_per_token_channel_float_w8a8_scaled_mm_impl,
        fake_impl=rocm_per_token_channel_float_w8a8_scaled_mm_fake,
    )


class ROCmFP8ScaledMMLinearKernel(FP8ScaledMMLinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm."

        from vllm.platforms.rocm import on_gfx12x, on_mi3xx

        if not (on_mi3xx() or on_gfx12x()):
            return False, "requires MI3xx or gfx12x"

        if not envs.VLLM_ROCM_USE_SKINNY_GEMM:
            return False, "requires VLLM_ROCM_USE_SKINNY_GEMM to be enabled."

        return True, None

    @classmethod
    def can_implement(cls, c: FP8ScaledMMLinearLayerConfig) -> tuple[bool, str | None]:
        per_tensor_activation_scales = (
            c.activation_quant_key.scale.group_shape.is_per_tensor()
        )
        per_tensor_weight_scales = c.weight_quant_key.scale.group_shape.is_per_tensor()

        if not (per_tensor_activation_scales and per_tensor_weight_scales):
            return False, "requires per tensor activation and weight scales."

        return True, None

    def apply_scaled_mm(
        self,
        *,
        A: torch.Tensor,
        B: torch.Tensor,
        out_dtype: torch.dtype,
        As: torch.Tensor,
        Bs: torch.Tensor,
        bias: torch.Tensor | None,
        output_shape: list,
    ) -> torch.Tensor:
        output = torch.ops.vllm.rocm_per_tensor_float_w8a8_scaled_mm_impl(
            A, B, out_dtype, As, Bs, bias
        )
        return torch.narrow(output, 0, 0, A.shape[0]).view(*output_shape)
