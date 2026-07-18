#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernel-selection / gating tests for the ROCm RDNA4 W4A16 GPTQ kernel.

Run `pytest tests/kernels/quantization/test_rdna4_w4a16_selection.py`.
"""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA4 W4A16 kernel is ROCm-only", allow_module_level=True)

from vllm.model_executor.kernels.linear import (  # noqa: E402
    choose_mp_linear_kernel,
)
from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
    MPLinearLayerConfig,
)  # noqa: E402
from vllm.model_executor.kernels.linear.mixed_precision.rdna4_w4a16 import (
    RDNA4W4A16LinearKernel,
)  # noqa: E402
from vllm.platforms.rocm import on_gfx12x  # noqa: E402
from vllm.scalar_type import scalar_types  # noqa: E402

WEIGHT_TYPE = scalar_types.uint4b8

gfx12_only = pytest.mark.skipif(
    not (
        on_gfx12x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna4")
    ),
    reason="requires gfx12xx with the _rocm_C.gptq_gemm_rdna4 op built in",
)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_selection_prefers_rdna4(dtype):
    config = MPLinearLayerConfig(
        full_weight_shape=(1024, 256),
        partition_weight_shape=(1024, 256),
        weight_type=WEIGHT_TYPE,
        act_type=dtype,
        group_size=128,
        zero_points=False,
        has_g_idx=False,
    )
    assert choose_mp_linear_kernel(config).__name__ == "RDNA4W4A16LinearKernel"


@gfx12_only
@pytest.mark.parametrize(
    "weight_type,group_size,N,full_k,expected_ok",
    [
        (scalar_types.uint4b8, 128, 256, 1024, True),
        (scalar_types.uint4b8, -1, 256, 1024, True),
        (scalar_types.uint4, 128, 256, 1024, True),
        (scalar_types.uint4b8, 128, 252, 1024, False),
        (scalar_types.uint4b8, 96, 256, 1024, False),
        (scalar_types.uint8b128, 128, 256, 1024, False),
    ],
    ids=["ok", "channelwise", "gptq_v2", "bad_n", "group_ndiv_k", "wrong_qtype"],
)
def test_can_implement(weight_type, group_size, N, full_k, expected_ok):
    config = MPLinearLayerConfig(
        full_weight_shape=(full_k, N),
        partition_weight_shape=(full_k, N),
        weight_type=weight_type,
        act_type=torch.float16,
        group_size=group_size,
        zero_points=False,
        has_g_idx=False,
    )
    ok, reason = RDNA4W4A16LinearKernel.can_implement(config)
    assert ok is expected_ok, reason
