# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the RDNA4 128x128 block-FP8 skinny GEMM."""

import pytest
import torch

from tests.kernels.quant_utils import native_w8a8_block_matmul
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA4 block-FP8 skinny GEMM is ROCm-only", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.kernels.linear.scaled_mm.ScaledMMLinearKernel import (  # noqa: E402
    FP8ScaledMMLinearLayerConfig,
)
from vllm.model_executor.kernels.linear.scaled_mm.triton import (  # noqa: E402
    TritonFp8BlockScaledMMKernel,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (  # noqa: E402
    get_w8a8_block_fp8_configs,
    select_w8a8_block_fp8_config,
    w8a8_triton_block_scaled_mm,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (  # noqa: E402
    GroupShape,
    create_fp8_quant_key,
)
from vllm.platforms.rocm import on_gfx12x  # noqa: E402
from vllm.utils.platform_utils import num_compute_units  # noqa: E402


gfx12_block_fp8_only = pytest.mark.skipif(
    not (
        on_gfx12x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "wvSplitKQBlock")
    ),
    reason="requires gfx12xx with the block-FP8 skinny op built",
)


@pytest.mark.skipif(
    not current_platform.get_device_name().endswith("R9700"),
    reason="the exact-M tuning anchor is specific to R9700",
)
def test_r9700_exact_m_block_fp8_config_does_not_leak_to_neighbors():
    configs = get_w8a8_block_fp8_configs(8192, 5120, 128, 128)
    assert configs is not None

    exact = select_w8a8_block_fp8_config(configs, 448)
    assert exact["BLOCK_SIZE_M"] == 64
    assert exact["BLOCK_SIZE_N"] == 256
    assert "_vllm_exact_m_only" not in exact

    # The M=448 tile regresses sharply at M=416 and M=480.  Both neighbours
    # must retain the ordinary M=512 anchor rather than using the exact point.
    for m in (416, 480):
        assert select_w8a8_block_fp8_config(configs, m) == configs[512]


@gfx12_block_fp8_only
@pytest.mark.parametrize("enabled", [False, True])
@torch.inference_mode()
def test_gfx1201_triton_promotes_bf16_weight_scales_once(
    monkeypatch, default_vllm_config, enabled
):
    monkeypatch.setenv(
        "VLLM_ROCM_GFX1201_BLOCK_FP8_FP32_SCALE", str(enabled)
    )
    fp8_dtype = current_platform.fp8_dtype()
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(
        torch.randint(-8, 9, (256, 256), device="cuda", dtype=torch.int8).to(
            fp8_dtype
        ),
        requires_grad=False,
    )
    layer.weight_scale_inv = torch.nn.Parameter(
        (torch.rand((2, 2), device="cuda") * 0.02 + 0.001).to(
            torch.bfloat16
        ),
        requires_grad=False,
    )
    original_scale = layer.weight_scale_inv.detach().clone()
    config = FP8ScaledMMLinearLayerConfig(
        weight_quant_key=create_fp8_quant_key(
            static=True,
            group_shape=GroupShape(128, 128),
            scale_dtype=torch.bfloat16,
        ),
        activation_quant_key=create_fp8_quant_key(
            static=False,
            group_shape=GroupShape(1, 128),
        ),
        weight_shape=(256, 256),
        input_dtype=torch.bfloat16,
        out_dtype=torch.bfloat16,
    )
    kernel = TritonFp8BlockScaledMMKernel(config)
    kernel.process_weights_after_loading(layer)

    expected_dtype = torch.float32 if enabled else torch.bfloat16
    assert layer.weight_scale_inv.dtype == expected_dtype
    torch.testing.assert_close(
        layer.weight_scale_inv.float(), original_scale.float(), rtol=0, atol=0
    )


@gfx12_block_fp8_only
@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("out_dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_wv_split_kq_block(m, out_dtype):
    torch.manual_seed(5000 + m)
    n, k = 256, 256
    fp8_dtype = current_platform.fp8_dtype()
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8).to(
        fp8_dtype
    )
    b = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8).to(
        fp8_dtype
    )
    scale_a = (torch.rand((m, k // 128), device="cuda") * 0.02 + 0.001).float()
    scale_b = (
        torch.rand((n // 128, k // 128), device="cuda") * 0.02 + 0.001
    ).float()

    output = ops.wvSplitKQBlock(
        b,
        a,
        out_dtype,
        scale_a,
        scale_b,
        num_compute_units(),
    )
    reference = native_w8a8_block_matmul(
        a, b, scale_a, scale_b, [128, 128], out_dtype
    )
    rel_mae = (
        (output.float() - reference.float()).abs().mean()
        / reference.float().abs().mean()
    )
    assert rel_mae < 1e-3


@gfx12_block_fp8_only
@pytest.mark.skipif(
    not current_platform.get_device_name().endswith("R9700"),
    reason="the Qwen decode dispatcher is tuned specifically for R9700",
)
@torch.inference_mode()
def test_qwen_decode_shape_selects_skinny_kernel(monkeypatch):
    n, k = 7168, 5120
    fp8_dtype = current_platform.fp8_dtype()
    a = torch.zeros((1, k), device="cuda", dtype=fp8_dtype)
    b = torch.zeros((n, k), device="cuda", dtype=fp8_dtype)
    scale_a = torch.ones((1, k // 128), device="cuda")
    scale_b = torch.ones((n // 128, k // 128), device="cuda")
    original = ops.wvSplitKQBlock
    selected = False

    def record_selection(*args, **kwargs):
        nonlocal selected
        selected = True
        return original(*args, **kwargs)

    monkeypatch.setattr(ops, "wvSplitKQBlock", record_selection)
    output = w8a8_triton_block_scaled_mm(
        a, b, scale_a, scale_b, [128, 128], torch.bfloat16
    )
    assert selected
    assert output.shape == (1, n)
    assert torch.count_nonzero(output) == 0


@gfx12_block_fp8_only
@pytest.mark.skipif(
    not current_platform.get_device_name().endswith("R9700"),
    reason="the scalar weight-scale path is tuned specifically for R9700",
)
@pytest.mark.parametrize(
    "m,n,k",
    [
        (64, 256, 256),
        # Exercise the masked M/N/K tails as well as more than one scale block.
        (83, 576, 3884),
    ],
)
@torch.inference_mode()
def test_r9700_scalar_weight_scale_path(m, n, k, monkeypatch):
    """The gfx1201 scalar B-scale broadcast must preserve block-FP8 math."""
    torch.manual_seed(6100 + m)
    fp8_dtype = current_platform.fp8_dtype()
    a = torch.randint(-8, 9, (m, k), device="cuda", dtype=torch.int8).to(
        fp8_dtype
    )
    b = torch.randint(-8, 9, (n, k), device="cuda", dtype=torch.int8).to(
        fp8_dtype
    )
    scale_a = (
        torch.rand((m, (k + 127) // 128), device="cuda") * 0.02 + 0.001
    ).float()
    scale_b = (
        torch.rand(((n + 127) // 128, (k + 127) // 128), device="cuda")
        * 0.02
        + 0.001
    ).float()

    monkeypatch.setenv("VLLM_ROCM_GFX1201_BLOCK_FP8_SCALAR_B_SCALE", "1")
    output = w8a8_triton_block_scaled_mm(
        a, b, scale_a, scale_b, [128, 128], torch.bfloat16
    )
    reference = native_w8a8_block_matmul(
        a, b, scale_a, scale_b, [128, 128], torch.bfloat16
    )
    rel_mae = (
        (output.float() - reference.float()).abs().mean()
        / reference.float().abs().mean()
    )
    assert rel_mae < 1e-3
