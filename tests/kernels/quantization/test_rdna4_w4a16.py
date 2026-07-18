#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for native RDNA4 GPTQ/AWQ W4A16 kernels."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA4 W4A16 kernels are ROCm-only", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.quantization.awq import (  # noqa: E402
    AWQConfig,
    AWQLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16 import (  # noqa: E501, E402
    CompressedTensorsWNA16,
)
from vllm.platforms.rocm import on_gfx12x  # noqa: E402

gfx12_only = pytest.mark.skipif(
    not (
        on_gfx12x()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gptq_gemm_rdna4")
        and hasattr(torch.ops._rocm_C, "awq_gemm_rdna4")
    ),
    reason="requires gfx12xx with RDNA4 W4A16 ops built",
)

_AWQ_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
_REL_L2_LIMIT = {torch.float16: 1e-3, torch.bfloat16: 5e-3}


def _pack_gptq_weights(values: torch.Tensor) -> torch.Tensor:
    k, n = values.shape
    packed = torch.zeros((k // 8, n), dtype=torch.int32, device=values.device)
    for index in range(8):
        packed |= (values[index::8] & 0xF) << (4 * index)
    ops.gptq_shuffle(
        packed, torch.empty(0, dtype=torch.int32, device=values.device), 4
    )
    return packed


def _pack_columns(values: torch.Tensor) -> torch.Tensor:
    rows, n = values.shape
    packed = torch.zeros((rows, n // 8), dtype=torch.int32, device=values.device)
    for index in range(8):
        packed |= (values[:, index::8] & 0xF) << (4 * index)
    return packed


def _pack_rows(values: torch.Tensor) -> torch.Tensor:
    rows, columns = values.shape
    packed = torch.zeros((rows, columns // 8), dtype=torch.int32, device=values.device)
    for index in range(8):
        packed |= (values[:, index::8] & 0xF) << (4 * index)
    return packed


def _pack_awq(values: torch.Tensor) -> torch.Tensor:
    reshaped = values.reshape(*values.shape[:-1], -1, 8).to(torch.int32)
    packed = torch.zeros(reshaped.shape[:-1], dtype=torch.int32, device=values.device)
    for column, position in enumerate(_AWQ_ORDER):
        packed |= reshaped[..., column] << (4 * position)
    return packed


def _assert_accurate(output: torch.Tensor, reference: torch.Tensor) -> None:
    output_f = output.float()
    reference_f = reference.float()
    assert torch.isfinite(output_f).all()
    rel_l2 = (output_f - reference_f).norm() / reference_f.norm()
    assert rel_l2 <= _REL_L2_LIMIT[output.dtype]


def _run_gptq(
    dtype: torch.dtype,
    m: int,
    k: int,
    n: int,
    group_size: int,
    use_v2_format: bool,
) -> None:
    torch.manual_seed(1000 + m + n + group_size)
    a = (torch.randn((m, k), device="cuda") * 0.2).to(dtype)
    q = torch.randint(0, 16, (k, n), dtype=torch.int32, device="cuda")
    groups = k // group_size
    upper = 16 if use_v2_format else 15
    stored_zeros = torch.randint(
        0, upper, (groups, n), dtype=torch.int32, device="cuda"
    )
    scales = ((torch.rand((groups, n), device="cuda") + 0.05) * 0.08).to(dtype)
    empty_idx = torch.empty(0, dtype=torch.int32, device="cuda")

    output = ops.gptq_gemm_rdna4(
        a,
        _pack_gptq_weights(q),
        _pack_columns(stored_zeros),
        scales,
        empty_idx,
        use_v2_format,
    )
    effective_zeros = stored_zeros + (0 if use_v2_format else 1)
    weight = (q - effective_zeros.repeat_interleave(group_size, dim=0)).float()
    weight *= scales.float().repeat_interleave(group_size, dim=0)
    reference = (a.float() @ weight).to(dtype)
    _assert_accurate(output, reference)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_v2_format", [False, True], ids=["gptq_v1", "gptq_v2"])
@pytest.mark.parametrize("m", [15, 16, 127, 128, 129, 511, 512, 1023, 1024, 1031])
def test_gptq_tile_boundaries(dtype, use_v2_format, m):
    _run_gptq(dtype, m, 256, 256, 128, use_v2_format)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
def test_gptq_group_sizes(dtype, group_size):
    _run_gptq(dtype, 128, 256, 256, group_size, True)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_group32_ktile64(dtype):
    """Cover the RDNA4 512x128 macro tile with two groups per K tile."""
    _run_gptq(dtype, 512, 256, 256, 32, True)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_k64_large_m(dtype):
    _run_gptq(dtype, 4096, 512, 256, 128, False)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gptq_non_aligned_n_falls_back(dtype):
    _run_gptq(dtype, 128, 256, 272, 128, False)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("group_size", [32, 64, 128, 256, -1])
def test_awq_native_and_canonical_layouts(dtype, group_size):
    torch.manual_seed(2000 + group_size)
    m, k, n = 128, 256, 256
    effective_group_size = k if group_size == -1 else group_size
    groups = k // effective_group_size
    a = torch.randn((m, k), dtype=dtype, device="cuda")
    q = torch.randint(0, 16, (k, n), dtype=torch.int32, device="cuda")
    zeros = torch.randint(1, 15, (groups, n), dtype=torch.int32, device="cuda")
    scales = (torch.rand((groups, n), device="cuda") * 0.05).to(dtype)
    awq_qweight = _pack_awq(q)
    awq_qzeros = _pack_awq(zeros)

    native = ops.awq_gemm_rdna4(a, awq_qweight, scales, awq_qzeros)
    canonical = ops.gptq_gemm_rdna4(
        a,
        ops.awq_to_gptq_rdna4(awq_qweight, True),
        ops.awq_to_gptq_rdna4(awq_qzeros, False),
        scales,
        torch.empty(0, dtype=torch.int32, device="cuda"),
        True,
    )
    group_ids = torch.arange(k, device="cuda") // effective_group_size
    weight = (q - zeros[group_ids]).to(dtype) * scales[group_ids]
    reference = a @ weight
    _assert_accurate(native, reference)
    _assert_accurate(canonical, reference)


@gfx12_only
def test_awq_load_repack_and_apply(monkeypatch):
    monkeypatch.setenv("VLLM_ROCM_RDNA4_AWQ_REPACK", "1")
    torch.manual_seed(3000)
    m, k, n, group_size = 128, 256, 256, 128
    groups = k // group_size
    dtype = torch.bfloat16
    a = torch.randn((m, k), dtype=dtype, device="cuda")
    q = torch.randint(0, 16, (k, n), dtype=torch.int32, device="cuda")
    zeros = torch.randint(1, 15, (groups, n), dtype=torch.int32, device="cuda")
    scales = (torch.rand((groups, n), device="cuda") * 0.05).to(dtype)

    layer = torch.nn.Module()
    layer.qweight = torch.nn.Parameter(_pack_awq(q), requires_grad=False)
    layer.qzeros = torch.nn.Parameter(_pack_awq(zeros), requires_grad=False)
    layer.scales = torch.nn.Parameter(scales, requires_grad=False)
    method = AWQLinearMethod(AWQConfig(4, group_size, True))
    method.process_weights_after_loading(layer)

    assert layer._rdna4_awq_layout == "gptq_canonical"
    assert layer.qweight.shape == (k // 8, n)
    assert layer.qzeros.shape == (groups, n // 8)
    output = method.apply(layer, a)
    group_ids = torch.arange(k, device="cuda") // group_size
    reference = a @ ((q - zeros[group_ids]).to(dtype) * scales[group_ids])
    _assert_accurate(output, reference)


@gfx12_only
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_compressed_tensors_asymmetric_load_and_apply(dtype, monkeypatch):
    """Exercise the exact pack-quantized layout used by the two AWQ models."""
    torch.manual_seed(4000)
    m, k, n, group_size = 128, 256, 256, 32
    groups = k // group_size
    a = torch.randn((m, k), dtype=dtype, device="cuda")
    q = torch.randint(0, 16, (k, n), dtype=torch.int32, device="cuda")
    zeros = torch.randint(1, 15, (groups, n), dtype=torch.int32, device="cuda")
    scales = (torch.rand((groups, n), device="cuda") * 0.05).to(dtype)

    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_rank", lambda: 0
    )
    monkeypatch.setattr(
        "vllm.model_executor.parameter.get_tensor_model_parallel_world_size",
        lambda: 1,
    )

    layer = torch.nn.Module()
    scheme = CompressedTensorsWNA16(
        strategy="group",
        num_bits=4,
        group_size=group_size,
        symmetric=False,
    )
    scheme.create_weights(
        layer=layer,
        output_size=n,
        input_size=k,
        output_partition_sizes=[n],
        input_size_per_partition=k,
        params_dtype=dtype,
        weight_loader=lambda *args, **kwargs: None,
    )
    assert scheme.kernel.__class__.__name__ == "RDNA4W4A16LinearKernel"

    layer.to(device="cuda")
    # Checkpoint physical layouts: qweight [N,K/8], scales [N,G],
    # qzeros [N/8,G]. The kernel loading path canonicalizes all three.
    layer.weight_packed.data.copy_(_pack_rows(q.t().contiguous()))
    layer.weight_scale.data.copy_(scales.t().contiguous())
    layer.weight_zero_point.data.copy_(_pack_columns(zeros).t().contiguous())
    layer.weight_shape.data.copy_(torch.tensor([n, k], device="cuda"))
    scheme.process_weights_after_loading(layer)

    assert layer.weight_packed.shape == (k // 8, n)
    assert layer.weight_scale.shape == (groups, n)
    assert layer.weight_zero_point.shape == (groups, n // 8)
    output = scheme.apply_weights(layer, a, None)
    group_ids = torch.arange(k, device="cuda") // group_size
    reference = a @ ((q - zeros[group_ids]).to(dtype) * scales[group_ids])
    _assert_accurate(output, reference)
