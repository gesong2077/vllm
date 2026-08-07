# SPDX-License-Identifier: Apache-2.0
"""gfx1201 fallback for AITER-preshuffled per-token/per-channel FP8 GEMM."""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _preshuffled_ptpc_fp8_kernel(
    a_ptr,
    w_ptr,
    a_scale_ptr,
    w_scale_ptr,
    bias_ptr,
    out_ptr,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    n_block = offs_n // 16
    n_inner = offs_n % 16
    k_blocks = K // 32

    for k0 in range(0, K, BLOCK_K):
        logical_k = k0 + offs_k
        k_block = logical_k // 32
        k_half = (logical_k % 32) // 16
        k_inner = logical_k % 16
        w_offsets = (
            ((((n_block[None, :] * k_blocks + k_block[:, None]) * 2
               + k_half[:, None]) * 16 + n_inner[None, :]) * 16)
            + k_inner[:, None]
        )
        a = tl.load(
            a_ptr + offs_m[:, None] * K + logical_k[None, :],
            mask=(offs_m[:, None] < M) & (logical_k[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            w_ptr + w_offsets,
            mask=(logical_k[:, None] < K) & (offs_n[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, w, acc, out_dtype=tl.float32)

    a_scale = tl.load(a_scale_ptr + offs_m, mask=offs_m < M, other=0.0)
    w_scale = tl.load(w_scale_ptr + offs_n, mask=offs_n < N, other=0.0)
    acc *= a_scale[:, None] * w_scale[None, :]
    if bias_ptr:
        bias = tl.load(bias_ptr + offs_n, mask=offs_n < N, other=0.0)
        acc += bias[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def gfx1201_preshuffled_ptpc_fp8_mm(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Run the layout-compatible M=9..255 fallback without another weight."""
    m, k = activation.shape
    n = weight.shape[0]
    if m <= 32:
        block_m, block_n, block_k = 32, 32, 128
    elif m <= 128:
        block_m, block_n, block_k = 32, 64, 32
    else:
        block_m, block_n, block_k = 32, 128, 32
    out = torch.empty((m, n), dtype=out_dtype, device=activation.device)
    _preshuffled_ptpc_fp8_kernel[
        (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    ](
        activation,
        weight,
        activation_scale,
        weight_scale,
        bias,
        out,
        M=m,
        N=n,
        K=k,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
        num_stages=1,
        waves_per_eu=0,
        matrix_instr_nonkdim=16,
        kpack=1,
    )
    return out
