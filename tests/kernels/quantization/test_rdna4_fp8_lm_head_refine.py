# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the gfx1201 FP8 lm_head candidate refiner."""

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("gfx1201 lm_head refine is ROCm-only", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.platforms.rocm import on_gfx12x  # noqa: E402


gfx1201_refine_only = pytest.mark.skipif(
    not (
        on_gfx12x()
        and current_platform.get_device_name().endswith("R9700")
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "fp8_lm_head_refine")
    ),
    reason="requires an R9700 build with fp8_lm_head_refine",
)


@gfx1201_refine_only
@pytest.mark.parametrize("batch", [1, 4, 8])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.inference_mode()
def test_fp8_lm_head_refine_matches_partition_reference(batch, dtype):
    torch.manual_seed(7200 + batch)
    vocab_size, hidden_size, partitions = 1000, 256, 32
    hidden = torch.randint(
        -2, 3, (batch, hidden_size), device="cuda", dtype=torch.int8
    ).to(dtype)
    weight = torch.randint(
        -2, 3, (vocab_size, hidden_size), device="cuda", dtype=torch.int8
    ).to(dtype)

    # Exact logits are also a valid approximate input and guarantee that the
    # true full-vocabulary winner survives its balanced partition shortlist.
    reference_logits = (hidden.float() @ weight.float().T).to(dtype)
    values, indices = ops.fp8_lm_head_refine(
        reference_logits, hidden, weight, partitions
    )
    expected_values, expected_indices = reference_logits.max(dim=-1)

    assert values.shape == (batch,)
    assert values.dtype == dtype
    assert indices.shape == (batch,)
    assert indices.dtype == torch.int64
    torch.testing.assert_close(values, expected_values, rtol=0, atol=0)
    torch.testing.assert_close(indices, expected_indices, rtol=0, atol=0)


@gfx1201_refine_only
@torch.inference_mode()
def test_fp8_lm_head_refine_uses_approximate_partition_winners():
    # A deterministic small example exercises the partition shortlist rather
    # than accidentally reducing the original logits directly.
    vocab_size, hidden_size, partitions = 64, 32, 8
    hidden = torch.ones((1, hidden_size), device="cuda", dtype=torch.float32)
    row_scores = torch.arange(vocab_size, device="cuda", dtype=torch.float32)
    weight = (row_scores[:, None] / hidden_size).expand(-1, hidden_size).contiguous()
    approximate = row_scores[None, :].clone()

    # Hide the exact row 63 from stage 2 by making row 62 win its partition.
    approximate[0, 62] = approximate[0, 63] + 1
    values, indices = ops.fp8_lm_head_refine(
        approximate.half(), hidden.half(), weight.half(), partitions
    )
    assert indices.item() == 62
    torch.testing.assert_close(
        values, torch.tensor([62.0], device="cuda", dtype=values.dtype)
    )
