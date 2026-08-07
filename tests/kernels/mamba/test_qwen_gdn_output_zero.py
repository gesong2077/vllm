# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only guards for the packed GDN decode full-write optimization."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _can_skip_gdn_core_output_zero,
)


def _metadata(tokens: int):
    return SimpleNamespace(
        spec_sequence_masks=None,
        num_prefills=0,
        num_decodes=tokens,
        num_actual_tokens=tokens,
        non_spec_state_indices_tensor=torch.arange(tokens, dtype=torch.int32),
    )


def _can_skip(metadata, *, qkvz_tokens: int = 4, output_tokens: int = 4) -> bool:
    return _can_skip_gdn_core_output_zero(
        enable_packed_recurrent_decode=True,
        attn_metadata=metadata,
        qkvz=torch.empty(qkvz_tokens, 16),
        core_attn_out=torch.empty(output_tokens, 2, 8),
    )


def test_packed_pure_decode_can_skip_output_zero() -> None:
    assert _can_skip(_metadata(4))


@pytest.mark.parametrize(
    "change",
    [
        {"spec_sequence_masks": torch.tensor([False])},
        {"num_prefills": 1},
        {"num_decodes": 0},
        {"non_spec_state_indices_tensor": None},
        {"non_spec_state_indices_tensor": torch.arange(3, dtype=torch.int32)},
        {"non_spec_state_indices_tensor": torch.empty((4, 1), dtype=torch.int32)},
    ],
)
def test_output_zero_guard_fails_closed_for_unsupported_metadata(change) -> None:
    metadata = _metadata(4)
    for name, value in change.items():
        setattr(metadata, name, value)
    assert not _can_skip(metadata)


@pytest.mark.parametrize("qkvz_tokens,output_tokens", [(3, 4), (4, 3), (5, 4)])
def test_output_zero_guard_requires_full_physical_write(
    qkvz_tokens: int, output_tokens: int
) -> None:
    assert not _can_skip(
        _metadata(4), qkvz_tokens=qkvz_tokens, output_tokens=output_tokens
    )


def test_output_zero_guard_requires_packed_decode() -> None:
    metadata = _metadata(4)
    assert not _can_skip_gdn_core_output_zero(
        enable_packed_recurrent_decode=False,
        attn_metadata=metadata,
        qkvz=torch.empty(4, 16),
        core_attn_out=torch.empty(4, 2, 8),
    )
