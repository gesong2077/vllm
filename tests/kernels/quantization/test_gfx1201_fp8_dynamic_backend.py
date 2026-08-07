# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatch tests for gfx1201 Dense-FP8 projection capabilities."""

import pytest

import vllm.envs as envs
import vllm.platforms.rocm as rocm_platform
from vllm._aiter_ops import rocm_aiter_ops


GEMMA4_TP2_PROJECTIONS = [
    (8192, 5376),
    (10240, 5376),
    (5376, 4096),
    (5376, 8192),
    (21504, 5376),
    (5376, 10752),
]


@pytest.mark.parametrize(("n", "k"), GEMMA4_TP2_PROJECTIONS)
def test_gfx1201_preshuffled_fp8_capability_is_shape_based(
    monkeypatch: pytest.MonkeyPatch, n: int, k: int
) -> None:
    monkeypatch.setenv("VLLM_ROCM_GFX1201_AITER_PRESHUFFLED_FP8", "1")
    monkeypatch.setattr(rocm_platform, "on_gfx1201", lambda: True)

    assert envs.VLLM_ROCM_GFX1201_AITER_PRESHUFFLED_FP8
    assert rocm_aiter_ops.is_gfx1201_preshuffled_ptpc_fp8_shape_tuned(n, k)


def test_gfx1201_preshuffled_fp8_rejects_unknown_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_ROCM_GFX1201_AITER_PRESHUFFLED_FP8", "1")
    monkeypatch.setattr(rocm_platform, "on_gfx1201", lambda: True)

    assert not rocm_aiter_ops.is_gfx1201_preshuffled_ptpc_fp8_shape_tuned(
        12288, 5376
    )


def test_gfx1201_preshuffled_fp8_capability_can_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VLLM_ROCM_GFX1201_AITER_PRESHUFFLED_FP8", "0")
    monkeypatch.setattr(rocm_platform, "on_gfx1201", lambda: True)

    assert not rocm_aiter_ops.is_gfx1201_preshuffled_ptpc_fp8_shape_tuned(
        10240, 5376
    )
