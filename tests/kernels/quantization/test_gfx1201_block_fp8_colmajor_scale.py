# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for the opt-in gfx1201 activation-scale relayout guard."""

import torch

from vllm.model_executor.layers.quantization.utils import fp8_utils


def _run(scale: torch.Tensor, *, m: int, n: int, k: int) -> torch.Tensor:
    return fp8_utils._maybe_materialize_gfx1201_colmajor_a_scale(
        scale,
        M=m,
        N=n,
        K=k,
        block_n=128,
        block_k=128,
    )


def test_colmajor_a_scale_is_strictly_opt_in(monkeypatch) -> None:
    monkeypatch.setattr(fp8_utils, "_ENABLE_GFX1201_COLMAJOR_A_SCALE", False)
    scale = torch.arange(512 * 40, dtype=torch.float32).view(512, 40)

    assert _run(scale, m=512, n=8192, k=5120) is scale


def test_colmajor_a_scale_materializes_only_measured_points(monkeypatch) -> None:
    monkeypatch.setattr(fp8_utils, "_ENABLE_GFX1201_COLMAJOR_A_SCALE", True)
    scale = torch.arange(512 * 40, dtype=torch.float32).view(512, 40)

    result = _run(scale, m=512, n=8192, k=5120)
    assert result.shape == scale.shape
    assert result.stride() == (1, 512)
    assert result.data_ptr() != scale.data_ptr()
    torch.testing.assert_close(result, scale, rtol=0, atol=0)

    # The measured M=4608 regression and unknown matrix shapes retain the
    # producer's original row-major tensor.
    scale_4608 = torch.empty((4608, 40), dtype=torch.float32)
    assert _run(scale_4608, m=4608, n=8192, k=5120) is scale_4608
    assert _run(scale, m=512, n=4096, k=5120) is scale


def test_colmajor_a_scale_reuses_matching_producer_layout(monkeypatch) -> None:
    monkeypatch.setattr(fp8_utils, "_ENABLE_GFX1201_COLMAJOR_A_SCALE", True)
    row = torch.arange(512 * 40, dtype=torch.float32).view(512, 40)
    column = row.T.contiguous().T

    assert column.stride() == (1, 512)
    assert _run(column, m=512, n=8192, k=5120) is column


def test_colmajor_a_scale_rejects_nonstandard_strides(monkeypatch) -> None:
    monkeypatch.setattr(fp8_utils, "_ENABLE_GFX1201_COLMAJOR_A_SCALE", True)
    storage = torch.empty((512, 80), dtype=torch.float32)
    scale = storage[:, ::2]

    assert scale.shape == (512, 40)
    assert not scale.is_contiguous()
    assert _run(scale, m=512, n=8192, k=5120) is scale
