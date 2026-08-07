# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.logits_processor import LogitsProcessor


def _lm_head(vocab_start: int = 10, num_padding: int = 2):
    return SimpleNamespace(
        shard_indices=SimpleNamespace(
            org_vocab_start_index=vocab_start,
            num_org_vocab_padding=num_padding,
        )
    )


def test_get_top_tokens_from_local_logits_tp1(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    monkeypatch.setattr(
        "vllm.model_executor.layers.logits_processor."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    processor = LogitsProcessor(vocab_size=16)
    logits = torch.tensor([[0.0, 3.0, 1.0, 99.0, 100.0]])

    # The last two entries are padding and must not win the argmax.
    assert processor.get_top_tokens_from_local_logits(
        _lm_head(), logits
    ).tolist() == [11]


def test_get_top_tokens_from_local_logits_rejects_negative_scale(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    monkeypatch.setattr(
        "vllm.model_executor.layers.logits_processor."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    processor = LogitsProcessor(vocab_size=16, scale=-1.0)
    with pytest.raises(ValueError, match="non-positive"):
        processor.get_top_tokens_from_local_logits(
            _lm_head(num_padding=0), torch.zeros(1, 5)
        )


def test_get_top_tokens_from_local_candidates_tp1(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
):
    monkeypatch.setattr(
        "vllm.model_executor.layers.logits_processor."
        "get_tensor_model_parallel_world_size",
        lambda: 1,
    )
    processor = LogitsProcessor(vocab_size=16)
    candidate_logits = torch.tensor([[1.0, 9.0, 3.0], [7.0, 2.0, 4.0]])
    candidate_indices = torch.tensor([[4, 2, 0], [1, 3, 5]])

    assert processor.get_top_tokens_from_local_candidates(
        _lm_head(num_padding=0), candidate_logits, candidate_indices
    ).tolist() == [12, 11]
