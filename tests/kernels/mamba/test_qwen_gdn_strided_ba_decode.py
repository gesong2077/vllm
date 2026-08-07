# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only guard tests for the opt-in gfx1201 strided GDN BA path."""

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm import envs
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _can_use_gfx1201_strided_gdn_ba_decode,
)


def test_strided_ba_decode_opt_in_defaults_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "VLLM_ROCM_GFX1201_STRIDED_GDN_BA_DECODE"
    monkeypatch.delenv(name, raising=False)
    assert not envs.VLLM_ROCM_GFX1201_STRIDED_GDN_BA_DECODE
    monkeypatch.setenv(name, "1")
    assert envs.VLLM_ROCM_GFX1201_STRIDED_GDN_BA_DECODE


def test_custom_op_keeps_fallback_buffers_and_core_mutation_in_graph() -> None:
    """The fast path may leave dead fallback buffers unwritten, by contract."""

    def invoke(
        mixed_qkv: torch.Tensor,
        ba: torch.Tensor,
        core_attn_out: torch.Tensor,
    ) -> torch.Tensor:
        materialized_b = torch.empty(
            (mixed_qkv.shape[0], 24), dtype=ba.dtype, device=ba.device
        )
        materialized_a = torch.empty_like(materialized_b)
        torch.ops.vllm.qwen_gdn_attention_core_packed_ba(
            mixed_qkv,
            ba,
            materialized_b,
            materialized_a,
            core_attn_out,
            layer_name="model.layers.0.linear_attn",
        )
        return core_attn_out

    mixed_qkv = torch.empty_strided(
        (4, 5120), (8192, 1), dtype=torch.bfloat16, device="meta"
    )
    ba = torch.empty_strided(
        (4, 48), (48, 1), dtype=torch.bfloat16, device="meta"
    )
    core_attn_out = torch.empty_strided(
        (4, 24, 128),
        (3072, 128, 1),
        dtype=torch.bfloat16,
        device="meta",
    )
    graph = make_fx(invoke, tracing_mode="fake")(
        mixed_qkv, ba, core_attn_out
    ).graph
    op = torch.ops.vllm.qwen_gdn_attention_core_packed_ba.default
    op_nodes = [node for node in graph.nodes if node.target == op]
    assert len(op_nodes) == 1
    op_node = op_nodes[0]
    assert op_node.args[2].target == torch.ops.aten.empty.memory_format
    assert op_node.args[3].target == torch.ops.aten.empty_like.default
    assert str(op._schema).count("!") == 3


def _inputs(tokens: int = 4):
    with FakeTensorMode():
        mixed_qkv = torch.empty_strided(
            (tokens, 5120),
            (8192, 1),
            dtype=torch.bfloat16,
            device="cuda",
        )
        ba = torch.empty_strided(
            (tokens, 48),
            (48, 1),
            dtype=torch.bfloat16,
            device="cuda",
        )
        core_attn_out = torch.empty_strided(
            (tokens, 24, 128),
            (3072, 128, 1),
            dtype=torch.bfloat16,
            device="cuda",
        )
        state_indices = torch.empty(tokens, dtype=torch.int32, device="cuda")
        query_start = torch.empty(tokens + 1, dtype=torch.int32, device="cuda")
    metadata = SimpleNamespace(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=tokens,
        num_decode_tokens=tokens,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        num_actual_tokens=tokens,
        spec_sequence_masks=None,
        num_accepted_tokens=None,
        non_spec_state_indices_tensor=state_indices,
        non_spec_query_start_loc=query_start,
    )
    return mixed_qkv, ba, core_attn_out, metadata


def _can_use(
    *,
    tokens: int = 4,
    metadata_change: dict | None = None,
    static_change: dict | None = None,
    tensor_change: dict | None = None,
) -> bool:
    mixed_qkv, ba, core_attn_out, metadata = _inputs(tokens)
    for name, value in (metadata_change or {}).items():
        setattr(metadata, name, value)
    tensors = {
        "mixed_qkv": mixed_qkv,
        "ba": ba,
        "core_attn_out": core_attn_out,
    }
    tensors.update(tensor_change or {})
    static = {
        "enabled": True,
        "num_spec": 0,
        "gqa_interleaved_layout": False,
        "disable_tp_for_ba_proj": False,
        "enable_packed_recurrent_decode": True,
        "tp_size": 2,
        "num_k_heads": 16,
        "num_v_heads": 48,
        "head_k_dim": 128,
        "head_v_dim": 128,
    }
    static.update(static_change or {})
    return _can_use_gfx1201_strided_gdn_ba_decode(
        **static,
        attn_metadata=metadata,
        **tensors,
    )


def test_exact_qwen36_tp2_pure_decode_contract_is_accepted() -> None:
    assert _can_use()


@pytest.mark.parametrize(
    "static_change",
    [
        {"enabled": False},
        {"num_spec": 3},
        {"gqa_interleaved_layout": True},
        {"disable_tp_for_ba_proj": True},
        {"enable_packed_recurrent_decode": False},
        {"tp_size": 1},
        {"num_k_heads": 8},
        {"num_v_heads": 32},
        {"head_k_dim": 256},
        {"head_v_dim": 256},
    ],
)
def test_static_model_guard_fails_closed(static_change: dict) -> None:
    assert not _can_use(static_change=static_change)


@pytest.mark.parametrize(
    "metadata_change",
    [
        {"num_prefills": 1},
        {"num_prefill_tokens": 1},
        {"num_decodes": 3},
        {"num_decode_tokens": 3},
        {"num_spec_decodes": 1},
        {"num_spec_decode_tokens": 4},
        {"num_actual_tokens": 3},
        {"spec_sequence_masks": object()},
        {"num_accepted_tokens": object()},
        {"non_spec_state_indices_tensor": None},
        {"non_spec_query_start_loc": None},
    ],
)
def test_prefill_mixed_spec_and_partial_metadata_fall_back(
    metadata_change: dict,
) -> None:
    assert not _can_use(metadata_change=metadata_change)


def test_projection_and_output_layouts_are_exact() -> None:
    with FakeTensorMode():
        contiguous_qkv = torch.empty(
            (4, 5120), dtype=torch.bfloat16, device="cuda"
        )
        wrong_ba = torch.empty_strided(
            (4, 48), (96, 1), dtype=torch.bfloat16, device="cuda"
        )
        fp16_out = torch.empty_strided(
            (4, 24, 128),
            (3072, 128, 1),
            dtype=torch.float16,
            device="cuda",
        )

    assert not _can_use(tensor_change={"mixed_qkv": contiguous_qkv})
    assert not _can_use(tensor_change={"ba": wrong_ba})
    assert not _can_use(tensor_change={"core_attn_out": fp16_out})
