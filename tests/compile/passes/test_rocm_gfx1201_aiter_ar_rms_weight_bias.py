# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only guards for the opt-in gfx1201 raw-Gemma gamma rewrite."""

from types import SimpleNamespace

import pytest
import torch

import vllm.envs as envs
import vllm.compilation.passes.fusion.allreduce_rms_fusion as ar_fusion
from vllm import _aiter_ops


def _make_gamma_graph(*, bias: float = 1.0, hidden: int = 5120):
    graph = torch.fx.Graph()
    input_ = graph.placeholder("input")
    residual = graph.placeholder("residual")
    raw = graph.placeholder("raw_weight")
    input_.meta["val"] = torch.empty(1, hidden, dtype=torch.bfloat16)
    residual.meta["val"] = torch.empty(1, hidden, dtype=torch.bfloat16)
    raw.meta["val"] = torch.empty(hidden, dtype=torch.bfloat16)

    weight_f32 = graph.call_function(
        torch.ops.aten._to_copy.default,
        (raw,),
        {"dtype": torch.float32},
    )
    weight_f32.meta["val"] = torch.empty(hidden, dtype=torch.float32)
    add = graph.call_function(torch.ops.aten.add.Tensor, (weight_f32, bias))
    add.meta["val"] = torch.empty(hidden, dtype=torch.float32)
    gamma = graph.call_function(
        torch.ops.aten._to_copy.default,
        (add,),
        {"dtype": torch.bfloat16},
    )
    gamma.meta["val"] = torch.empty(hidden, dtype=torch.bfloat16)
    return graph, input_, residual, raw, gamma


def test_weight_bias_env_is_default_off(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(
        "VLLM_ROCM_GFX1201_AITER_AR_RMS_WEIGHT_BIAS_1", raising=False
    )
    assert not envs.VLLM_ROCM_GFX1201_AITER_AR_RMS_WEIGHT_BIAS_1


def test_extract_raw_gemma_gamma_requires_exact_rounding_chain():
    _, _, _, raw, gamma = _make_gamma_graph()
    extracted = ar_fusion._extract_raw_gemma_gamma_weight(gamma)
    assert extracted is not None and extracted[0] is raw

    _, _, _, _, wrong_bias = _make_gamma_graph(bias=2.0)
    assert ar_fusion._extract_raw_gemma_gamma_weight(wrong_bias) is None

    _, _, _, _, wrong_hidden = _make_gamma_graph(hidden=4096)
    assert ar_fusion._extract_raw_gemma_gamma_weight(wrong_hidden) is None


def test_rewrite_retargets_op_and_deletes_only_gamma_chain(
    monkeypatch: pytest.MonkeyPatch,
):
    def old_op(*args):
        return args

    def weight_bias_1_op(*args):
        return args

    graph, input_, residual, raw, gamma = _make_gamma_graph()
    fused = graph.call_function(old_op, (input_, residual, gamma, 1e-6, 128))
    graph.output(fused)
    monkeypatch.setattr(
        ar_fusion,
        "_get_aiter_weight_bias_1_op_pairs",
        lambda: {old_op: weight_bias_1_op},
    )

    assert ar_fusion._rewrite_gfx1201_gemma_weight_bias_1(graph) == 1
    assert fused.target is weight_bias_1_op
    assert fused.args[2] is raw
    assert raw in graph.nodes
    assert gamma not in graph.nodes
    assert not any(
        str(node.target) in ar_fusion._GEMMA_GAMMA_ADD_TARGETS
        for node in graph.nodes
    )
    graph.lint()


def test_exact_qwen36_config_guard():
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        num_attention_heads=24,
        head_dim=256,
        linear_num_value_heads=48,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architectures=["Qwen3_5ForConditionalGeneration"],
            hf_text_config=text,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
    )
    assert ar_fusion._is_exact_qwen36_27b_tp2_config(config)
    config.parallel_config.tensor_parallel_size = 1
    assert not ar_fusion._is_exact_qwen36_27b_tp2_config(config)
    config.parallel_config.tensor_parallel_size = 2
    text.hidden_size = 4096
    assert not ar_fusion._is_exact_qwen36_27b_tp2_config(config)


def test_runtime_contract_requires_graph_tp2_and_strided_z(
    monkeypatch: pytest.MonkeyPatch,
):
    import vllm.platforms.rocm as rocm_platform

    monkeypatch.setattr(
        envs, "VLLM_ROCM_GFX1201_AITER_AR_RMS_WEIGHT_BIAS_1", True
    )
    monkeypatch.setattr(envs, "VLLM_ROCM_GFX1201_GDN_STRIDED_Z", True)
    monkeypatch.setattr(rocm_platform, "on_gfx1201", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)

    input_ = torch.empty(1, 5120, dtype=torch.bfloat16)
    residual = torch.empty_like(input_)
    weight = torch.empty(5120, dtype=torch.bfloat16)
    ca = SimpleNamespace(
        world_size=2,
        fused_ar_rms_per_group_quant_weight_bias_1=lambda *args, **kwargs: None,
    )
    contract = _aiter_ops._is_gfx1201_ar_rms_weight_bias_1_contract
    assert contract(input_, residual, weight, 128, ca)

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    assert not contract(input_, residual, weight, 128, ca)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    ca.world_size = 4
    assert not contract(input_, residual, weight, 128, ca)
    ca.world_size = 2
    monkeypatch.setattr(envs, "VLLM_ROCM_GFX1201_GDN_STRIDED_Z", False)
    assert not contract(input_, residual, weight, 128, ca)
