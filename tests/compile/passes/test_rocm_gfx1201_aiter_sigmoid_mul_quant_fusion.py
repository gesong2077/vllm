# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch._inductor.pattern_matcher as pm
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._subclasses.fake_tensor import FakeTensorMode

import vllm._aiter_ops as aiter_ops
from vllm.compilation.passes.fusion import (
    rocm_gfx1201_aiter_sigmoid_mul_quant_fusion as fusion,
)
from vllm.compilation.passes.fusion.matcher_utils import MatcherQuantFP8
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform


def _set_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_in: bool = True,
    gfx1201: bool = True,
) -> list[str]:
    imports: list[str] = []
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    rocm_module = ModuleType("vllm.platforms.rocm")
    rocm_module.__dict__["on_gfx1201"] = lambda: gfx1201
    rocm_module.__dict__["on_mi3xx"] = lambda: False
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm_module)
    monkeypatch.setattr(aiter_ops, "IS_AITER_FOUND", True)
    monkeypatch.setattr(aiter_ops.envs, "VLLM_ROCM_USE_AITER", True)
    monkeypatch.setattr(
        aiter_ops.envs,
        "VLLM_ROCM_GFX1201_FUSED_ATTN_GATE_QUANT",
        opt_in,
    )

    def import_module(name: str):
        imports.append(name)
        return SimpleNamespace(fused_sigmoid_mul_fp8_group_quant=object())

    monkeypatch.setattr(aiter_ops.importlib, "import_module", import_module)
    return imports


def test_probe_is_default_off_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    imports = _set_probe(monkeypatch, opt_in=False)
    assert not aiter_ops._probe_gfx1201_aiter_sigmoid_mul_quant()
    assert imports == []


def test_probe_requires_gfx1201(monkeypatch: pytest.MonkeyPatch) -> None:
    imports = _set_probe(monkeypatch, gfx1201=False)
    assert not aiter_ops._probe_gfx1201_aiter_sigmoid_mul_quant()
    assert imports == []


def test_probe_accepts_exported_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    imports = _set_probe(monkeypatch)
    assert aiter_ops._probe_gfx1201_aiter_sigmoid_mul_quant()
    assert imports == ["aiter.ops.triton.quant"]


def test_registration_is_narrow_and_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registrations: list[dict] = []
    monkeypatch.setattr(
        aiter_ops, "GFX1201_AITER_SIGMOID_MUL_QUANT_AVAILABLE", True
    )
    monkeypatch.setattr(
        aiter_ops, "_GFX1201_AITER_SIGMOID_MUL_QUANT_REGISTERED", False
    )
    monkeypatch.setattr(
        aiter_ops,
        "direct_register_custom_op",
        lambda **kwargs: registrations.append(kwargs),
    )
    aiter_ops._register_gfx1201_aiter_sigmoid_mul_quant_op()
    aiter_ops._register_gfx1201_aiter_sigmoid_mul_quant_op()
    assert [item["op_name"] for item in registrations] == [
        "rocm_aiter_sigmoid_mul_fp8_group_quant"
    ]


def test_qwen_shape_guard() -> None:
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        num_attention_heads=24,
        head_dim=256,
        attn_output_gate=True,
    )
    config = VllmConfig()
    config.model_config = SimpleNamespace(hf_text_config=text)
    config.parallel_config.tensor_parallel_size = 2
    assert fusion._is_exact_qwen_tp2_config(config)

    config.parallel_config.tensor_parallel_size = 1
    assert not fusion._is_exact_qwen_tp2_config(config)


def test_impl_forwards_native_fp8_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = {}
    quant_module = ModuleType("aiter.ops.triton.quant")

    def fused_kernel(*args, **kwargs):
        captured.update(kwargs)
        return "q", "s"

    quant_module.__dict__["fused_sigmoid_mul_fp8_group_quant"] = fused_kernel
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.quant", quant_module)
    from vllm.model_executor.layers.quantization.utils import quant_utils

    monkeypatch.setattr(quant_utils, "get_fp8_min_max", lambda: (-448.0, 448.0))
    result = aiter_ops._rocm_gfx1201_aiter_sigmoid_mul_fp8_group_quant_impl(
        "output_q", "output_s", object(), object(), 128
    )
    assert result is None
    assert captured == {
        "group_size": 128,
        "eps": 1e-10,
        "out_dtype": aiter_ops.FP8_DTYPE,
        "fp8_min": -448.0,
        "fp8_max": 448.0,
        "out_q": "output_q",
        "out_s": "output_s",
    }


def _ensure_test_op_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    if hasattr(torch.ops.vllm, "rocm_aiter_sigmoid_mul_fp8_group_quant"):
        return
    monkeypatch.setattr(
        aiter_ops, "GFX1201_AITER_SIGMOID_MUL_QUANT_AVAILABLE", True
    )
    monkeypatch.setattr(
        aiter_ops, "_GFX1201_AITER_SIGMOID_MUL_QUANT_REGISTERED", False
    )
    aiter_ops._register_gfx1201_aiter_sigmoid_mul_quant_op()


def test_fake_mutating_op_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    _ensure_test_op_registered(monkeypatch)
    with FakeTensorMode():
        x = torch.empty(3, 3072, device="cuda", dtype=torch.bfloat16)
        gate = torch.empty_like(x)
        output_q = torch.empty_like(x, dtype=aiter_ops.FP8_DTYPE)
        output_s = torch.empty(3, 24, device="cuda", dtype=torch.float32)
        result = torch.ops.vllm.rocm_aiter_sigmoid_mul_fp8_group_quant(
            output_q, output_s, x, gate, 128
        )
    assert result is None


@pytest.mark.parametrize("noncontiguous_gate", [False, True])
def test_pattern_replaces_sigmoid_mul_native_quant(
    monkeypatch: pytest.MonkeyPatch,
    noncontiguous_gate: bool,
) -> None:
    _ensure_test_op_registered(monkeypatch)
    config = VllmConfig()
    config.model_config = SimpleNamespace(dtype=torch.bfloat16)

    with (
        set_current_vllm_config(config),
        torch._guards.tracing(None),
        FakeTensorMode(),
    ):
        quant_matcher = MatcherQuantFP8(
            kFp8Dynamic128Sym,
            enabled=True,
            match_rocm_aiter=False,
        )

        def attention_epilogue(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return quant_matcher(attn_output * torch.sigmoid(gate))

        patterns = PatternMatcherPass(pass_name="test_gfx1201_attn_gate_quant")
        fusion.Gfx1201AiterSigmoidMulFp8GroupQuantPattern().register(patterns)
        x = torch.empty(7, 3072, device="cuda", dtype=torch.bfloat16)
        gate = (
            torch.empty_strided(
                (7, 3072),
                (4096, 1),
                device="cuda",
                dtype=torch.bfloat16,
            )
            if noncontiguous_gate
            else torch.empty_like(x)
        )
        graph_module = pm.fwd_only(attention_epilogue, [x, gate])

        expected_matches = 0 if noncontiguous_gate else 1
        assert patterns.apply(graph_module.graph) == expected_matches
        fused_op = fusion._get_fused_op()
        assert sum(
            node.op == "call_function" and node.target == fused_op
            for node in graph_module.graph.nodes
        ) == expected_matches
