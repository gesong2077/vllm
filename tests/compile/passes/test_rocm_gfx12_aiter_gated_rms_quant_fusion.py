# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch._inductor.pattern_matcher as pm
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._subclasses.fake_tensor import FakeTensorMode

import vllm._aiter_ops as aiter_ops
from vllm.compilation.passes.fusion import (
    rocm_gfx12_aiter_gated_rms_quant_fusion as gated_fusion,
)
from vllm.compilation.passes.fusion.matcher_utils import (
    MatcherQuantFP8,
    MatcherRMSNormGated,
)
from vllm.compilation.passes.vllm_inductor_pass import (
    _fx_view_to_reshape,
)
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform


def _set_probe_gates(
    monkeypatch: pytest.MonkeyPatch,
    *,
    is_rocm: bool = True,
    is_gfx12: bool = True,
    is_mi3xx: bool = False,
    aiter_found: bool = True,
    env_enabled: bool = True,
) -> list[str]:
    imports: list[str] = []
    monkeypatch.setattr(current_platform, "is_rocm", lambda: is_rocm)
    rocm_module = ModuleType("vllm.platforms.rocm")
    rocm_module.__dict__["on_gfx12x"] = lambda: is_gfx12
    rocm_module.__dict__["on_mi3xx"] = lambda: is_mi3xx
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm_module)
    monkeypatch.setattr(aiter_ops, "IS_AITER_FOUND", aiter_found)
    monkeypatch.setattr(
        aiter_ops.envs,
        "VLLM_ROCM_USE_AITER",
        env_enabled,
        raising=False,
    )

    def import_module(name: str):
        imports.append(name)
        return SimpleNamespace(fused_rms_gated_fp8_group_quant=object())

    monkeypatch.setattr(aiter_ops.importlib, "import_module", import_module)
    return imports


def test_gfx12_gated_probe_enabled(monkeypatch: pytest.MonkeyPatch):
    imports = _set_probe_gates(monkeypatch)
    assert aiter_ops._probe_gfx12_aiter_gated_rms_quant()
    assert imports == ["aiter.ops.triton.quant"]


@pytest.mark.parametrize(
    "disabled_gate",
    ["is_rocm", "is_gfx12", "aiter_found", "env_enabled"],
)
def test_gfx12_gated_probe_requires_every_gate(
    monkeypatch: pytest.MonkeyPatch, disabled_gate: str
):
    gates = {
        "is_rocm": True,
        "is_gfx12": True,
        "aiter_found": True,
        "env_enabled": True,
    }
    gates[disabled_gate] = False
    imports = _set_probe_gates(monkeypatch, **gates)
    assert not aiter_ops._probe_gfx12_aiter_gated_rms_quant()
    assert imports == []


def test_gfx12_gated_probe_handles_missing_kernel(monkeypatch: pytest.MonkeyPatch):
    _set_probe_gates(monkeypatch)

    def missing_module(name: str):
        raise ImportError(name)

    monkeypatch.setattr(aiter_ops.importlib, "import_module", missing_module)
    assert not aiter_ops._probe_gfx12_aiter_gated_rms_quant()


def test_gfx12_gated_probe_defers_to_full_aiter_on_mixed_arch(
    monkeypatch: pytest.MonkeyPatch,
):
    imports = _set_probe_gates(monkeypatch, is_mi3xx=True)
    assert not aiter_ops._probe_gfx12_aiter_gated_rms_quant()
    assert imports == []


def test_gfx12_gated_probe_handles_old_aiter(monkeypatch: pytest.MonkeyPatch):
    _set_probe_gates(monkeypatch)

    def old_module(_name: str):
        return SimpleNamespace()

    monkeypatch.setattr(
        aiter_ops.importlib,
        "import_module",
        old_module,
    )
    assert not aiter_ops._probe_gfx12_aiter_gated_rms_quant()


def test_gfx12_registration_is_single_op(monkeypatch: pytest.MonkeyPatch):
    registrations: list[dict] = []
    monkeypatch.setattr(
        aiter_ops,
        "GFX12_AITER_GATED_RMS_QUANT_AVAILABLE",
        True,
    )
    monkeypatch.setattr(
        aiter_ops,
        "_GFX12_AITER_GATED_RMS_QUANT_REGISTERED",
        False,
    )
    monkeypatch.setattr(
        aiter_ops,
        "direct_register_custom_op",
        lambda **kwargs: registrations.append(kwargs),
    )

    aiter_ops._register_gfx12_aiter_gated_rms_quant_op()
    aiter_ops._register_gfx12_aiter_gated_rms_quant_op()

    assert [item["op_name"] for item in registrations] == [
        "rocm_aiter_fused_rms_gated_fp8_group_quant"
    ]


def test_gfx12_registration_is_noop_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
):
    registrations = []
    monkeypatch.setattr(
        aiter_ops,
        "GFX12_AITER_GATED_RMS_QUANT_AVAILABLE",
        False,
    )
    monkeypatch.setattr(
        aiter_ops,
        "_GFX12_AITER_GATED_RMS_QUANT_REGISTERED",
        False,
    )
    monkeypatch.setattr(
        aiter_ops,
        "direct_register_custom_op",
        lambda **kwargs: registrations.append(kwargs),
    )

    aiter_ops._register_gfx12_aiter_gated_rms_quant_op()
    assert registrations == []


def test_gfx12_gated_impl_matches_native_scale_floor(
    monkeypatch: pytest.MonkeyPatch,
):
    captured = {}
    quant_module = ModuleType("aiter.ops.triton.quant")

    def fused_kernel(*args, **kwargs):
        captured.update(kwargs)
        return "quantized", "scales"

    quant_module.__dict__["fused_rms_gated_fp8_group_quant"] = fused_kernel
    monkeypatch.setitem(sys.modules, "aiter.ops.triton.quant", quant_module)

    from vllm.model_executor.layers.quantization.utils import quant_utils

    monkeypatch.setattr(quant_utils, "get_fp8_min_max", lambda: (-224.0, 224.0))
    result = aiter_ops._rocm_gfx12_aiter_fused_rms_gated_fp8_group_quant_impl(
        x=object(),
        weight=object(),
        bias=None,
        z=object(),
        eps=1e-6,
        norm_before_gate=True,
        activation="silu",
        group_size=128,
    )

    assert result == ("quantized", "scales")
    assert captured["fp8_min"] == -224.0
    assert captured["fp8_max"] == 224.0
    assert captured["fp8_min_scaling_factor"] == pytest.approx(1e-10 / 224.0)
    assert captured["round_output_to_input_dtype"] is True


def test_gfx12_pattern_matches_native_quant(monkeypatch: pytest.MonkeyPatch):
    quant_kwargs = {}

    class FakeQuantMatcher:
        def __init__(self, *args, **kwargs):
            quant_kwargs.update(kwargs)

    monkeypatch.setattr(gated_fusion, "MatcherQuantFP8", FakeQuantMatcher)
    monkeypatch.setattr(gated_fusion, "MatcherRMSNormGated", lambda epsilon: object())
    monkeypatch.setattr(gated_fusion, "_get_fused_op", object)

    gated_fusion.Gfx12AiterRMSNormGatedFp8GroupQuantPattern(
        epsilon=1e-6,
        num_heads=24,
        head_dim=128,
    )

    assert quant_kwargs == {"enabled": True, "match_rocm_aiter": False}


@pytest.mark.skipif(
    not aiter_ops.is_gfx12_aiter_gated_rms_quant_available(),
    reason="Requires gfx12 ROCm with the AITER gated quant kernel enabled",
)
@pytest.mark.parametrize("restore_head_shape", [False, True])
@pytest.mark.parametrize("noncontiguous_gate", [False, True])
def test_gfx12_pattern_matches_explicit_dynamic_token_reshape(
    restore_head_shape: bool,
    noncontiguous_gate: bool,
):
    """Reproduce the Qwen GDN reshape chain seen by Inductor.

    The model graph canonicalizes the merge as ``[num_tokens, hidden_dim]``.
    Keeping this regression test explicit prevents a pattern using literal
    ``-1`` from silently missing all GDN layers again.
    """
    num_heads, head_dim, num_tokens = 24, 128, 7
    hidden_dim = num_heads * head_dim
    config = VllmConfig(
        model_config=ModelConfig(dtype=torch.bfloat16),
        compilation_config=CompilationConfig(
            mode=CompilationMode.VLLM_COMPILE,
            custom_ops=["none", "+quant_fp8"],
        ),
    )

    with (
        set_current_vllm_config(config),
        torch._guards.tracing(None),
        FakeTensorMode(),
    ):
        rms_matcher = MatcherRMSNormGated(1e-6, enabled=False)
        quant_matcher = MatcherQuantFP8(
            kFp8Dynamic128Sym,
            enabled=True,
            match_rocm_aiter=False,
        )

        def qwen_gdn_output_projection(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x_flat = x.reshape(-1, head_dim)
            z_flat = z.reshape(-1, head_dim)
            normed = rms_matcher(x_flat, z_flat, weight)
            if restore_head_shape:
                normed = normed.reshape(num_tokens, num_heads, head_dim)
                merged = normed.flatten(-2).view(num_tokens, hidden_dim)
            else:
                merged = normed.reshape(num_tokens, hidden_dim)
            return quant_matcher(merged)

        patterns = PatternMatcherPass(pass_name="test_gfx12_gdn_fusion")
        gated_fusion.Gfx12AiterRMSNormGatedFp8GroupQuantPattern(
            epsilon=1e-6,
            num_heads=num_heads,
            head_dim=head_dim,
        ).register(patterns)

        x = torch.empty(
            num_tokens,
            num_heads,
            head_dim,
            device="cuda",
            dtype=torch.bfloat16,
        )
        if noncontiguous_gate:
            z = torch.empty_strided(
                (num_tokens, num_heads, head_dim),
                (8192, head_dim, 1),
                device="cuda",
                dtype=torch.bfloat16,
            )
        else:
            z = torch.empty_like(x)
        weight = torch.empty(head_dim, device="cuda", dtype=torch.bfloat16)
        graph_module = pm.fwd_only(qwen_gdn_output_projection, [x, z, weight])
        _fx_view_to_reshape(graph_module)

        assert patterns.apply(graph_module.graph) == 1
        fused_op = gated_fusion._get_fused_op()
        assert sum(
            node.op == "call_function" and node.target == fused_op
            for node in graph_module.graph.nodes
        ) == 1
