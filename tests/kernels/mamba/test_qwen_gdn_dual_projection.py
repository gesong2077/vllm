# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Guards and correctness for the opt-in gfx1201 GDN dual projection."""

from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from vllm import envs
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as gdn
from vllm.platforms import current_platform


def test_dual_projection_opt_in_defaults_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    name = "VLLM_ROCM_GFX1201_GDN_DUAL_PROJECTION"
    monkeypatch.delenv(name, raising=False)
    assert not envs.VLLM_ROCM_GFX1201_GDN_DUAL_PROJECTION
    monkeypatch.setenv(name, "1")
    assert envs.VLLM_ROCM_GFX1201_GDN_DUAL_PROJECTION


def _construction_inputs():
    with FakeTensorMode():
        q_weight = torch.empty(
            (8192, 5120), dtype=torch.float8_e4m3fn, device="cuda"
        )
        q_scale = torch.empty((64, 40), dtype=torch.float32, device="cuda")
        ba_weight = torch.empty(
            (48, 5120), dtype=torch.bfloat16, device="cuda"
        )
    q_kernel = SimpleNamespace(
        quant_fp8=lambda *args, **kwargs: None,
        apply_block_scaled_mm=lambda **kwargs: None,
        use_triton=True,
    )
    q_method = SimpleNamespace(
        block_quant=True,
        weight_block_size=(128, 128),
        fp8_linear=q_kernel,
    )
    # The production check deliberately requires the unquantized class name.
    unquantized_type = type("UnquantizedLinearMethod", (), {})
    qkvz_proj = SimpleNamespace(
        quant_method=q_method,
        weight=q_weight,
        weight_scale_inv=q_scale,
        bias=None,
    )
    ba_proj = SimpleNamespace(
        quant_method=unquantized_type(), weight=ba_weight, bias=None
    )
    config = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
    )
    return config, qkvz_proj, ba_proj


def _can_construct(
    monkeypatch: pytest.MonkeyPatch,
    **change,
) -> bool:
    monkeypatch.setattr(gdn, "_gfx1201_gdn_dual_projection_enabled", lambda: True)
    config, qkvz_proj, ba_proj = _construction_inputs()
    args = {
        "config": config,
        "num_spec": 0,
        "gqa_interleaved_layout": False,
        "tp_size": 2,
        "num_k_heads": 16,
        "num_v_heads": 48,
        "head_k_dim": 128,
        "head_v_dim": 128,
        "qkvz_proj": qkvz_proj,
        "ba_proj": ba_proj,
    }
    args.update(change)
    return gdn._can_construct_gfx1201_gdn_dual_projection(**args)


def test_exact_qwen36_tp2_construction_contract_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _can_construct(monkeypatch)


@pytest.mark.parametrize(
    "change",
    [
        {"num_spec": 3},
        {"gqa_interleaved_layout": True},
        {"tp_size": 1},
        {"num_k_heads": 8},
        {"num_v_heads": 32},
        {"head_k_dim": 256},
        {"head_v_dim": 256},
    ],
)
def test_static_model_guard_fails_closed(
    monkeypatch: pytest.MonkeyPatch, change: dict
) -> None:
    assert not _can_construct(monkeypatch, **change)


def test_custom_op_has_two_functional_outputs_in_graph() -> None:
    def invoke(
        hidden: torch.Tensor,
        q_activation: torch.Tensor,
        q_activation_scale: torch.Tensor,
    ):
        return torch.ops.vllm.qwen_gdn_dual_projection(
            hidden,
            q_activation,
            q_activation_scale,
            layer_name="model.layers.0.linear_attn",
        )

    with FakeTensorMode():
        hidden = torch.empty(
            (1, 5120), dtype=torch.bfloat16, device="cuda"
        )
        q_activation = torch.empty(
            (1, 5120), dtype=torch.float8_e4m3fn, device="cuda"
        )
        q_activation_scale = torch.empty(
            (1, 40), dtype=torch.float32, device="cuda"
        )
    graph = make_fx(invoke, tracing_mode="fake")(
        hidden, q_activation, q_activation_scale
    ).graph
    op = torch.ops.vllm.qwen_gdn_dual_projection.default
    nodes = [node for node in graph.nodes if node.target == op]
    assert len(nodes) == 1
    assert str(op._schema).count("!") == 0


def _production_op_available() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1201

    return bool(
        on_gfx1201()
        and hasattr(torch.ops, "_rocm_C")
        and hasattr(torch.ops._rocm_C, "gfx1201_gdn_dual_projection")
    )


@pytest.mark.skipif(
    not _production_op_available(),
    reason="requires the rebuilt gfx1201 dual-projection operator",
)
@pytest.mark.parametrize("pattern", ["random", "extreme", "nonfinite"])
@torch.inference_mode()
def test_production_dual_projection_matches_existing_kernels(pattern: str) -> None:
    from vllm import _custom_ops as ops
    from vllm.utils.platform_utils import num_compute_units

    torch.manual_seed(7301)
    fp8 = torch.float8_e4m3fn
    q_weight = torch.randint(
        -4, 5, (8192, 5120), dtype=torch.int8, device="cuda"
    ).to(fp8)
    q_activation = torch.randint(
        -4, 5, (1, 5120), dtype=torch.int8, device="cuda"
    ).to(fp8)
    q_activation_scale = (
        torch.rand((1, 40), dtype=torch.float32, device="cuda") * 0.03
        + 0.001
    )
    q_weight_scale = (
        torch.rand((64, 40), dtype=torch.float32, device="cuda") * 0.03
        + 0.001
    )
    hidden = torch.randn((1, 5120), dtype=torch.bfloat16, device="cuda")
    ba_weight = torch.randn(
        (48, 5120), dtype=torch.bfloat16, device="cuda"
    )

    if pattern == "extreme":
        values = torch.tensor(
            [2.0**-12, 2.0**-5, 1.0, 2.0**4],
            dtype=torch.float32,
            device="cuda",
        )
        q_activation_scale.copy_(values[torch.arange(40, device="cuda") % 4])
        q_weight_scale.copy_(
            values[torch.arange(64 * 40, device="cuda") % 4].view(64, 40)
        )
    elif pattern == "nonfinite":
        q_activation_scale[0, 0] = torch.nan
        q_activation_scale[0, 1] = torch.inf
        hidden[0, 0] = torch.nan
        hidden[0, 1] = torch.inf

    q_reference = ops.wvSplitKQBlock(
        q_weight,
        q_activation,
        torch.bfloat16,
        q_activation_scale,
        q_weight_scale,
        num_compute_units(),
    )
    ba_reference = ops.wvSplitK(
        ba_weight, hidden, num_compute_units()
    )
    q_output = torch.empty_like(q_reference)
    ba_output = torch.empty_like(ba_reference)
    ops.gfx1201_gdn_dual_projection(
        q_weight,
        q_activation,
        q_activation_scale,
        q_weight_scale,
        hidden,
        ba_weight,
        q_output,
        ba_output,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(q_output, q_reference, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        ba_output, ba_reference, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.skipif(
    not _production_op_available(),
    reason="requires the rebuilt gfx1201 dual-projection operator",
)
@torch.inference_mode()
def test_production_dual_projection_hip_graph_capture() -> None:
    from vllm import _custom_ops as ops

    fp8 = torch.float8_e4m3fn
    q_weight = torch.zeros((8192, 5120), dtype=fp8, device="cuda")
    q_activation = torch.zeros((1, 5120), dtype=fp8, device="cuda")
    q_activation_scale = torch.ones((1, 40), device="cuda")
    q_weight_scale = torch.ones((64, 40), device="cuda")
    hidden = torch.zeros((1, 5120), dtype=torch.bfloat16, device="cuda")
    ba_weight = torch.zeros((48, 5120), dtype=torch.bfloat16, device="cuda")
    q_output = torch.empty((1, 8192), dtype=torch.bfloat16, device="cuda")
    ba_output = torch.empty((1, 48), dtype=torch.bfloat16, device="cuda")

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ops.gfx1201_gdn_dual_projection(
            q_weight,
            q_activation,
            q_activation_scale,
            q_weight_scale,
            hidden,
            ba_weight,
            q_output,
            ba_output,
        )
    graph.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(q_output) == 0
    assert torch.count_nonzero(ba_output) == 0
