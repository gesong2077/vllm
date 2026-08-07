# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only dispatch tests for the opt-in gfx1201 AITER GDN prefill path."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import vllm._aiter_ops as aiter_ops
import vllm.envs as envs
import vllm.utils.torch_utils as torch_utils
import vllm.v1.attention.backends.utils as attention_utils
from tests.v1.attention.utils import (
    BatchSpec,
    create_common_attn_metadata,
)
from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as qwen_gdn
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    ChunkGatedDeltaRule,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.ubatch_utils import UBatchSlice, _make_metadata_with_slice


def _compatible_opt_vk(
    q,
    k,
    v,
    o,
    g,
    beta,
    initial_state,
    output_final_state,
    use_qk_l2norm_in_kernel,
    cu_seqlens,
    use_chunk_hip,
    use_chunk_flydsl,
    state_dtype,
    use_exp2,
    num_decodes,
    num_decode_tokens,
):
    del (
        q,
        k,
        v,
        o,
        g,
        beta,
        initial_state,
        output_final_state,
        use_qk_l2norm_in_kernel,
        cu_seqlens,
        use_chunk_hip,
        use_chunk_flydsl,
        state_dtype,
        use_exp2,
        num_decodes,
        num_decode_tokens,
    )


def _set_probe(
    monkeypatch: pytest.MonkeyPatch,
    *,
    opt_in: bool = True,
    gfx1201: bool = True,
    kernel=_compatible_opt_vk,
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
        "VLLM_ROCM_GFX1201_AITER_GDN_PREFILL",
        opt_in,
    )

    def import_module(name: str):
        imports.append(name)
        return SimpleNamespace(chunk_gated_delta_rule_opt_vk=kernel)

    monkeypatch.setattr(aiter_ops.importlib, "import_module", import_module)
    return imports


def test_env_defaults_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_GFX1201_AITER_GDN_PREFILL", raising=False)
    getter = envs.environment_variables["VLLM_ROCM_GFX1201_AITER_GDN_PREFILL"]
    assert getter() is False


def test_probe_is_narrow_and_requires_exact_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    imports = _set_probe(monkeypatch, opt_in=False)
    assert not aiter_ops._probe_gfx1201_aiter_gdn_prefill()
    assert imports == []

    imports = _set_probe(monkeypatch, gfx1201=False)
    assert not aiter_ops._probe_gfx1201_aiter_gdn_prefill()
    assert imports == []

    imports = _set_probe(monkeypatch, kernel=lambda q, k, v: None)
    assert not aiter_ops._probe_gfx1201_aiter_gdn_prefill()
    assert imports == ["aiter.ops.triton.gated_delta_net.gated_delta_rule"]

    imports = _set_probe(monkeypatch)
    assert aiter_ops._probe_gfx1201_aiter_gdn_prefill()
    assert imports == ["aiter.ops.triton.gated_delta_net.gated_delta_rule"]


def test_backend_auto_only_selects_narrow_aiter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(linear_key_head_dim=128)
    )
    monkeypatch.setattr(
        qwen_gdn.rocm_aiter_ops,
        "is_gfx1201_aiter_gdn_prefill_available",
        lambda: True,
    )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: False)

    assert qwen_gdn._resolve_gdn_prefill_backend(config) == ("auto", "aiter")

    config.additional_config = {"gdn_prefill_backend": "triton"}
    assert qwen_gdn._resolve_gdn_prefill_backend(config) == ("triton", "triton")


def test_exact_runtime_contract_uses_fake_cuda_tensors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(qwen_gdn, "GFX1201_AITER_GDN_PREFILL_AVAILABLE", True)
    with FakeTensorMode():
        tokens = 64
        q = torch.empty(1, tokens, 8, 128, dtype=torch.bfloat16, device="cuda")
        k = torch.empty_like(q)
        v = torch.empty(1, tokens, 24, 128, dtype=torch.bfloat16, device="cuda")
        g = torch.empty(1, tokens, 24, dtype=torch.float32, device="cuda")
        beta = torch.empty_like(g)
        state = torch.empty(2, 24, 128, 128, dtype=torch.float32, device="cuda")
        cu_seqlens = torch.empty(3, dtype=torch.int32, device="cuda")
        output = torch.empty_like(v)

        kwargs = dict(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=state,
            output_final_state=True,
            cu_seqlens=cu_seqlens,
            chunk_indices=None,
            chunk_offsets=None,
            use_qk_l2norm_in_kernel=False,
            core_attn_out=output,
        )
        assert qwen_gdn._can_use_gfx1201_aiter_gdn_prefill(**kwargs)
        assert qwen_gdn._can_use_gfx1201_aiter_gdn_prefill(
            **(kwargs | {"initial_state": None})
        )

        assert not qwen_gdn._can_use_gfx1201_aiter_gdn_prefill(
            **(kwargs | {"use_qk_l2norm_in_kernel": True})
        )
        assert not qwen_gdn._can_use_gfx1201_aiter_gdn_prefill(
            **(kwargs | {"chunk_indices": cu_seqlens})
        )
        bad_state = torch.empty_like(state, dtype=torch.bfloat16)
        assert not qwen_gdn._can_use_gfx1201_aiter_gdn_prefill(
            **(kwargs | {"initial_state": bad_state})
        )
        bad_v = torch.empty(
            1, tokens, 23, 128, dtype=torch.bfloat16, device="cuda"
        )
        assert not qwen_gdn._can_use_gfx1201_aiter_gdn_prefill(
            **(kwargs | {"v": bad_v})
        )


def test_dispatch_forwards_exact_opt_vk_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def kernel(**kwargs):
        captured.update(kwargs)
        return kwargs["o"], "final-state"

    monkeypatch.setattr(
        qwen_gdn, "_can_use_gfx1201_aiter_gdn_prefill", lambda **kwargs: True
    )
    monkeypatch.setattr(
        qwen_gdn,
        "gfx1201_aiter_chunk_gated_delta_rule_opt_vk",
        kernel,
        raising=False,
    )
    q = torch.empty(1, 2, 1, 1, dtype=torch.bfloat16)
    g = torch.empty(1, 2, 1, dtype=torch.float32)
    state = torch.empty(1, 1, 1, 1, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
    output = torch.empty_like(q)

    result = ChunkGatedDeltaRule.forward_aiter(
        object(),
        q=q,
        k=q,
        v=q,
        g=g,
        beta=g,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        core_attn_out=output,
    )
    assert result == (output, "final-state")
    assert captured["o"] is output
    assert captured["state_dtype"] is torch.float32
    assert captured["output_final_state"] is True
    assert captured["use_qk_l2norm_in_kernel"] is False
    assert captured["use_chunk_hip"] is False
    assert captured["use_chunk_flydsl"] is False
    assert captured["use_exp2"] is False
    assert captured["num_decodes"] == 0
    assert captured["num_decode_tokens"] == 0


def test_dispatch_forwards_null_state_as_fp32(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def kernel(**kwargs):
        captured.update(kwargs)
        return kwargs["o"], "final-state"

    monkeypatch.setattr(
        qwen_gdn, "_can_use_gfx1201_aiter_gdn_prefill", lambda **kwargs: True
    )
    monkeypatch.setattr(
        qwen_gdn,
        "gfx1201_aiter_chunk_gated_delta_rule_opt_vk",
        kernel,
        raising=False,
    )
    q = torch.empty(1, 2, 1, 1, dtype=torch.bfloat16)
    g = torch.empty(1, 2, 1, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
    output = torch.empty_like(q)

    result = ChunkGatedDeltaRule.forward_aiter(
        object(),
        q=q,
        k=q,
        v=q,
        g=g,
        beta=g,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        core_attn_out=output,
    )
    assert result == (output, "final-state")
    assert captured["initial_state"] is None
    assert captured["state_dtype"] is torch.float32


def test_dispatch_has_unconditional_native_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class Stub:
        def forward_native(self, **kwargs):
            captured.update(kwargs)
            return "native"

    monkeypatch.setattr(
        qwen_gdn, "_can_use_gfx1201_aiter_gdn_prefill", lambda **kwargs: False
    )
    monkeypatch.setattr(
        qwen_gdn,
        "gfx1201_aiter_chunk_gated_delta_rule_opt_vk",
        lambda **kwargs: pytest.fail("AITER must not run after a guard miss"),
        raising=False,
    )
    q = torch.empty(1, 2, 1, 1, dtype=torch.bfloat16)
    g = torch.empty(1, 2, 1, dtype=torch.float32)
    state = torch.empty(1, 1, 1, 1, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)
    output = torch.empty_like(q)

    result = ChunkGatedDeltaRule.forward_aiter(
        Stub(),
        q=q,
        k=q,
        v=q,
        g=g,
        beta=g,
        initial_state=state,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        core_attn_out=output,
    )
    assert result == "native"
    assert captured["core_attn_out"] is output
    assert captured["cu_seqlens"] is cu_seqlens


def test_null_state_guard_miss_materializes_zero_native_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    class Stub:
        def forward_native(self, **kwargs):
            captured.update(kwargs)
            return "native"

    monkeypatch.setattr(
        qwen_gdn, "_can_use_gfx1201_aiter_gdn_prefill", lambda **kwargs: False
    )
    q = torch.empty(1, 2, 1, 1, dtype=torch.bfloat16)
    g = torch.empty(1, 2, 1, dtype=torch.float32)
    cu_seqlens = torch.tensor([0, 2], dtype=torch.int32)

    result = ChunkGatedDeltaRule.forward_aiter(
        Stub(),
        q=q,
        k=q,
        v=q,
        g=g,
        beta=g,
        initial_state=None,
        output_final_state=True,
        cu_seqlens=cu_seqlens,
        use_qk_l2norm_in_kernel=False,
        core_attn_out=torch.empty_like(q),
    )
    assert result == "native"
    fallback_state = captured["initial_state"]
    assert fallback_state.shape == (1, 1, 1, 1)
    assert fallback_state.dtype is torch.float32
    assert torch.count_nonzero(fallback_state).item() == 0


def test_prepare_prefill_initial_state_can_skip_fresh_gather() -> None:
    ssm_state = torch.tensor([[[[3.0]]], [[[5.0]]]])
    indices = torch.tensor([0, 1], dtype=torch.int64)
    has_initial_state = torch.tensor([False, True])

    materialized = qwen_gdn._prepare_gdn_prefill_initial_state(
        ssm_state=ssm_state,
        state_indices=indices,
        has_initial_state=has_initial_state,
        use_aiter_null_state=False,
    )
    assert materialized is not None
    torch.testing.assert_close(materialized.flatten(), torch.tensor([0.0, 5.0]))
    assert (
        qwen_gdn._prepare_gdn_prefill_initial_state(
            ssm_state=ssm_state,
            state_indices=indices,
            has_initial_state=has_initial_state,
            use_aiter_null_state=True,
        )
        is None
    )


@pytest.mark.parametrize(
    ("num_prefill_tokens", "prefill_all_fresh", "expected"),
    [
        (2048, True, True),
        (2049, True, False),
        (512, False, False),
    ],
)
def test_null_state_dispatch_is_limited_to_short_fresh_prefill(
    monkeypatch: pytest.MonkeyPatch,
    num_prefill_tokens: int,
    prefill_all_fresh: bool,
    expected: bool,
) -> None:
    monkeypatch.setattr(qwen_gdn, "GFX1201_AITER_GDN_PREFILL_AVAILABLE", True)
    assert (
        qwen_gdn._should_use_gfx1201_aiter_null_state(
            gdn_prefill_backend="aiter",
            prefill_all_fresh=prefill_all_fresh,
            num_prefill_tokens=num_prefill_tokens,
            state_dtype=torch.float32,
            num_k_heads=8,
            num_v_heads=24,
            head_k_dim=128,
            head_v_dim=128,
        )
        is expected
    )


def test_null_state_dispatch_requires_gfx1201_exact_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kwargs = dict(
        gdn_prefill_backend="aiter",
        prefill_all_fresh=True,
        num_prefill_tokens=512,
        state_dtype=torch.float32,
        num_k_heads=8,
        num_v_heads=24,
        head_k_dim=128,
        head_v_dim=128,
    )
    monkeypatch.setattr(qwen_gdn, "GFX1201_AITER_GDN_PREFILL_AVAILABLE", True)
    assert qwen_gdn._should_use_gfx1201_aiter_null_state(**kwargs)
    assert not qwen_gdn._should_use_gfx1201_aiter_null_state(
        **(kwargs | {"num_k_heads": 4})
    )

    monkeypatch.setattr(qwen_gdn, "GFX1201_AITER_GDN_PREFILL_AVAILABLE", False)
    assert not qwen_gdn._should_use_gfx1201_aiter_null_state(**kwargs)


def test_aiter_metadata_skips_fla_chunk_h2d(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(attention_utils, "PIN_MEMORY", False)
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(linear_key_head_dim=128)
    )
    monkeypatch.setattr(
        qwen_gdn.rocm_aiter_ops,
        "is_gfx1201_aiter_gdn_prefill_available",
        lambda: True,
    )
    spec = MambaSpec(
        block_size=16,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["model.layers.0.linear_attn"],
        vllm_config=config,
        device=torch.device("cpu"),
    )
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[128, 64], query_lens=[128, 64]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )
    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)

    assert builder.gdn_prefill_backend == "aiter"
    assert metadata.chunk_indices is None
    assert metadata.chunk_offsets is None
    assert metadata.prefill_query_start_loc is not None
    assert metadata.prefill_query_start_loc.tolist() == [0, 128, 192]
    assert metadata.prefill_all_fresh


def test_aiter_metadata_null_state_guard_fails_closed_for_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(attention_utils, "PIN_MEMORY", False)
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(linear_key_head_dim=128)
    )
    spec = MambaSpec(
        block_size=16,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["model.layers.0.linear_attn"],
        vllm_config=config,
        device=torch.device("cpu"),
    )
    builder.gdn_prefill_backend = "aiter"
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[192, 64], query_lens=[128, 64]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )

    metadata = builder.build(common_prefix_len=0, common_attn_metadata=common)

    assert metadata.num_prefills == 2
    assert not metadata.prefill_all_fresh


def test_aiter_metadata_null_state_guard_fails_closed_for_ubatch_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The second half of a split fresh prefill already has recurrent state."""
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
    monkeypatch.setattr(attention_utils, "PIN_MEMORY", False)
    config = VllmConfig()
    config.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(linear_key_head_dim=128)
    )
    spec = MambaSpec(
        block_size=16,
        shapes=((16, 64),),
        dtypes=(torch.float16,),
    )
    builder = GDNAttentionMetadataBuilder(
        kv_cache_spec=spec,
        layer_names=["model.layers.0.linear_attn"],
        vllm_config=config,
        device=torch.device("cpu"),
    )
    builder.gdn_prefill_backend = "aiter"
    common = create_common_attn_metadata(
        BatchSpec(seq_lens=[1024], query_lens=[1024]),
        block_size=16,
        device=torch.device("cpu"),
        arange_block_indices=True,
    )

    first = _make_metadata_with_slice(
        UBatchSlice(slice(0, 1), slice(0, 512)), common
    )
    continuation = _make_metadata_with_slice(
        UBatchSlice(slice(0, 1), slice(512, 1024)), common
    )
    first_metadata = builder.build(0, first)
    continuation_metadata = builder.build(0, continuation)

    assert first_metadata.prefill_all_fresh
    assert continuation._num_computed_tokens_cpu.tolist() == [512]
    assert not continuation_metadata.prefill_all_fresh
