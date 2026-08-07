# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
import torch._inductor.pattern_matcher as pm
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm.compilation.passes.fusion import rocm_quickreduce_output_fusion as qr_fusion


class _FakeQuickReduce:
    disabled = False

    def __init__(self, eligible: bool) -> None:
        self.eligible = eligible
        self.out_seen = None

    def should_quick_allreduce(self, input_: torch.Tensor) -> bool:
        del input_
        return self.eligible

    def quick_all_reduce(
        self, input_: torch.Tensor, *, out: torch.Tensor
    ) -> torch.Tensor:
        self.out_seen = out
        out.copy_(input_ * 2)
        return out


class _FakeGroup:
    def __init__(self, quickreduce: _FakeQuickReduce) -> None:
        self.device_communicator = SimpleNamespace(qr_comm=quickreduce)
        self.fallback_calls = 0

    def _all_reduce_out_place(self, input_: torch.Tensor) -> torch.Tensor:
        self.fallback_calls += 1
        return input_ + 3


@pytest.mark.parametrize("eligible", [True, False])
def test_quickreduce_out_reuses_output_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, eligible: bool
) -> None:
    quickreduce = _FakeQuickReduce(eligible)
    group = _FakeGroup(quickreduce)
    monkeypatch.setattr(qr_fusion, "get_tp_group", lambda: group)

    input_ = torch.arange(8, dtype=torch.float32)
    output = torch.empty_like(input_)
    qr_fusion._rocm_quick_all_reduce_out_impl(input_, output)

    if eligible:
        assert quickreduce.out_seen is output
        assert group.fallback_calls == 0
        torch.testing.assert_close(output, input_ * 2)
    else:
        assert quickreduce.out_seen is None
        assert group.fallback_calls == 1
        torch.testing.assert_close(output, input_ + 3)


def test_quickreduce_custom_op_has_mutation_schema() -> None:
    schema = str(torch.ops.vllm.rocm_quick_all_reduce_out.default._schema)
    assert "Tensor(a" in schema
    assert "!) output" in schema
    assert schema.endswith("-> ()")


def _qwen_row_projection(
    residual: torch.Tensor,
    input_: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    reduced = torch.ops.vllm.all_reduce.default(input_, "tp:0")
    normed, residual_out = torch.ops.vllm_ir.fused_add_rms_norm.default(
        reduced, residual, weight, 1e-6
    )
    torch.ops.aten.copy_.default(output, reduced)
    return normed, residual_out


def test_quickreduce_output_pass_rewrites_safe_qwen_fanout() -> None:
    with torch._guards.tracing(None), FakeTensorMode():
        inputs = [
            torch.empty(5, 5120, device="cuda", dtype=torch.bfloat16),
            torch.empty(5, 5120, device="cuda", dtype=torch.bfloat16),
            torch.empty(5120, device="cuda", dtype=torch.bfloat16),
            torch.empty(5, 5120, device="cuda", dtype=torch.bfloat16),
        ]
        graph_module = pm.fwd_only(_qwen_row_projection, inputs)
        assert qr_fusion._rewrite_quickreduce_direct_outputs(
            graph_module.graph
        ) == 1

        nodes = list(graph_module.graph.nodes)
        direct_out = next(
            node
            for node in nodes
            if node.target
            == torch.ops.vllm.rocm_quick_all_reduce_out.default
        )
        norm = next(
            node
            for node in nodes
            if node.target == torch.ops.vllm_ir.fused_add_rms_norm.default
        )
        assert norm.args[0] is direct_out.args[1]
        assert not any(
            node.target
            in (
                torch.ops.vllm.all_reduce.default,
                torch.ops.aten.copy_.default,
            )
            for node in nodes
        )


def test_quickreduce_output_pass_rejects_residual_alias() -> None:
    def aliased(
        residual: torch.Tensor,
        input_: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _qwen_row_projection(residual, input_, weight, residual)

    with torch._guards.tracing(None), FakeTensorMode():
        inputs = [
            torch.empty(5, 5120, device="cuda", dtype=torch.bfloat16),
            torch.empty(5, 5120, device="cuda", dtype=torch.bfloat16),
            torch.empty(5120, device="cuda", dtype=torch.bfloat16),
        ]
        graph_module = pm.fwd_only(aliased, inputs)
        assert qr_fusion._rewrite_quickreduce_direct_outputs(
            graph_module.graph
        ) == 0
        assert any(
            node.target == torch.ops.vllm.all_reduce.default
            for node in graph_module.graph.nodes
        )
