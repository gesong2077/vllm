# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

import vllm._aiter_ops as aiter_ops_module
import vllm.envs as envs
import vllm.distributed.device_communicators.cuda_communicator as cuda_comm_module
import vllm.distributed.parallel_state as parallel_state
from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed.device_communicators.cuda_communicator import (
    CudaCommunicator,
    _gfx1201_aiter_graph_plain_ar_shape_supported,
)


@pytest.mark.parametrize(
    "shape",
    [
        (1, 3072),
        (1, 5120),
        (1, 7168),
        (1, 8192),
        (1, 17408),
        (4, 3072),
        (4, 5120),
        (4, 7168),
        (4, 8192),
        (8, 3072),
        (8, 5120),
    ],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gfx1201_aiter_plain_ar_measured_shapes(shape, dtype) -> None:
    inp = torch.empty(shape, dtype=dtype)
    assert _gfx1201_aiter_graph_plain_ar_shape_supported(inp)


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((1, 2048), torch.bfloat16),
        ((1, 4096), torch.bfloat16),
        ((1, 17409), torch.bfloat16),
        ((2, 5120), torch.bfloat16),
        ((4, 4096), torch.bfloat16),
        ((4, 17408), torch.bfloat16),
        ((8, 4096), torch.bfloat16),
        ((8, 7168), torch.bfloat16),
        ((16, 5120), torch.bfloat16),
        ((1, 5120), torch.float32),
    ],
)
def test_gfx1201_aiter_plain_ar_rejects_unmeasured_shapes(shape, dtype) -> None:
    inp = torch.empty(shape, dtype=dtype)
    assert not _gfx1201_aiter_graph_plain_ar_shape_supported(inp)


class _FakeAiterAllreduce:
    disabled = False

    def __init__(self, output):
        self.output = output
        self.calls = 0

    def should_custom_ar(self, _input):
        return True

    def custom_all_reduce(self, _input):
        self.calls += 1
        return self.output


class _FakePyNccl:
    disabled = False
    world_size = 2

    def __init__(self, output):
        self.output = output
        self.calls = 0

    def all_reduce(self, _input):
        self.calls += 1
        return self.output


def _make_communicator(*, enabled: bool = True, world_size: int = 2):
    communicator = CudaCommunicator.__new__(CudaCommunicator)
    aiter_output = object()
    pynccl_output = object()
    communicator.world_size = world_size
    communicator.use_gfx1201_aiter_plain_allreduce = enabled
    communicator.use_aiter_plain_allreduce = False
    communicator.aiter_ar_comm = _FakeAiterAllreduce(aiter_output)
    communicator.pynccl_comm = _FakePyNccl(pynccl_output)
    communicator.qr_comm = None
    communicator.fi_ar_comm = None
    communicator.ca_comm = None
    communicator.symm_mem_comm = None
    return communicator, aiter_output, pynccl_output


@pytest.mark.parametrize(
    ("capturing", "shape", "enabled", "world_size", "expected_backend"),
    [
        (True, (1, 5120), True, 2, "aiter"),
        (True, (4, 8192), True, 2, "aiter"),
        (True, (8, 5120), True, 2, "aiter"),
        (False, (1, 5120), True, 2, "pynccl"),
        (True, (8, 7168), True, 2, "pynccl"),
        (True, (1, 5120), False, 2, "pynccl"),
        (True, (1, 3072), True, 4, "aiter"),
        (True, (1, 5120), True, 4, "pynccl"),
        (True, (4, 3072), True, 4, "pynccl"),
        (True, (1, 3072), True, 8, "pynccl"),
    ],
)
def test_gfx1201_plain_ar_dispatch_is_graph_and_shape_gated(
    monkeypatch,
    capturing,
    shape,
    enabled,
    world_size,
    expected_backend,
) -> None:
    communicator, aiter_output, pynccl_output = _make_communicator(
        enabled=enabled, world_size=world_size
    )
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: capturing
    )
    monkeypatch.setattr(
        cuda_comm_module, "should_nccl_symm_mem_allreduce", lambda *_args: False
    )
    output = communicator.all_reduce(torch.empty(shape, dtype=torch.bfloat16))
    expected = aiter_output if expected_backend == "aiter" else pynccl_output
    assert output is expected
    assert communicator.aiter_ar_comm.calls == (expected_backend == "aiter")
    assert communicator.pynccl_comm.calls == (expected_backend == "pynccl")


def test_gfx1201_plain_ar_env_defaults_off(monkeypatch) -> None:
    monkeypatch.delenv("VLLM_ROCM_GFX1201_AITER_PLAIN_AR", raising=False)
    getter = envs.environment_variables["VLLM_ROCM_GFX1201_AITER_PLAIN_AR"]
    assert getter() is False
    monkeypatch.setenv("VLLM_ROCM_GFX1201_AITER_PLAIN_AR", "1")
    assert getter() is True


def test_gfx1201_plain_ar_capability_is_narrow(monkeypatch) -> None:
    from vllm.platforms import rocm

    monkeypatch.setattr(aiter_ops_module, "IS_AITER_FOUND", True)
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_aiter_ops, "_GFX1201_PLAIN_ALL_REDUCE_ENABLED", True)
    monkeypatch.setattr(aiter_ops_module.current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: True)
    assert rocm_aiter_ops.is_gfx1201_plain_all_reduce_enabled()

    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    assert not rocm_aiter_ops.is_gfx1201_plain_all_reduce_enabled()


def test_gfx1201_plain_ar_participates_in_graph_capture(monkeypatch) -> None:
    monkeypatch.setattr(rocm_aiter_ops, "is_enabled", lambda: False)
    monkeypatch.setattr(
        rocm_aiter_ops, "is_fused_all_reduce_rms_enabled", lambda: False
    )
    monkeypatch.setattr(
        rocm_aiter_ops,
        "is_gfx1201_plain_all_reduce_enabled",
        lambda: True,
    )
    assert parallel_state._should_capture_aiter_allreduce()


def test_rocm_platform_allows_gfx1201_custom_ar_only_when_explicit(
    monkeypatch,
) -> None:
    from vllm.platforms import rocm

    monkeypatch.setattr(rocm, "_GCN_ARCH", "gfx1201")
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: True)
    # Patch the env module used by rocm directly. Other compile-pass tests can
    # reload vllm.envs, so the module imported during collection is not always
    # the same object as rocm.envs when the complete ROCm suite is run.
    monkeypatch.setattr(rocm.envs, "VLLM_ROCM_USE_AITER", True)
    monkeypatch.setattr(rocm.envs, "VLLM_ROCM_GFX1201_AITER_PLAIN_AR", False)
    assert not rocm.RocmPlatform.use_custom_allreduce()

    monkeypatch.setattr(rocm.envs, "VLLM_ROCM_GFX1201_AITER_PLAIN_AR", True)
    assert rocm.RocmPlatform.use_custom_allreduce()

    monkeypatch.setattr(rocm.envs, "VLLM_ROCM_USE_AITER", False)
    assert not rocm.RocmPlatform.use_custom_allreduce()

    # The opt-in is specific to gfx1201; it must not widen generic gfx12
    # CustomAllreduce support to gfx1200 or future unvalidated RDNA4 parts.
    monkeypatch.setattr(rocm.envs, "VLLM_ROCM_USE_AITER", True)
    monkeypatch.setattr(rocm, "_GCN_ARCH", "gfx1200")
    monkeypatch.setattr(rocm, "on_gfx1201", lambda: False)
    assert not rocm.RocmPlatform.use_custom_allreduce()
