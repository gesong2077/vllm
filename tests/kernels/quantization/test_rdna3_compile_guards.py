#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compile-guard tests for the ROCm RDNA W4A16 kernels (dense + MoE).

Dense RDNA3 operators remain gfx1100-only.  The routed MoE operator shares a
HIP implementation across gfx1100 and gfx12xx and must remain absent on CDNA.

The negative tests verify at three layers:
  1. Compile-level: dense RDNA3 ops are absent outside gfx1100 and the shared
     MoE op is absent outside the supported RDNA generations.
  2. Static source analysis: parses CMakeLists.txt and torch_bindings.cpp
     to verify that each source and registration uses its matching guard.
  3. Runtime mock: verifies the RDNA4 path remains explicitly opt-in.

Run `pytest tests/kernels/quantization/test_rdna3_compile_guards.py`.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import regex as re
import torch

import vllm
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("RDNA3 compile-guard tests are ROCm-only", allow_module_level=True)

from vllm.platforms.rocm import on_gfx1100, on_gfx12x  # noqa: E402

gfx1100_only = pytest.mark.skipif(
    not on_gfx1100(),
    reason="Requires gfx1100 hardware",
)

not_gfx1100 = pytest.mark.skipif(
    on_gfx1100(),
    reason="This test verifies non-gfx1100 builds — skip on gfx1100",
)

rdna_w4a16_only = pytest.mark.skipif(
    not (on_gfx1100() or on_gfx12x()),
    reason="Requires gfx1100 or gfx12xx hardware",
)

not_rdna_w4a16 = pytest.mark.skipif(
    on_gfx1100() or on_gfx12x(),
    reason="This test verifies non-RDNA W4A16 builds",
)

RDNA3_DENSE_OPS = ["gptq_gemm_rdna3", "gptq_gemm_rdna3_wmma"]
RDNA_MOE_OPS = ["moe_gptq_gemm_rdna3"]
RDNA_W4A16_OPS = RDNA3_DENSE_OPS + RDNA_MOE_OPS
RDNA_DENSE_CU_FILES = [
    "q_gemm_rdna3.cu",
    "q_gemm_rdna3_wmma.cu",
]
RDNA_MOE_CU_FILES = [
    "moe_q_gemm_rdna3.cu",
]


def _find_repo_root() -> Path | None:
    """Walk up from this file to find the repo root (has CMakeLists.txt)."""
    for parent in [Path(__file__).resolve(), *Path(__file__).resolve().parents]:
        if (parent / "CMakeLists.txt").exists() and (parent / "csrc").is_dir():
            return parent
    return None


REPO_ROOT = _find_repo_root()

# Directory of the *installed* vllm python package. The .py guard checks read
# from here so they verify the code that is actually imported at runtime — this
# works even on CI images that ship the wheel instead of the python source tree
# (where only csrc/ + CMakeLists.txt are checked out for building).
VLLM_PKG_DIR: Path | None = (
    Path(vllm.__file__).parent if getattr(vllm, "__file__", None) else None
)

needs_source = pytest.mark.skipif(
    REPO_ROOT is None,
    reason="C/CMake source tree not available (installed package only)",
)


def _read_source_or_skip(*relparts: str) -> str:
    """Read a C/CMake source file from the repo tree, or skip if absent.

    Used for csrc/ and CMakeLists.txt — these only exist in a source checkout,
    not in the installed wheel.
    """
    assert REPO_ROOT is not None  # callers are gated by @needs_source
    path = REPO_ROOT.joinpath(*relparts)
    if not path.exists():
        pytest.skip(f"{path} not present in this source tree")
    return path.read_text()


def _read_pkg_source_or_skip(*relparts: str) -> str:
    """Read a python source file from the installed vllm package.

    Reflects the code actually loaded at runtime, so these guard checks run in
    CI against the wheel — no source checkout required. Only skips for an
    exotic install layout (namespace/zipimport) where __file__ is unavailable.
    """
    if VLLM_PKG_DIR is None:
        pytest.skip("vllm package directory not resolvable (zip/namespace?)")
    assert VLLM_PKG_DIR is not None  # narrow for mypy (skip above is NoReturn)
    path = VLLM_PKG_DIR.joinpath(*relparts)
    if not path.exists():
        pytest.skip(f"{path} not present in installed vllm package")
    return path.read_text()


# ============================================================================
# Part A: POSITIVE — on gfx1100, ops exist and dispatch works
# ============================================================================


@gfx1100_only
@pytest.mark.parametrize("op_name", RDNA3_DENSE_OPS)
def test_op_registered_on_gfx1100(op_name):
    """On gfx1100, all RDNA3 ops must be registered in _rocm_C."""
    assert hasattr(torch.ops, "_rocm_C"), "_rocm_C module not loaded"
    assert hasattr(torch.ops._rocm_C, op_name), (
        f"_rocm_C.{op_name} not registered — "
        "check CMakeLists.txt VLLM_ROCM_HAS_GFX1100 "
        "and torch_bindings.cpp #ifdef VLLM_ROCM_GFX1100"
    )


@gfx1100_only
def test_dense_ops_present_or_all_absent():
    """The two dense RDNA3 ops are behind the same architecture guard.

    Catches someone accidentally moving an op outside the guard.
    """
    has_rocm_c = hasattr(torch.ops, "_rocm_C")
    if not has_rocm_c:
        pytest.skip("_rocm_C not loaded")

    present = {op: hasattr(torch.ops._rocm_C, op) for op in RDNA3_DENSE_OPS}
    values = set(present.values())
    assert len(values) == 1, (
        f"Guard inconsistency — some RDNA3 ops registered, others not: "
        f"{present}. Check torch_bindings.cpp #ifdef VLLM_ROCM_GFX1100 block."
    )


@rdna_w4a16_only
@pytest.mark.parametrize("op_name", RDNA_MOE_OPS)
def test_moe_op_registered_on_supported_rdna(op_name):
    """The routed W4A16 MoE op is available on RDNA3 and RDNA4."""
    assert hasattr(torch.ops, "_rocm_C"), "_rocm_C module not loaded"
    assert hasattr(torch.ops._rocm_C, op_name), (
        f"_rocm_C.{op_name} not registered; check the shared RDNA guard"
    )


# ============================================================================
# Part B: NEGATIVE — compile-level verification on non-gfx1100
# ============================================================================


@not_gfx1100
@pytest.mark.parametrize("op_name", RDNA3_DENSE_OPS)
def test_op_absent_on_non_gfx1100(op_name):
    """On non-gfx1100 (CDNA), RDNA3 ops must NOT exist in _rocm_C.

    This is the real compile-level check: the binary was built without
    gfx1100 support, so the ops should not have been compiled or registered.
    """
    if not hasattr(torch.ops, "_rocm_C"):
        return
    assert not hasattr(torch.ops._rocm_C, op_name), (
        f"_rocm_C.{op_name} is registered on non-gfx1100 hardware — "
        "compile guard is broken: check CMakeLists.txt "
        "VLLM_ROCM_HAS_GFX1100 and torch_bindings.cpp #ifdef"
    )


@not_rdna_w4a16
@pytest.mark.parametrize("op_name", RDNA_MOE_OPS)
def test_moe_op_absent_on_non_rdna(op_name):
    """CDNA and unrelated architectures must not register the RDNA MoE op."""
    if hasattr(torch.ops, "_rocm_C"):
        assert not hasattr(torch.ops._rocm_C, op_name)


@not_rdna_w4a16
def test_rocm_moe_not_supported_on_non_rdna():
    """rocm_moe_rdna.is_supported() must return False outside RDNA3/RDNA4."""
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
        rocm_moe_rdna,
    )

    wq = type("WQ", (), {"num_bits": 4})()
    assert rocm_moe_rdna.is_supported(wq) is False, (
        "rocm_moe_rdna.is_supported() returned True outside RDNA3/RDNA4 — "
        "dispatch guard is broken"
    )


@not_gfx1100
def test_dense_kernel_rejects_on_non_gfx1100():
    """RDNA3W4A16LinearKernel.can_implement must reject on non-gfx1100."""
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (  # noqa: E501
        MPLinearLayerConfig,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.rdna3_w4a16 import (  # noqa: E501
        RDNA3W4A16LinearKernel,
    )
    from vllm.scalar_type import scalar_types

    config = MPLinearLayerConfig(
        full_weight_shape=(1024, 256),
        partition_weight_shape=(1024, 256),
        weight_type=scalar_types.uint4b8,
        act_type=torch.float16,
        group_size=128,
        zero_points=False,
        has_g_idx=False,
    )
    ok, reason = RDNA3W4A16LinearKernel.can_implement(config)
    assert ok is False, f"RDNA3 dense kernel accepted on non-gfx1100: {reason}"


# ============================================================================
# Part C: Static source analysis (build-level guards)
# ============================================================================


@needs_source
class TestCMakeGuards:
    """Verify CMakeLists.txt keeps arch-specific ROCm W4A16 guards."""

    @staticmethod
    def _read_cmake():
        return _read_source_or_skip("CMakeLists.txt")

    def _assert_file_inside_block(self, cu_file: str, block_start: str):
        cmake = self._read_cmake()
        cu_path = f'"csrc/rocm/{cu_file}"'
        assert cu_path in cmake, f"{cu_file} not found in CMakeLists.txt"

        lines = cmake.splitlines()
        in_block = False
        for line in lines:
            if block_start in line:
                in_block = True
            if in_block and "endif()" in line:
                in_block = False
            if cu_path in line:
                assert in_block, (
                    f"{cu_file} is listed outside {block_start} in "
                    f"CMakeLists.txt. Line: {line.strip()}"
                )

    def test_dense_q_gemm_files_inside_rdna_w4a16_conditional(self):
        """Dense q_gemm sources may compile for gfx1100 and gfx12xx only."""
        for cu_file in RDNA_DENSE_CU_FILES:
            self._assert_file_inside_block(
                cu_file, "if(VLLM_ROCM_HAS_RDNA_W4A16)"
            )

    def test_moe_file_inside_shared_rdna_conditional(self):
        """The MoE source compiles only for supported RDNA generations."""
        for cu_file in RDNA_MOE_CU_FILES:
            self._assert_file_inside_block(
                cu_file, "if(VLLM_ROCM_HAS_RDNA_W4A16)"
            )

    def test_compile_definition_only_for_gfx1100(self):
        """VLLM_ROCM_GFX1100 compile definition must be conditional."""
        cmake = self._read_cmake()
        lines = cmake.splitlines()
        in_gfx1100_block = False
        for line in lines:
            if "VLLM_ROCM_HAS_GFX1100)" in line:
                in_gfx1100_block = True
            if in_gfx1100_block and "endif()" in line:
                in_gfx1100_block = False
            if "VLLM_ROCM_GFX1100" in line and "target_compile_definitions" in line:
                assert in_gfx1100_block, (
                    "VLLM_ROCM_GFX1100 compile definition is set outside "
                    "the VLLM_ROCM_HAS_GFX1100 conditional — CDNA builds "
                    f"would define it. Line: {line.strip()}"
                )

    def test_compile_definition_only_for_gfx12x(self):
        """VLLM_ROCM_GFX12X compile definition must be conditional."""
        cmake = self._read_cmake()
        lines = cmake.splitlines()
        in_gfx12x_block = False
        for line in lines:
            if "VLLM_ROCM_HAS_GFX12X)" in line:
                in_gfx12x_block = True
            if in_gfx12x_block and "endif()" in line:
                in_gfx12x_block = False
            if "VLLM_ROCM_GFX12X" in line and "target_compile_definitions" in line:
                assert in_gfx12x_block, (
                    "VLLM_ROCM_GFX12X compile definition is set outside "
                    "the VLLM_ROCM_HAS_GFX12X conditional. "
                    f"Line: {line.strip()}"
                )

    def test_shared_moe_definition_only_for_rdna_w4a16(self):
        """The shared MoE definition must stay under the RDNA W4A16 guard."""
        cmake = self._read_cmake()
        lines = cmake.splitlines()
        in_rdna_block = False
        for line in lines:
            if "if(VLLM_ROCM_HAS_RDNA_W4A16)" in line:
                in_rdna_block = True
            if in_rdna_block and "endif()" in line:
                in_rdna_block = False
            if (
                "VLLM_ROCM_RDNA_W4A16" in line
                and "target_compile_definitions" in line
            ):
                assert in_rdna_block


@needs_source
class TestTorchBindingsGuards:
    """Verify torch_bindings.cpp uses the matching dense and MoE guards."""

    @staticmethod
    def _read_bindings():
        return _read_source_or_skip("csrc", "rocm", "torch_bindings.cpp")

    def _assert_ops_inside_guard(self, op_names: list[str], guard: str):
        src = self._read_bindings()
        lines = src.splitlines()
        inside_guard = False
        for i, line in enumerate(lines, 1):
            if f"#ifdef {guard}" in line:
                inside_guard = True
            elif line.strip() == "#endif" and inside_guard:
                inside_guard = False
            if (
                any(re.search(rf"\b{re.escape(op)}\b", line) for op in op_names)
                and not line.strip().startswith("//")
                and not inside_guard
            ):
                pytest.fail(f"L{i}: {line.strip()} is outside #ifdef {guard}")

    def test_dense_ops_inside_gfx1100_ifdef(self):
        self._assert_ops_inside_guard(RDNA3_DENSE_OPS, "VLLM_ROCM_GFX1100")

    def test_moe_op_inside_shared_rdna_ifdef(self):
        self._assert_ops_inside_guard(RDNA_MOE_OPS, "VLLM_ROCM_RDNA_W4A16")

    def test_no_unconditional_rdna3_includes(self):
        """No #include of RDNA3-specific headers outside the guard."""
        src = self._read_bindings()
        lines = src.splitlines()

        inside_guard = False
        for i, line in enumerate(lines, 1):
            if "#ifdef VLLM_ROCM_GFX1100" in line:
                inside_guard = True
            elif line.strip() == "#endif" and inside_guard:
                inside_guard = False

            if "#include" in line and "rdna3" in line.lower():
                assert inside_guard, (
                    f"L{i}: RDNA3 include outside gfx1100 guard: {line.strip()}"
                )


class TestCustomOpsGuards:
    """Verify _custom_ops.py gates register_fake behind hasattr checks."""

    @staticmethod
    def _read_custom_ops():
        return _read_pkg_source_or_skip("_custom_ops.py")

    def test_register_fake_guarded_by_hasattr(self):
        """Every register_fake for an RDNA3 op must be preceded by a hasattr
        check — otherwise it would crash on import on CDNA where the ops
        don't exist.
        """
        src = self._read_custom_ops()
        for op in RDNA_W4A16_OPS:
            pattern = rf'register_fake\(\s*"_rocm_C::{op}"\s*\)'
            match = re.search(pattern, src)
            if match is None:
                continue
            preceding = src[: match.start()]
            last_hasattr = preceding.rfind(f'hasattr(torch.ops._rocm_C, "{op}")')
            assert last_hasattr != -1, (
                f'register_fake("_rocm_C::{op}") is not preceded by a '
                f"hasattr check — would crash on CDNA import"
            )
            gap = preceding[last_hasattr:].count("\n")
            assert gap <= 5, (
                f"hasattr guard for {op} is {gap} lines before "
                f"register_fake — suspiciously far; verify it's the "
                f"actual guard and not a coincidence"
            )

    def test_no_toplevel_rocm_c_import(self):
        """No top-level ``from vllm._rocm_C import`` — would crash on CDNA."""
        src = self._read_custom_ops()
        for line in src.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or stripped.startswith("//"):
                continue
            assert "from vllm._rocm_C import" not in stripped, (
                f"Top-level import of _rocm_C in _custom_ops.py would "
                f"crash on CDNA: {stripped}"
            )


# ============================================================================
# Part D: Runtime mock (simulate CDNA on gfx1100 hardware)
# ============================================================================


class _FakeWeightQuant:
    """Minimal stand-in for a weight quantization config."""

    def __init__(self, num_bits):
        self.num_bits = num_bits


class TestMoEDispatchMocked:
    """Mock both supported RDNA generations and verify MoE dispatch."""

    def test_is_supported_false_when_mocked_cdna(self):
        """The native MoE path must remain unreachable on mocked CDNA."""
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
            rocm_moe_rdna,
        )

        with (
            patch("vllm.platforms.rocm.on_gfx1100", return_value=False),
            patch("vllm.platforms.rocm.on_gfx12x", return_value=False),
        ):
            assert (
                rocm_moe_rdna.is_supported(_FakeWeightQuant(num_bits=4)) is False
            )

    def test_rdna4_dispatch_is_explicitly_opt_in(self, monkeypatch):
        """RDNA4 native dispatch requires accepting its prefill tradeoff."""
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
            rocm_moe_rdna,
        )

        if not (
            hasattr(torch.ops, "_rocm_C")
            and hasattr(torch.ops._rocm_C, "moe_gptq_gemm_rdna3")
        ):
            pytest.skip("shared RDNA MoE op is not in this build")
        with (
            patch("vllm.platforms.rocm.on_gfx1100", return_value=False),
            patch("vllm.platforms.rocm.on_gfx12x", return_value=True),
        ):
            monkeypatch.delenv("VLLM_ROCM_USE_RDNA4_MOE", raising=False)
            assert (
                rocm_moe_rdna.is_supported(_FakeWeightQuant(num_bits=4)) is False
            )
            monkeypatch.setenv("VLLM_ROCM_USE_RDNA4_MOE", "1")
            assert rocm_moe_rdna.is_supported(_FakeWeightQuant(num_bits=4)) is True

    @pytest.mark.parametrize("num_bits", [2, 3, 8, 16])
    def test_is_supported_rejects_non_w4(self, num_bits):
        """is_supported() rejects non-4-bit even before checking arch."""
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
            rocm_moe_rdna,
        )

        assert rocm_moe_rdna.is_supported(_FakeWeightQuant(num_bits=num_bits)) is False

    def test_is_supported_false_when_op_missing(self):
        """is_supported() returns False when the C++ op doesn't exist."""
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
            rocm_moe_rdna,
        )

        fake_rocm_c = type("FakeRocmC", (), {"gptq_gemm_rdna3": None})()
        with patch.object(torch, "ops", create=True) as mock_ops:
            mock_ops._rocm_C = fake_rocm_c
            assert rocm_moe_rdna.is_supported(_FakeWeightQuant(num_bits=4)) is False

    def test_is_supported_false_when_rocm_c_absent(self):
        """is_supported() returns False when _rocm_C doesn't exist at all."""
        from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa: E501
            rocm_moe_rdna,
        )

        fake_ops = type("FakeOps", (), {})()
        with patch.object(torch, "ops", fake_ops):
            assert rocm_moe_rdna.is_supported(_FakeWeightQuant(num_bits=4)) is False


class TestDenseKernelSelectionMocked:
    """Mock on_gfx1100() and verify dense RDNA3 kernel is not selected."""

    @gfx1100_only
    def test_can_implement_rejects_when_mocked_cdna(self):
        """RDNA3W4A16LinearKernel.can_implement must reject on mocked CDNA."""
        from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (  # noqa: E501
            MPLinearLayerConfig,
        )
        from vllm.model_executor.kernels.linear.mixed_precision.rdna3_w4a16 import (  # noqa: E501
            RDNA3W4A16LinearKernel,
        )
        from vllm.scalar_type import scalar_types

        config = MPLinearLayerConfig(
            full_weight_shape=(1024, 256),
            partition_weight_shape=(1024, 256),
            weight_type=scalar_types.uint4b8,
            act_type=torch.float16,
            group_size=128,
            zero_points=False,
            has_g_idx=False,
        )
        ok, _ = RDNA3W4A16LinearKernel.can_implement(config)
        assert ok is True

        with (
            patch("vllm.platforms.rocm.on_gfx1100", return_value=False),
            patch("vllm.platforms.rocm._ON_GFX1100", False),
        ):
            ok, reason = RDNA3W4A16LinearKernel.can_implement(config)
            assert ok is False, f"RDNA3 kernel accepted on simulated CDNA: {reason}"

    @gfx1100_only
    def test_chooser_skips_rdna3_when_mocked_cdna(self):
        """choose_mp_linear_kernel must NOT return RDNA3 on mocked CDNA."""
        from vllm.model_executor.kernels.linear import (
            choose_mp_linear_kernel,
        )
        from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (  # noqa: E501
            MPLinearLayerConfig,
        )
        from vllm.scalar_type import scalar_types

        config = MPLinearLayerConfig(
            full_weight_shape=(1024, 256),
            partition_weight_shape=(1024, 256),
            weight_type=scalar_types.uint4b8,
            act_type=torch.float16,
            group_size=128,
            zero_points=False,
            has_g_idx=False,
        )
        with (
            patch("vllm.platforms.rocm.on_gfx1100", return_value=False),
            patch("vllm.platforms.rocm._ON_GFX1100", False),
        ):
            chosen = choose_mp_linear_kernel(config)
            assert chosen.__name__ != "RDNA3W4A16LinearKernel", (
                "RDNA3 kernel was selected on simulated CDNA — "
                "choose_mp_linear_kernel guard is broken"
            )


class TestCompressedTensorsMoEDispatchGuard:
    """Verify compressed_tensors_moe.py only enters rocm_moe_rdna under is_rocm()."""

    def test_rocm_guard_in_dispatch_source(self):
        """The rocm_moe_rdna import and call must be inside an is_rocm() check."""
        src = _read_pkg_source_or_skip(
            "model_executor",
            "layers",
            "quantization",
            "compressed_tensors",
            "compressed_tensors_moe",
            "compressed_tensors_moe.py",
        )
        lines = src.splitlines()

        for i, line in enumerate(lines, 1):
            stripped = line.strip()
            if "rocm_moe" in stripped and not stripped.startswith("#"):
                found_guard = False
                for j in range(i - 1, max(0, i - 15), -1):
                    if "is_rocm()" in lines[j - 1]:
                        found_guard = True
                        break
                assert found_guard, (
                    f"L{i}: rocm_moe_rdna reference not protected by "
                    f"is_rocm() guard: {stripped}"
                )
