# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM-owned wrapper over AITER's ``CustomAllreduce``.

vLLM's ``CudaCommunicator`` stores one of these as ``aiter_ar_comm`` when
either the plain custom-allreduce or fused-only capability is enabled, so both
paths can share one AITER instance and its IPC buffers.

"""

import inspect

import torch
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)


class AiterCustomAllreduce:
    # Default IPC buffer size for AITER's CustomAllreduce.
    MAX_SIZE: int = 8192 * 1024 * 8 * 2

    @classmethod
    def effective_max_size(cls) -> int:
        """
        Max input byte size eligible for AITER custom allreduce.
        """
        return cls.MAX_SIZE // 2

    def __init__(
        self,
        group: ProcessGroup,
        device: int | str | torch.device,
        max_size: int | None = None,
    ):
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        if max_size is None:
            max_size = self.MAX_SIZE

        self._impl = _AiterCustomAllreduce(group, device, max_size=max_size)

    @property
    def aiter_ca(self):
        return self._impl

    @property
    def disabled(self) -> bool:
        return self._impl.disabled

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        return self._impl.should_custom_ar(inp)

    def custom_all_reduce(self, inp: torch.Tensor) -> torch.Tensor | None:
        return self._impl.custom_all_reduce(inp)

    def capture(self):
        return self._impl.capture()

    def close(self) -> None:
        self._impl.close()

    @property
    def supports_dynamic_hidden_dim(self) -> bool:
        """Aiter's fused_allreduce_rmsnorm kernel dispatches on hidden_dim.
        Before aiter v0.1.12 the launcher was template-specialized on HIDDEN_DIM
        and silently no-op'd for sizes outside {512, 1024, 2048, 4096}. From v0.1.12
        hidden_dim is a runtime argument. Older builds are detected via
        AiterCustomAllreduce.supports_dynamic_hidden_dim; This function is used to
        skip fusion for unsupported sizes on them.
        Ref (old kernel): https://github.com/ROCm/aiter/blob/6a0e7b26ccf33164785531212cc2ec2cde0b9243/csrc/include/custom_all_reduce.cuh#L2590
        """
        return hasattr(self._impl, "_pool")

    @staticmethod
    def build_supports_per_token_quant() -> bool:
        """Whether AITER exposes fused AR+RMSNorm+per-token FP8 quant.

        This entry point predates the per-group variant, but keep the compiler
        pattern capability-gated so vLLM remains usable with older or partial
        AITER builds.
        """
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        return hasattr(_AiterCustomAllreduce, "custom_fused_ar_rms_quant")

    @property
    def supports_per_token_quant(self) -> bool:
        return self.build_supports_per_token_quant()

    @staticmethod
    def build_supports_per_group_quant() -> bool:
        """True if the running AITER build exposes the per-group AR+RMS+quant
        kernel (added in ROCm/aiter PR #2823).

        The pattern registration in ``RocmAiterAllReduceFusionPass`` keys off
        this so vLLM degrades to the AR+RMS-only fusion when run against an
        older aiter that lacks the per-group launcher.
        """
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        return hasattr(_AiterCustomAllreduce, "fused_ar_rms_per_group_quant")

    # TODO(frida-andersson): drop once vLLM pins AITER >= 0.1.14 (ROCm/aiter#2823).
    @property
    def supports_per_group_quant(self) -> bool:
        return self.build_supports_per_group_quant()

    @staticmethod
    def build_supports_per_group_quant_allreduce_output() -> bool:
        """Whether AITER can mirror the pre-residual all-reduce result.

        Newer gfx1201 builds accept an ``allreduce_output`` destination in
        ``fused_ar_rms_per_group_quant``. Keep the compiler pattern behind an
        explicit Python and native-extension ABI capability so stock/older
        AITER installations continue using the already validated fusion
        paths. Checking only the Python wrapper is insufficient for editable
        installs: the source can be newer than a stale JIT ``.so``.
        """
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        method = getattr(_AiterCustomAllreduce, "fused_ar_rms_per_group_quant", None)
        if method is None:
            return False
        if "allreduce_output" not in inspect.signature(method).parameters:
            return False

        try:
            from aiter.jit.core import get_module

            native_module = get_module("module_custom_all_reduce")
            native_op = getattr(
                native_module,
                "fused_allreduce_rmsnorm_quant_per_group",
                None,
            )
        except (ImportError, ModuleNotFoundError):
            return False
        # pybind functions do not consistently expose inspect.signature(),
        # but their generated docstring includes the named ABI parameters.
        return native_op is not None and "allreduce_out_ptr" in (
            native_op.__doc__ or ""
        )

    @property
    def supports_per_group_quant_allreduce_output(self) -> bool:
        return self.build_supports_per_group_quant_allreduce_output()

    @staticmethod
    def build_supports_per_group_quant_weight_bias_1() -> bool:
        """Whether both Python and native AITER expose the independent +1 op."""
        from aiter.dist.device_communicators.custom_all_reduce import (
            CustomAllreduce as _AiterCustomAllreduce,
        )

        method = getattr(
            _AiterCustomAllreduce,
            "fused_ar_rms_per_group_quant_weight_bias_1",
            None,
        )
        if method is None:
            return False
        required = {
            "group_size",
            "registered",
            "use_1stage",
            "emit_bf16",
            "allreduce_output",
        }
        if not required.issubset(inspect.signature(method).parameters):
            return False

        try:
            from aiter.jit.core import get_module

            native_module = get_module("module_custom_all_reduce")
            native_op = getattr(
                native_module,
                "fused_allreduce_rmsnorm_quant_per_group_weight_bias_1",
                None,
            )
        except (ImportError, ModuleNotFoundError):
            return False
        return native_op is not None and "allreduce_out_ptr" in (
            native_op.__doc__ or ""
        )

    @property
    def supports_per_group_quant_weight_bias_1(self) -> bool:
        return self.build_supports_per_group_quant_weight_bias_1()
