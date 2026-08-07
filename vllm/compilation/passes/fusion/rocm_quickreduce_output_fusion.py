# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx12 QuickReduce direct-output fusion for Qwen row projections."""

import torch
from torch import fx

import vllm.ir.ops  # noqa: F401 - registers vllm_ir operator schemas
from vllm.compilation.passes.vllm_inductor_pass import (
    VllmInductorPass,
    VllmPatternMatcherPass,
)
from vllm.config import VllmConfig
from vllm.config.utils import Range
from vllm.distributed.parallel_state import (
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)


def _rocm_quick_all_reduce_out_impl(
    input_: torch.Tensor,
    output: torch.Tensor,
) -> None:
    """Run QuickReduce into ``output``, with normal all-reduce fallback."""
    group = get_tp_group()
    communicator = group.device_communicator
    if communicator is None:
        raise RuntimeError("tensor-parallel device communicator is unavailable")

    quickreduce = getattr(communicator, "qr_comm", None)
    if (
        quickreduce is not None
        and not quickreduce.disabled
        and quickreduce.should_quick_allreduce(input_)
    ):
        quickreduce.quick_all_reduce(input_, out=output)
        return

    # Keep PyNCCL/custom-backend selection for tensors above QuickReduce's
    # runtime size limit, then preserve the original copy_ side effect.
    output.copy_(group._all_reduce_out_place(input_))


def _rocm_quick_all_reduce_out_fake(
    input_: torch.Tensor,
    output: torch.Tensor,
) -> None:
    del input_, output


if not hasattr(torch.ops.vllm, "rocm_quick_all_reduce_out"):
    direct_register_custom_op(
        op_name="rocm_quick_all_reduce_out",
        op_func=_rocm_quick_all_reduce_out_impl,
        mutates_args=["output"],
        fake_impl=_rocm_quick_all_reduce_out_fake,
    )


def _tensor_meta(node: fx.Node) -> torch.Tensor | None:
    value = node.meta.get("val")
    return value if isinstance(value, torch.Tensor) else None


def _direct_output_copy(
    all_reduce: fx.Node,
) -> tuple[fx.Node, fx.Node] | None:
    """Return the safe Qwen ``(copy_, destination)`` fan-out, if present."""
    copies = [
        user
        for user in all_reduce.users
        if user.target == torch.ops.aten.copy_.default
        and len(user.args) >= 2
        and user.args[1] is all_reduce
    ]
    norm_users = [
        user
        for user in all_reduce.users
        if user.target == torch.ops.vllm_ir.fused_add_rms_norm.default
        and len(user.args) >= 2
        and user.args[0] is all_reduce
    ]
    if len(copies) != 1 or len(norm_users) != 1:
        return None

    copy = copies[0]
    destination = copy.args[0]
    residual = norm_users[0].args[1]
    if (
        not isinstance(destination, fx.Node)
        or destination is residual
        or copy.users
        or set(all_reduce.users) != {copy, norm_users[0]}
    ):
        return None

    # Moving the original copy from after RMSNorm to the all-reduce site is
    # safe only when no graph operation reads the destination's old contents.
    if set(destination.users) != {copy}:
        return None

    input_ = all_reduce.args[0]
    if not isinstance(input_, fx.Node):
        return None
    input_meta = _tensor_meta(input_)
    output_meta = _tensor_meta(destination)
    if input_meta is None or output_meta is None:
        return None
    if (
        input_meta.dtype not in (torch.bfloat16, torch.float16)
        or input_meta.dtype != output_meta.dtype
        or input_meta.shape != output_meta.shape
        or input_meta.ndim != 2
        or input_meta.shape[-1] != 5120
        or not input_meta.is_contiguous()
        or not output_meta.is_contiguous()
    ):
        return None

    return copy, destination


def _rewrite_quickreduce_direct_outputs(graph: fx.Graph) -> int:
    """Replace safe all-reduce/copy fan-outs with a mutating out operation."""
    matched = 0
    for all_reduce in list(graph.nodes):
        if all_reduce.target != torch.ops.vllm.all_reduce.default:
            continue
        direct_output = _direct_output_copy(all_reduce)
        if direct_output is None:
            continue
        copy, destination = direct_output
        input_ = all_reduce.args[0]

        with graph.inserting_before(all_reduce):
            graph.call_function(
                torch.ops.vllm.rocm_quick_all_reduce_out.default,
                args=(input_, destination),
            )
        all_reduce.replace_all_uses_with(destination)
        graph.erase_node(copy)
        graph.erase_node(all_reduce)
        matched += 1

    if matched:
        graph.lint()
    return matched


class RocmQuickReduceOutputFusionPass(VllmInductorPass):
    """Write safe Qwen row-parallel reductions directly to output buffers."""

    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config)
        self.disabled = True
        self.matched_count = 0

        if not current_platform.is_rocm():
            return
        from vllm.platforms.rocm import on_gfx12x

        if not on_gfx12x() or get_tensor_model_parallel_world_size() != 2:
            return
        if config.model_config is None or self.model_dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            return
        if config.model_config.get_hidden_size() != 5120:
            return

        group = get_tp_group()
        communicator = group.device_communicator
        quickreduce = (
            None if communicator is None else getattr(communicator, "qr_comm", None)
        )
        if quickreduce is None or quickreduce.disabled:
            logger.warning_once(
                "QuickReduce output fusion disabled: communicator unavailable."
            )
            return

        self.disabled = False

    def is_applicable_for_range(self, compile_range: Range) -> bool:
        # AITER owns the validated 1..8-token graphs. Runtime eligibility in
        # the custom op selects QuickReduce or the normal backend above eight.
        return not self.disabled and compile_range.start > 8

    def uuid(self) -> str:
        return self.hash_source(
            type(self),
            _direct_output_copy,
            _rewrite_quickreduce_direct_outputs,
            _rocm_quick_all_reduce_out_impl,
        )

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        if self.disabled:
            return
        self.matched_count = _rewrite_quickreduce_direct_outputs(graph)
        VllmPatternMatcherPass.match_table[self.pass_name] += self.matched_count
        logger.debug("QuickReduce direct-output matches: %d", self.matched_count)
