# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in gfx1201 Qwen attention gate + FP8 group-quant fusion."""

from typing import Any

import torch
import torch._inductor.pattern_matcher as pm
from torch import fx
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._ops import OpOverload

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)
from vllm.platforms import current_platform

from ..inductor_pass import enable_fake_mode
from ..vllm_inductor_pass import (
    VllmInductorPass,
    VllmPatternMatcherPass,
    _fx_view_to_reshape,
)
from .matcher_utils import MatcherQuantFP8

logger = init_logger(__name__)

_QWEN_TP2_ATTN_WIDTH = 3072
_GROUP_SIZE = 128
_FP8_DTYPE = current_platform.fp8_dtype()


def _get_fused_op() -> OpOverload:
    return torch.ops.vllm.rocm_aiter_sigmoid_mul_fp8_group_quant.default


def _is_exact_qwen_tp2_config(config: VllmConfig) -> bool:
    """Pin the prototype to the measured Qwen3.5-27B TP2 shape."""
    model_config = config.model_config
    if model_config is None:
        return False
    text = getattr(model_config, "hf_text_config", None)
    if text is None:
        return False
    tp_size = config.parallel_config.tensor_parallel_size
    num_heads = getattr(text, "num_attention_heads", 0)
    head_dim = getattr(text, "head_dim", 0)
    return (
        getattr(text, "model_type", "") == "qwen3_5_text"
        and getattr(text, "hidden_size", 0) == 5120
        and num_heads == 24
        and head_dim == 256
        and tp_size == 2
        and bool(getattr(text, "attn_output_gate", False))
        and (num_heads // tp_size) * head_dim == _QWEN_TP2_ATTN_WIDTH
    )


def _has_exact_runtime_shape(match: pm.Match) -> bool:
    """Reject shape-polymorphic matches outside BF16 [M, 3072]."""
    tensors: list[torch.Tensor] = []
    for node in match.nodes:
        if node.target != torch.ops.aten.mul.Tensor:
            continue
        lhs, rhs = node.args
        sigmoid = None
        attn_output = None
        if isinstance(rhs, fx.Node) and rhs.target == torch.ops.aten.sigmoid.default:
            attn_output, sigmoid = lhs, rhs
        elif (
            isinstance(lhs, fx.Node)
            and lhs.target == torch.ops.aten.sigmoid.default
        ):
            attn_output, sigmoid = rhs, lhs
        if not isinstance(attn_output, fx.Node) or sigmoid is None:
            return False
        gate = sigmoid.args[0]
        if not isinstance(gate, fx.Node):
            return False
        for input_node in (attn_output, gate):
            val = input_node.meta.get("val")
            if not isinstance(val, torch.Tensor):
                return False
            tensors.append(val)
        break
    return len(tensors) == 2 and all(
        tensor.dtype == torch.bfloat16
        and tensor.ndim == 2
        and tensor.shape[-1] == _QWEN_TP2_ATTN_WIDTH
        and tensor.is_contiguous()
        for tensor in tensors
    )


class Gfx1201AiterSigmoidMulFp8GroupQuantPattern:
    """Match ``BF16(attn * sigmoid(gate)) -> native 1x128 FP8``."""

    def __init__(self) -> None:
        self.quant_matcher = MatcherQuantFP8(
            kFp8Dynamic128Sym,
            enabled=True,
            match_rocm_aiter=False,
        )
        self.fused_op = _get_fused_op()

    def register(self, pattern_pass: PatternMatcherPass) -> None:
        quant_matcher = self.quant_matcher
        fused_op = self.fused_op

        def pattern(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gated = attn_output * torch.sigmoid(gate)
            return quant_matcher(gated)

        def pattern_reversed(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            gated = torch.sigmoid(gate) * attn_output
            return quant_matcher(gated)

        def replacement(
            attn_output: torch.Tensor,
            gate: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            quantized = torch.empty_like(
                attn_output,
                dtype=_FP8_DTYPE,
            )
            scales = torch.empty(
                (attn_output.shape[0], _QWEN_TP2_ATTN_WIDTH // _GROUP_SIZE),
                dtype=torch.float32,
                device=attn_output.device,
            )
            fused_op(quantized, scales, attn_output, gate, _GROUP_SIZE)
            return quantized, scales

        inputs = [
            torch.empty(
                7,
                _QWEN_TP2_ATTN_WIDTH,
                dtype=torch.bfloat16,
                device="cuda",
            ),
            torch.empty(
                7,
                _QWEN_TP2_ATTN_WIDTH,
                dtype=torch.bfloat16,
                device="cuda",
            ),
        ]

        def trace_fn(*args: Any, **kwargs: Any) -> fx.GraphModule:
            graph_module = pm.fwd_only(*args, **kwargs)
            _fx_view_to_reshape(graph_module)
            return graph_module

        for candidate in (pattern, pattern_reversed):
            pm.register_replacement(
                candidate,
                replacement,
                inputs,
                trace_fn,
                pattern_pass,
                extra_check=_has_exact_runtime_shape,
            )


class RocmGfx1201AiterSigmoidMulQuantFusionPass(VllmPatternMatcherPass):
    """Apply only to the measured gfx1201 Qwen3.5-27B TP2 graph."""

    @enable_fake_mode
    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config)
        self.patterns = PatternMatcherPass(
            pass_name="rocm_gfx1201_aiter_sigmoid_mul_quant_fusion_pass"
        )
        if _is_exact_qwen_tp2_config(config):
            Gfx1201AiterSigmoidMulFp8GroupQuantPattern().register(self.patterns)
        self.dump_patterns(config, self.patterns)

    @VllmInductorPass.time_and_log
    def __call__(self, graph: fx.Graph) -> None:
        self.matched_count = self.patterns.apply(graph)
        VllmPatternMatcherPass.match_table[self.patterns.pass_name] += (
            self.matched_count
        )
        logger.debug(
            "%s replaced %s patterns", self.__class__.__name__, self.matched_count
        )

    def uuid(self) -> str:
        return self.hash_source(
            self,
            Gfx1201AiterSigmoidMulFp8GroupQuantPattern,
            _has_exact_runtime_shape,
            _is_exact_qwen_tp2_config,
        )
