# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx12-only AITER gated-RMSNorm + native FP8 group-quant fusion."""

from typing import Any

import torch
import torch._inductor.pattern_matcher as pm
from torch import fx
from torch._inductor.pattern_matcher import PatternMatcherPass
from torch._ops import OpOverload

from vllm.config import VllmConfig, get_layers_from_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
)

from ..inductor_pass import enable_fake_mode
from ..vllm_inductor_pass import (
    VllmInductorPass,
    VllmPatternMatcherPass,
    _fx_view_to_reshape,
)
from .matcher_utils import MatcherQuantFP8, MatcherRMSNormGated

logger = init_logger(__name__)


def _get_fused_op() -> OpOverload:
    return torch.ops.vllm.rocm_aiter_fused_rms_gated_fp8_group_quant.default


class Gfx12AiterRMSNormGatedFp8GroupQuantPattern:
    """Match per-head gated RMSNorm followed by native 1x128 FP8 quant."""

    def __init__(self, epsilon: float, num_heads: int, head_dim: int) -> None:
        self.epsilon = epsilon
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.fused_op = _get_fused_op()
        self.rmsnorm_gated_matcher = MatcherRMSNormGated(epsilon)
        # gfx12 keeps QuantFP8 on vLLM's native _C op. Do not require or
        # enable AITER's group quantization path.
        self.quant_matcher = MatcherQuantFP8(
            kFp8Dynamic128Sym,
            enabled=True,
            match_rocm_aiter=False,
        )

    def register(self, pattern_pass: PatternMatcherPass) -> None:
        num_heads = self.num_heads
        head_dim = self.head_dim
        hidden_dim = num_heads * head_dim
        quant_matcher = self.quant_matcher
        rmsnorm_gated_matcher = self.rmsnorm_gated_matcher
        fused_op = self.fused_op

        def norm_and_flatten_inputs(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
        ) -> torch.Tensor:
            x_flat = x.reshape(-1, head_dim)
            z_flat = z.reshape(-1, head_dim)
            return rmsnorm_gated_matcher(x_flat, z_flat, weight)

        def pattern_direct_merge(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            num_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # NoOpEliminationPass can fold the restore+flatten chain before
            # this fusion runs, leaving one direct merge reshape.
            normed = norm_and_flatten_inputs(x, z, weight)
            merged = normed.reshape(num_tokens, hidden_dim)
            return quant_matcher(merged)

        def pattern_restore_then_merge(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            num_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # Other Inductor paths retain both model-level reshapes at this
            # point. Register the structurally equivalent two-step sibling.
            normed = norm_and_flatten_inputs(x, z, weight)
            restored = normed.reshape(num_tokens, num_heads, head_dim)
            merged = restored.reshape(num_tokens, hidden_dim)
            return quant_matcher(merged)

        def pattern_flat_direct_merge(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            num_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # The model explicitly flattens [tokens, heads, dim] before the
            # gated norm.  Depending on Inductor canonicalisation, those
            # input reshapes may sit outside the candidate subgraph.  Match
            # from the already-contiguous 2D tensors as well; this is also
            # insensitive to whether z needed a clone to become contiguous.
            normed = rmsnorm_gated_matcher(x, z, weight)
            return quant_matcher(normed.reshape(num_tokens, hidden_dim))

        def pattern_flat_restore_then_merge(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            num_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            normed = rmsnorm_gated_matcher(x, z, weight)
            restored = normed.reshape(num_tokens, num_heads, head_dim)
            return quant_matcher(restored.reshape(num_tokens, hidden_dim))

        def replacement(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            num_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            x_flat = x.reshape(-1, head_dim)
            z_flat = z.reshape(-1, head_dim)
            quantized, scales = fused_op(
                x=x_flat,
                weight=weight,
                bias=None,
                z=z_flat,
                eps=self.epsilon,
                norm_before_gate=True,
                activation="silu",
                group_size=head_dim,
            )
            return (
                quantized.reshape(num_tokens, hidden_dim),
                scales.reshape(num_tokens, num_heads),
            )

        def replacement_flat(
            x: torch.Tensor,
            z: torch.Tensor,
            weight: torch.Tensor,
            num_tokens: int,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            quantized, scales = fused_op(
                x=x,
                weight=weight,
                bias=None,
                z=z,
                eps=self.epsilon,
                norm_before_gate=True,
                activation="silu",
                group_size=head_dim,
            )
            return (
                quantized.reshape(num_tokens, hidden_dim),
                scales.reshape(num_tokens, num_heads),
            )

        x = torch.empty(
            7,
            num_heads,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        z = torch.empty_like(x)
        # Qwen GDN's gate is a view into the fused projection output.  Its
        # logical shape is [tokens, heads, dim], but the token stride still
        # spans the complete projection (8192 for the 27B model).  Flattening
        # that view therefore materializes aten.clone(contiguous_format)
        # before the reshape.  Trace a non-contiguous sibling so the matcher
        # sees the same clone+reshape chain as the real compiled graph.
        z_noncontiguous = torch.empty_strided(
            (7, num_heads, head_dim),
            (hidden_dim + head_dim, head_dim, 1),
            dtype=torch.bfloat16,
            device="cuda",
        )
        weight = torch.empty(head_dim, dtype=torch.bfloat16, device="cuda")

        def trace_fn(*args: Any, **kwargs: Any) -> fx.GraphModule:
            graph_module = pm.fwd_only(*args, **kwargs)
            _fx_view_to_reshape(graph_module)
            return graph_module

        x_flat = torch.empty(
            7 * num_heads,
            head_dim,
            dtype=torch.bfloat16,
            device="cuda",
        )
        z_flat = torch.empty_like(x_flat)
        for pattern in (pattern_flat_direct_merge, pattern_flat_restore_then_merge):
            pm.register_replacement(
                pattern,
                replacement_flat,
                [x_flat, z_flat, weight],
                trace_fn,
                pattern_pass,
                scalar_workaround={"num_tokens": 7},
            )

        for pattern in (pattern_direct_merge, pattern_restore_then_merge):
            for z_example in (z, z_noncontiguous):
                pm.register_replacement(
                    pattern,
                    replacement,
                    [x, z_example, weight],
                    trace_fn,
                    pattern_pass,
                    scalar_workaround={"num_tokens": 7},
                )


class RocmGfx12AiterGatedRMSNormQuantFusionPass(VllmPatternMatcherPass):
    """Fuse only Qwen-style GDN gated RMSNorm + native FP8 quant on gfx12."""

    @enable_fake_mode
    def __init__(self, config: VllmConfig) -> None:
        super().__init__(config)
        self.patterns = PatternMatcherPass(
            pass_name="rocm_gfx12_aiter_gated_rms_quant_fusion_pass"
        )

        from vllm.model_executor.layers.mamba.gdn.base import (
            GatedDeltaNetAttention,
        )

        gdn_layers = get_layers_from_vllm_config(
            config,
            GatedDeltaNetAttention,  # type: ignore[type-abstract]
        )
        shapes: set[tuple[int, int]] = set()
        for layer in gdn_layers.values():
            num_heads = getattr(layer, "num_v_heads", None) or getattr(
                layer, "num_heads", None
            )
            head_dim = getattr(layer, "head_v_dim", None) or getattr(
                layer, "head_dim", None
            )
            if num_heads is None or head_dim is None:
                continue
            shapes.add((num_heads // layer.tp_size, head_dim))

        for epsilon in (1e-5, 1e-6):
            for num_heads, head_dim in shapes:
                if head_dim == 128:
                    Gfx12AiterRMSNormGatedFp8GroupQuantPattern(
                        epsilon,
                        num_heads,
                        head_dim,
                    ).register(self.patterns)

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
            Gfx12AiterRMSNormGatedFp8GroupQuantPattern,
        )
