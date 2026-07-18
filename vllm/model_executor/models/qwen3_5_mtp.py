# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only Qwen3_5 MTP model."""

from collections.abc import Iterable

import torch
from torch import nn

from vllm._aiter_ops import rocm_aiter_ops
from vllm import _custom_ops as ops
from vllm import envs
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import LocalArgmaxMixin
from vllm.model_executor.models.qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5Model,
    Qwen3_5RMSNorm,
)
from vllm.model_executor.models.qwen3_next import (
    QwenNextMixtureOfExperts,
    _all_gather_hidden_and_residual,
    _is_shared_expert_fse_compatible,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5TextConfig
from vllm.transformers_utils.configs.qwen3_5_moe import Qwen3_5MoeTextConfig
from vllm.utils.deep_gemm import per_block_cast_to_fp8

from .interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    _require_is_multimodal,
)
from .utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    _merge_multimodal_embeddings,
    make_empty_intermediate_tensors_factory,
    maybe_fuse_shared_experts,
    maybe_prefix,
)

logger = init_logger(__name__)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class Qwen3_5MultiTokenPredictor(nn.Module):
    hf_to_vllm_mapper = Qwen3_5Model.hf_to_vllm_mapper

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()

        model_config = vllm_config.model_config
        quant_config = vllm_config.quant_config

        config: Qwen3_5TextConfig | Qwen3_5MoeTextConfig = model_config.hf_text_config

        self.config = config

        self.vocab_size = config.vocab_size

        self.mtp_start_layer_idx = config.num_hidden_layers
        self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)

        self.embed_tokens = VocabParallelEmbedding(
            self.vocab_size,
            config.hidden_size,
        )

        # Workaround: mtp.fc is stored as BF16 in NVFP4 checkpoints but is
        # missing from hf_quant_config.json exclude_modules. Force unquantized.
        # Ref: https://github.com/vllm-project/vllm/pull/38650
        # Ref: https://github.com/NVIDIA/Model-Optimizer/pull/1124
        fc_quant = (
            None
            if (quant_config and quant_config.get_name() == "modelopt_fp4")
            else quant_config
        )
        self.fc = ColumnParallelLinear(
            self.config.hidden_size * 2,
            self.config.hidden_size,
            gather_output=True,
            bias=False,
            return_bias=False,
            quant_config=fc_quant,
            prefix=f"{prefix}.fc",
        )

        self.layers = torch.nn.ModuleList(
            Qwen3_5DecoderLayer(
                vllm_config,
                layer_type="full_attention",
                prefix=f"{prefix}.layers.{idx}",
            )
            for idx in range(self.num_mtp_layers)
        )

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

        self.norm = Qwen3_5RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_input_ids(input_ids)
            assert hidden_states.shape[-1] == inputs_embeds.shape[-1]
            inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
            hidden_states = self.pre_fc_norm_hidden(hidden_states)
            hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)
            hidden_states = self.fc(hidden_states)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]

        current_step_idx = spec_step_idx % self.num_mtp_layers
        mtp_layer = self.layers[current_step_idx]
        hidden_states, residual = mtp_layer(
            positions=positions,
            hidden_states=hidden_states,
            residual=residual,
        )

        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )

        if mtp_layer.use_attn_reduce_scatter_for_moe:
            hidden_states, residual = _all_gather_hidden_and_residual(
                hidden_states,
                residual,
                positions.shape[-1],
                self.config.hidden_size,
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = maybe_fuse_shared_experts(
            weights,
            enabled=rocm_aiter_ops.is_fusion_moe_shared_experts_enabled()
            and _is_shared_expert_fse_compatible(
                get_current_vllm_config().quant_config
            ),
            n_routed_experts=getattr(self.config, "num_experts", 0),
            n_shared_experts=1,
            ckpt_prefix="mlp.shared_expert",
        )
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        # positions is of shape (3, seq_len) if mrope is enabled for qwen2-vl,
        # otherwise (seq_len, ).
        "positions": -1,
        "intermediate_tensors": 0,
        "inputs_embeds": 0,
        "hidden_states": 0,
    }
)
class Qwen3_5MTP(LocalArgmaxMixin, nn.Module, SupportsMultiModal):
    packed_modules_mapping = {
        "qkv_proj": [
            "q_proj",
            "k_proj",
            "v_proj",
        ],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        config = vllm_config.model_config.hf_text_config
        self.vllm_config = vllm_config
        cache_config = vllm_config.cache_config
        if cache_config.mamba_cache_mode == "all":
            raise NotImplementedError(
                "Qwen3_5MTP currently does not support 'all' prefix caching, "
                "please use '--mamba-cache-mode=align' instead"
            )

        self.quant_config = vllm_config.quant_config

        super().__init__()
        self.config = config
        self.model = Qwen3_5MultiTokenPredictor(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "mtp")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=self.quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self._fp8_local_argmax_enabled = False
        self._fp8_local_argmax_cu_count = 0
        self._fp8_local_argmax_refine_enabled = False
        self._fp8_local_argmax_topk = 1

    @torch.inference_mode()
    def prepare_local_argmax(self) -> None:
        """Build an RDNA4-only FP8 lm_head copy for greedy MTP drafting.

        Qwen3.5's TP2 lm_head shard is roughly 1.27 GB in BF16 and is scanned
        once for every draft token.  A 128x128 block-FP8 copy cuts that traffic
        in half without changing the target model or token embeddings.
        """
        if not envs.VLLM_ROCM_MTP_FP8_LM_HEAD:
            return
        weight = getattr(self.lm_head, "weight", None)
        bias = getattr(self.lm_head, "bias", None)
        if not isinstance(weight, torch.Tensor) or not weight.is_cuda:
            return
        props = torch.cuda.get_device_properties(weight.device)
        if "gfx1201" not in getattr(props, "gcnArchName", ""):
            return
        if (
            weight.dtype not in (torch.float16, torch.bfloat16)
            or weight.ndim != 2
            or weight.shape[0] % 128 != 0
            or weight.shape[1] % 128 != 0
            or bias is not None
            or self.lm_head.num_added_embeddings != 0
            or not isinstance(
                self.lm_head.quant_method, UnquantizedEmbeddingMethod
            )
        ):
            return

        weight_fp8, weight_scale = per_block_cast_to_fp8(
            weight, [128, 128], use_ue8m0=False
        )
        self.register_buffer(
            "_local_argmax_weight_fp8", weight_fp8, persistent=False
        )
        self.register_buffer(
            "_local_argmax_weight_scale", weight_scale.float(), persistent=False
        )
        self._fp8_local_argmax_enabled = True
        self._fp8_local_argmax_cu_count = props.multi_processor_count
        rocm_ops = getattr(torch.ops, "_rocm_C", None)
        self._fp8_local_argmax_refine_enabled = (
            envs.VLLM_ROCM_MTP_FP8_LM_HEAD_REFINE
            and rocm_ops is not None
            and hasattr(rocm_ops, "fp8_lm_head_refine")
        )
        self._fp8_local_argmax_topk = min(
            envs.VLLM_ROCM_MTP_FP8_LM_HEAD_TOPK, weight.shape[0]
        )
        torch.accelerator.empty_cache()
        logger.info(
            "Prepared block-FP8 Qwen3.5 MTP lm_head for local argmax "
            "(shape=%s).",
            tuple(weight.shape),
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.model.embed_input_ids,
            is_multimodal=is_multimodal,
        )

        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds

        is_multimodal = _require_is_multimodal(is_multimodal)

        inputs_embeds = _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

        return inputs_embeds

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ):
        hidden_states = self.model(
            input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds
        )
        return hidden_states

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        spec_step_idx: int = 0,
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Select greedy tokens without gathering every vocabulary logit."""
        # The RDNA4 skinny block-FP8 kernel has specialized entry points for
        # one through eight rows. Larger speculative batches must use the
        # regular BF16 head instead of reaching its unsupported-N error path.
        if self._fp8_local_argmax_enabled and hidden_states.shape[0] <= 8:
            hidden_fp8, hidden_scale = per_token_group_quant_fp8(
                hidden_states.contiguous(),
                128,
                column_major_scales=False,
                use_ue8m0=False,
            )
            logits = ops.wvSplitKQBlock(
                self._local_argmax_weight_fp8,
                hidden_fp8,
                self.lm_head.weight.dtype,
                hidden_scale,
                self._local_argmax_weight_scale,
                self._fp8_local_argmax_cu_count,
            )
            if self._fp8_local_argmax_refine_enabled:
                num_pad = self.lm_head.shard_indices.num_org_vocab_padding
                if num_pad > 0:
                    logits[..., -num_pad:] = -float("inf")
                local_values, local_indices = ops.fp8_lm_head_refine(
                    logits,
                    hidden_states.contiguous(),
                    self.lm_head.weight,
                )
                return self.logits_processor.get_top_tokens_from_local_candidates(
                    self.lm_head,
                    local_values.unsqueeze(-1),
                    local_indices.unsqueeze(-1),
                )
            if self._fp8_local_argmax_topk == 1:
                return self.logits_processor.get_top_tokens_from_local_logits(
                    self.lm_head, logits
                )

            # FP8 is used only as a fast full-vocabulary shortlist. Re-score a
            # handful of rows from the shared original head with FP32
            # accumulation, then round to the original logits dtype before the
            # TP argmax reduction. This recovers BF16 draft choices without
            # scanning the 1.27-GB BF16 shard for every speculative token.
            num_pad = self.lm_head.shard_indices.num_org_vocab_padding
            if num_pad > 0:
                logits[..., -num_pad:] = -float("inf")
            candidate_indices = logits.topk(
                self._fp8_local_argmax_topk, dim=-1, sorted=False
            ).indices
            candidate_weights = self.lm_head.weight[candidate_indices]
            candidate_logits = (
                candidate_weights.float()
                * hidden_states.float().unsqueeze(-2)
            ).sum(dim=-1)
            candidate_logits = candidate_logits.to(self.lm_head.weight.dtype)
            return self.logits_processor.get_top_tokens_from_local_candidates(
                self.lm_head, candidate_logits, candidate_indices
            )
        return self.logits_processor.get_top_tokens(self.lm_head, hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        def remap_weight_names(weights):
            for name, weight in weights:
                if name.startswith("mtp."):
                    name = name.replace("mtp.", "model.")
                elif any(key in name for key in ["embed_tokens", "lm_head"]):
                    if "embed_tokens" in name:
                        name = name.replace("language_model.", "")
                else:
                    continue
                yield name, weight

        loader = AutoWeightsLoader(self)
        return loader.load_weights(remap_weight_names(weights))


class Qwen3_5MoeMTP(Qwen3_5MTP, QwenNextMixtureOfExperts):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.set_moe_parameters()
