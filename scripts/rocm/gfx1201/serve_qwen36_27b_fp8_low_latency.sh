#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${VLLM_API_KEY:?Set VLLM_API_KEY before starting the server}"

MODEL_PATH=${MODEL_PATH:-/mnt/models/Qwen3.6-27B-FP8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3.6-27B}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
ENABLE_MTP=${ENABLE_MTP:-0}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-ROCM_AITER_UNIFIED_ATTN}

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/profile_common.sh"
gfx1201_init_source_env
gfx1201_run_preflight "$SCRIPT_DIR"

# Validated profiles ignore stale tuning variables from the caller. Set
# GFX1201_ALLOW_UNVALIDATED_ENV_OVERRIDES=1 only for an explicit A/B test.
gfx1201_profile_export ATTENTION_BACKEND ROCM_AITER_UNIFIED_ATTN
gfx1201_profile_export HF_HUB_OFFLINE 1
gfx1201_profile_export VLLM_TARGET_DEVICE rocm
gfx1201_profile_export VLLM_ROCM_USE_AITER 1
gfx1201_profile_export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION 1
# Keep plain collectives on QuickReduce/PyNccl.  Initialize AITER Custom AR
# only for graph-captured token_num=1..8 fused AllReduce+RMSNorm paths,
# including the group-FP8 quant/BF16 sparse-indexer form used by Qwen3.6.
gfx1201_profile_export VLLM_ROCM_USE_AITER_CUSTOM_AR 0
gfx1201_profile_export VLLM_ROCM_USE_AITER_FUSED_AR_RMS 1
# Fuse the 16 full-attention layers' BF16 output gate with the following
# 1x128 FP8 activation quantizer.  This path is guarded to gfx1201/Qwen TP2
# and retains the unfused graph when explicitly disabled for rollback.
gfx1201_profile_export VLLM_ROCM_GFX1201_FUSED_ATTN_GATE_QUANT 1
# Use AITER's fused VK-layout GDN prefill pipeline only on its exact validated
# gfx1201/Qwen TP2 contract. Runtime guards retain Triton/FLA as an unconditional
# fallback for every other layout or dtype.
gfx1201_profile_export VLLM_ROCM_GFX1201_AITER_GDN_PREFILL 1
gfx1201_profile_export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION FP
# Keep peer-spinning CTAs resident on R9700. The 64-block graph path is 4.1%
# faster at 5 MiB and 0.6% faster at 45 MiB than the inherited 1216-block cap.
gfx1201_profile_export VLLM_ROCM_GFX1201_QUICK_REDUCE_MAX_BLOCKS 64
# R9700 TP2 A/B: removing the generic 256-byte gap was prefill-neutral and
# improved no-MTP decode by 0.53-0.75% at every tested context length.
gfx1201_profile_export VLLM_ROCM_FP8_PADDING 0
gfx1201_profile_export AITER_GFX1201_DECODE_SPLIT_CU_MULTIPLIER 4
gfx1201_profile_export AITER_GFX1201_DECODE_2D_MAX_SEQLEN 2816
gfx1201_profile_export FLASH_ATTENTION_TRITON_AMD_ENABLE TRUE

speculative_args=()
if [[ "$ENABLE_MTP" == "1" ]]; then
  # Pin the validated R9700 MTP path as part of the launch profile.  These
  # variables used to inherit the caller's shell, so a stale debug export
  # could silently replace the FP8 local head with the 1.27-GiB/rank BF16
  # head, disable exact candidate refinement, or select a rejected M=3/4
  # skinny kernel.  Explicit A/B runs can still opt out through the common
  # GFX1201_ALLOW_UNVALIDATED_ENV_OVERRIDES escape hatch.
  gfx1201_profile_export VLLM_ROCM_MTP_FP8_LM_HEAD 1
  gfx1201_profile_export VLLM_ROCM_MTP_FP8_LM_HEAD_REFINE 1
  gfx1201_profile_export VLLM_ROCM_MTP_FP8_LM_HEAD_TOPK 1
  gfx1201_profile_export VLLM_ROCM_GFX1201_FP8_SKINNY_MTP_CONFIG production
  gfx1201_profile_export VLLM_ROCM_GFX1201_FP8_SKINNY_SCALE_DEDUP 0
  speculative_args=(--speculative-config '{"method":"mtp","num_speculative_tokens":3}')
fi

profile_details=(
  "model=$MODEL_PATH attention=$ATTENTION_BACKEND mtp=$ENABLE_MTP batch_tokens=8192 seqs=16"
)
if [[ "$ENABLE_MTP" == "1" ]]; then
  profile_details+=(
    "mtp_head=fp8-refine mtp_skinny=$VLLM_ROCM_GFX1201_FP8_SKINNY_MTP_CONFIG drafts=3"
  )
fi
gfx1201_print_profile qwen36-27b-fp8-low-latency "${profile_details[@]}"

exec "$VLLM_BIN" serve "$MODEL_PATH" \
  --tokenizer "$MODEL_PATH" \
  --chat-template "$MODEL_PATH/chat_template.jinja" \
  --served-model-name "$SERVED_MODEL_NAME" \
  --attention-backend "$ATTENTION_BACKEND" \
  --mm-encoder-attn-backend TRITON_ATTN \
  --mm-processor-cache-type shm \
  --limit-mm-per-prompt '{"video":0}' \
  --pipeline-parallel-size 1 \
  --data-parallel-size 1 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.88 \
  --max-model-len 81920 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 16 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --compilation-config '{"pass_config":{"fuse_act_quant":true,"fuse_allreduce_rms":true}}' \
  "${speculative_args[@]}" \
  --host "$HOST" \
  --port "$PORT" \
  --api-key "$VLLM_API_KEY" \
  "$@"
