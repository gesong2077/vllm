#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${VLLM_API_KEY:?Set VLLM_API_KEY before starting the server}"

MODEL_PATH=${MODEL_PATH:-/mnt/models/Qwen3.6-27B-FP8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3.6-27B}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-ROCM_AITER_UNIFIED_ATTN}
# 16384/32 reduced output throughput by 3-12% in the gfx1201 TP2 sweep.
# Keeping the token budget at 8192 while allowing 32 resident requests gave
# the best measured throughput/latency Pareto point.
MAX_BATCHED_TOKENS=${MAX_BATCHED_TOKENS:-8192}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/profile_common.sh"
gfx1201_init_source_env
gfx1201_run_preflight "$SCRIPT_DIR"

gfx1201_profile_export ATTENTION_BACKEND ROCM_AITER_UNIFIED_ATTN
gfx1201_profile_export HF_HUB_OFFLINE 1
gfx1201_profile_export VLLM_TARGET_DEVICE rocm
gfx1201_profile_export VLLM_ROCM_USE_AITER 1
gfx1201_profile_export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION 1
# Plain collectives stay on QuickReduce/PyNccl.  AITER Custom AR is initialized
# only for the validated token_num=1..8 fused AR+RMSNorm(+group-FP8 quant)
# graph patterns; larger prefill graphs keep their native collective path.
gfx1201_profile_export VLLM_ROCM_USE_AITER_CUSTOM_AR 0
gfx1201_profile_export VLLM_ROCM_USE_AITER_FUSED_AR_RMS 1
gfx1201_profile_export VLLM_ROCM_GFX1201_FUSED_ATTN_GATE_QUANT 1
# Select the narrow, runtime-guarded gfx1201 AITER GDN prefill backend. Other
# models/layouts continue to fall back to the in-tree Triton/FLA implementation.
gfx1201_profile_export VLLM_ROCM_GFX1201_AITER_GDN_PREFILL 1
gfx1201_profile_export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION FP
gfx1201_profile_export VLLM_ROCM_GFX1201_QUICK_REDUCE_MAX_BLOCKS 64
# The generic ROCm FP8 storage gap is not beneficial on gfx1201: disabling it
# was prefill-neutral and consistently reduced decode TPOT in the TP2 sweep.
gfx1201_profile_export VLLM_ROCM_FP8_PADDING 0
gfx1201_profile_export AITER_GFX1201_DECODE_SPLIT_CU_MULTIPLIER 4
gfx1201_profile_export AITER_GFX1201_DECODE_2D_MAX_SEQLEN 2816
gfx1201_profile_export FLASH_ATTENTION_TRITON_AMD_ENABLE TRUE

gfx1201_print_profile qwen36-27b-fp8-throughput \
  "model=$MODEL_PATH attention=$ATTENTION_BACKEND batch_tokens=$MAX_BATCHED_TOKENS seqs=$MAX_NUM_SEQS"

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
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --compilation-config '{"pass_config":{"fuse_act_quant":true,"fuse_allreduce_rms":true}}' \
  --host "$HOST" \
  --port "$PORT" \
  --api-key "$VLLM_API_KEY" \
  "$@"
