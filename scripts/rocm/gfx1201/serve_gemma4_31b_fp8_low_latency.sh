#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${VLLM_API_KEY:?Set VLLM_API_KEY before starting the server}"

MODEL_PATH=${MODEL_PATH:-/mnt/models/gemma-4-31B-it-heretic-FP8-Dynamic}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-gemma-4-31B-it}
HOST=${HOST:-0.0.0.0}
PORT=${PORT:-8000}
ATTENTION_BACKEND=${ATTENTION_BACKEND:-ROCM_AITER_UNIFIED_ATTN}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.90}

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/profile_common.sh"
gfx1201_init_source_env
gfx1201_run_preflight "$SCRIPT_DIR"

gfx1201_profile_export ATTENTION_BACKEND ROCM_AITER_UNIFIED_ATTN
gfx1201_profile_export HF_HUB_OFFLINE 1
gfx1201_profile_export VLLM_TARGET_DEVICE rocm
gfx1201_profile_export VLLM_ROCM_USE_AITER 1
gfx1201_profile_export VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION 1
gfx1201_profile_export VLLM_ROCM_GFX1201_AITER_PRESHUFFLED_FP8 1
gfx1201_profile_export VLLM_ROCM_GFX1201_PRESHUFFLED_FP8_SKINNY_CONFIG auto
gfx1201_profile_export VLLM_ROCM_GFX1201_ROW_MAJOR_FP8_SKINNY_CONFIG p16_y2_u2
# Gemma 4 alternates 50 sliding-window D256 layers with 10 full-attention
# D512 layers.  These are independent AITER Unified Attention schedules; the
# values below are the correctness-checked gfx1201 winners at 512--32768
# tokens.  In particular, reducing the split multiplier from four makes the
# D512 long-context kernel 19--73% slower.
gfx1201_profile_export AITER_GFX1201_DECODE_SPLIT_CU_MULTIPLIER 4
gfx1201_profile_export AITER_GFX1201_DECODE_2D_MAX_SEQLEN 2816
gfx1201_profile_export AITER_GFX1201_DECODE_2D_TILE_SIZE 32
gfx1201_profile_export AITER_GFX1201_DECODE_2D_WARPS 8
gfx1201_profile_export AITER_GFX1201_DECODE_2D_WAVES_PER_EU 1
gfx1201_profile_export AITER_GFX1201_DECODE_HEAD512_ATTN_WARPS 4
gfx1201_profile_export AITER_GFX1201_DECODE_HEAD512_WAVES_PER_EU 1
# Keep ordinary collectives on QuickReduce/PyNccl, but initialize AITER's
# IPC workspace for the graph-captured 1..8-token AllReduce+RMSNorm fusion.
# hidden=5376 correctness passes repeated eager/graph replay checks and the
# fused kernel is 1.84x--2.06x faster than PyNccl followed by RMSNorm.
gfx1201_profile_export VLLM_ROCM_USE_AITER_CUSTOM_AR 0
gfx1201_profile_export VLLM_ROCM_USE_AITER_FUSED_AR_RMS 1
# Use the validated gfx1201 TP2 size dispatcher: decode-size collectives stay
# on PyNCCL, while 1-96 MiB prefill collectives use QuickReduce. The upper end
# covers Gemma's 8192x5376 BF16 tensor (84 MiB).
gfx1201_profile_export VLLM_ROCM_QUICK_REDUCE_QUANTIZATION FP
gfx1201_profile_export VLLM_ROCM_GFX1201_QUICK_REDUCE_MAX_BLOCKS 64
gfx1201_profile_export FLASH_ATTENTION_TRITON_AMD_ENABLE TRUE

gfx1201_print_profile gemma4-31b-fp8-low-latency \
  "model=$MODEL_PATH attention=$ATTENTION_BACKEND batch_tokens=8192 seqs=16"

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
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --max-model-len 81920 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 16 \
  --kv-cache-dtype fp8 \
  --enable-auto-tool-choice \
  --reasoning-parser gemma4 \
  --tool-call-parser gemma4 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --enable-prefix-caching \
  --mamba-cache-mode align \
  --compilation-config '{"pass_config":{"fuse_allreduce_rms":true,"enable_qk_norm_rope_fusion":true}}' \
  --host "$HOST" \
  --port "$PORT" \
  --api-key "$VLLM_API_KEY" \
  "$@"
