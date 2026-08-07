#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Exercise runtime-only single-request, long-context and batched Triton keys
# that model profiling and HIP-Graph capture do not compile. The script is
# model-agnostic despite its compatibility filename.

set -euo pipefail

: "${VLLM_API_KEY:?Set VLLM_API_KEY for the warmup client}"

MODEL_PATH=${MODEL_PATH:-/mnt/models/Qwen3.6-27B-FP8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3.6-27B}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000}
WARMUP_CONCURRENCY=${WARMUP_CONCURRENCY:-16}
WARMUP_INPUT_LEN=${WARMUP_INPUT_LEN:-512}
WARMUP_OUTPUT_LEN=${WARMUP_OUTPUT_LEN:-4}
WARMUP_SEED_BASE=${WARMUP_SEED_BASE:-97001201}
read -r -a WARMUP_CONTEXTS <<< \
  "${WARMUP_CONTEXTS:-512 4608 8704 12800 16896 20992 25088 29184 32768}"

VLLM_SOURCE_ENV=${VLLM_SOURCE_ENV:-/opt/apps/vllm-rocm/vllm-v0.25.1-source-env}
VLLM_BIN=${VLLM_BIN:-"$VLLM_SOURCE_ENV/bin/vllm"}
if [[ ! -x "$VLLM_BIN" ]]; then
  echo "vLLM executable not found: $VLLM_BIN" >&2
  exit 2
fi
export PATH="$VLLM_SOURCE_ENV/bin:$PATH"

for _ in {1..180}; do
  if curl --fail --silent --output /dev/null \
    --header "Authorization: Bearer $VLLM_API_KEY" \
    "$BASE_URL/health"; then
    break
  fi
  sleep 1
done

curl --fail --silent --output /dev/null \
  --header "Authorization: Bearer $VLLM_API_KEY" \
  "$BASE_URL/health"

# Warm each cold-prefix context once. This deliberately exercises the physical
# chunks produced by mamba-cache-mode=align (for example, logical 4608 becomes
# M=4160 plus M=448). Seeds do not overlap with the benchmark runner's recorded
# seed, so compilation cannot turn scored requests into prefix-cache hits.
for context in "${WARMUP_CONTEXTS[@]}"; do
  OPENAI_API_KEY="$VLLM_API_KEY" "$VLLM_BIN" bench serve \
    --backend openai \
    --base-url "$BASE_URL" \
    --endpoint /v1/completions \
    --model "$SERVED_MODEL_NAME" \
    --tokenizer "$MODEL_PATH" \
    --dataset-name random \
    --random-input-len "$context" \
    --random-output-len "$WARMUP_OUTPUT_LEN" \
    --num-prompts 1 \
    --max-concurrency 1 \
    --request-rate inf \
    --ignore-eos \
    --temperature 0 \
    --seed "$((WARMUP_SEED_BASE + context))"
done

# Compile the full 8192-token batch and multi-sequence decode keys separately.
OPENAI_API_KEY="$VLLM_API_KEY" "$VLLM_BIN" bench serve \
  --backend openai \
  --base-url "$BASE_URL" \
  --endpoint /v1/completions \
  --model "$SERVED_MODEL_NAME" \
  --tokenizer "$MODEL_PATH" \
  --dataset-name random \
  --random-input-len "$WARMUP_INPUT_LEN" \
  --random-output-len "$WARMUP_OUTPUT_LEN" \
  --num-prompts "$WARMUP_CONCURRENCY" \
  --max-concurrency "$WARMUP_CONCURRENCY" \
  --request-rate inf \
  --ignore-eos \
  --temperature 0 \
  --seed "$((WARMUP_SEED_BASE + 104729))"
