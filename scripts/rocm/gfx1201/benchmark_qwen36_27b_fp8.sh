#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${VLLM_API_KEY:?Set VLLM_API_KEY for the benchmark client}"

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
MODEL_PATH=${MODEL_PATH:-/mnt/models/Qwen3.6-27B-FP8}
SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-Qwen3.6-27B}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000}
RESULT_DIR=${RESULT_DIR:-./r9700-benchmark-results}
NUM_PROMPTS=${NUM_PROMPTS:-5}
OUTPUT_LEN=${OUTPUT_LEN:-256}
MAX_CONCURRENCY=${MAX_CONCURRENCY:-1}
RUN_SEED=${RUN_SEED:-${SEED_OFFSET:-$(date -u +%s)}}
RUN_WARMUP=${RUN_WARMUP:-1}
read -r -a CONTEXTS <<< \
  "${CONTEXTS:-512 4608 8704 12800 16896 20992 25088 29184 32768}"

# Make the runner reproducible without requiring the renamed source
# environment to be activated in the caller's shell.
VLLM_SOURCE_ENV=${VLLM_SOURCE_ENV:-/opt/apps/vllm-rocm/vllm-v0.25.1-source-env}
VLLM_BIN=${VLLM_BIN:-"$VLLM_SOURCE_ENV/bin/vllm"}
PYTHON_BIN=${PYTHON_BIN:-"$VLLM_SOURCE_ENV/bin/python"}
if [[ ! -x "$VLLM_BIN" || ! -x "$PYTHON_BIN" ]]; then
  echo "source environment is incomplete: $VLLM_SOURCE_ENV" >&2
  exit 2
fi
export PATH="$VLLM_SOURCE_ENV/bin:$PATH"

mkdir -p "$RESULT_DIR"
if compgen -G "$RESULT_DIR/ctx-*.json" >/dev/null; then
  echo "result directory already contains ctx-*.json: $RESULT_DIR" >&2
  echo "use a new directory to avoid mixing runs" >&2
  exit 2
fi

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

# Runtime shape keys are not all covered by model profiling or HIP Graph
# capture. In particular, mamba-cache-mode=align turns a 4608-token prompt
# into physical M=4160 and M=448 scheduler chunks. Compile every scored
# context before collecting results so first-request Triton/attention JIT
# cannot silently lower the reported prefill rate.
if [[ "$RUN_WARMUP" == "1" ]]; then
  # Derive warmup prompts from this run while keeping them disjoint from the
  # scored prompts. This prevents a second benchmark on the same live server
  # from silently turning warmup into a prefix-cache hit.
  WARMUP_SEED_BASE=$((RUN_SEED + 314159265)) \
  WARMUP_CONTEXTS="${CONTEXTS[*]}" \
  WARMUP_CONCURRENCY="$MAX_CONCURRENCY" \
  MODEL_PATH="$MODEL_PATH" \
  SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
  BASE_URL="$BASE_URL" \
    "$SCRIPT_DIR/warmup_qwen36_27b_fp8.sh"
elif [[ "$RUN_WARMUP" != "0" ]]; then
  echo "RUN_WARMUP must be 0 or 1, got: $RUN_WARMUP" >&2
  exit 2
fi

{
  printf 'started_utc=%q\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'vllm_bin=%q\n' "$(readlink -f -- "$VLLM_BIN")"
  printf 'model_path=%q\n' "$MODEL_PATH"
  printf 'served_model_name=%q\n' "$SERVED_MODEL_NAME"
  printf 'base_url=%q\n' "$BASE_URL"
  printf 'contexts=%q\n' "${CONTEXTS[*]}"
  printf 'num_prompts=%q\n' "$NUM_PROMPTS"
  printf 'output_len=%q\n' "$OUTPUT_LEN"
  printf 'max_concurrency=%q\n' "$MAX_CONCURRENCY"
  printf 'run_seed=%q\n' "$RUN_SEED"
  printf 'run_warmup=%q\n' "$RUN_WARMUP"
} >"$RESULT_DIR/run-manifest.env"

for context in "${CONTEXTS[@]}"; do
  # A distinct seed per context prevents an earlier short prompt from becoming
  # a prefix-cache hit in a later, longer prompt.
  # RUN_SEED is generated per invocation and recorded in run-manifest.env.
  # Reusing it intentionally reproduces prompts, but requires a fresh server
  # when prefix caching is enabled.
  seed=$((context + RUN_SEED))
  /opt/rocm/bin/rocm-smi --showclocks --showpower --showtemp --json \
    >"$RESULT_DIR/ctx-$context-telemetry-before.json" || true
  OPENAI_API_KEY="$VLLM_API_KEY" "$VLLM_BIN" bench serve \
    --backend openai \
    --base-url "$BASE_URL" \
    --endpoint /v1/completions \
    --model "$SERVED_MODEL_NAME" \
    --tokenizer "$MODEL_PATH" \
    --dataset-name random \
    --random-input-len "$context" \
    --random-output-len "$OUTPUT_LEN" \
    --num-prompts "$NUM_PROMPTS" \
    --max-concurrency "$MAX_CONCURRENCY" \
    --request-rate inf \
    --ignore-eos \
    --temperature 0 \
    --seed "$seed" \
    --metric-percentiles 50,95,99 \
    --save-detailed \
    --save-result \
    --result-dir "$RESULT_DIR" \
    --result-filename "ctx-$context.json"
  /opt/rocm/bin/rocm-smi --showclocks --showpower --showtemp --json \
    >"$RESULT_DIR/ctx-$context-telemetry-after.json" || true
done

"$PYTHON_BIN" "$SCRIPT_DIR/summarize_benchmark_results.py" "$RESULT_DIR"
