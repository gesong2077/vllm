#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Start the validated low-latency profile with a bounded worker-only torch
# profiler. This wrapper does not change either production launcher.

set -euo pipefail

: "${VLLM_API_KEY:?Set VLLM_API_KEY before starting the server}"

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PROFILE_STEPS=${PROFILE_STEPS:-64}
PROFILE_ROOT=${PROFILE_ROOT:-/tmp/r9700-decode-profiles}

if ! [[ "$PROFILE_STEPS" =~ ^[1-9][0-9]*$ ]]; then
  echo "PROFILE_STEPS must be a positive integer" >&2
  exit 2
fi

if [[ -z "${PROFILE_DIR:-}" ]]; then
  run_id=$(date -u +%Y%m%dT%H%M%SZ)
  PROFILE_DIR="$PROFILE_ROOT/$run_id-$$"
fi
if [[ "$PROFILE_DIR" != /* ]]; then
  echo "PROFILE_DIR must be an absolute path: $PROFILE_DIR" >&2
  exit 2
fi
if [[ "$PROFILE_DIR" == *['"'\\$'\n'$'\r']* ]]; then
  echo "PROFILE_DIR contains a character that cannot be embedded in JSON" >&2
  exit 2
fi
if [[ -d "$PROFILE_DIR" ]] && find "$PROFILE_DIR" -mindepth 1 -print -quit \
    | grep -q .; then
  echo "PROFILE_DIR must be empty to avoid mixing traces: $PROFILE_DIR" >&2
  exit 2
fi
mkdir -p "$PROFILE_DIR"

profiler_config=$(printf '%s' \
  "{\"profiler\":\"torch\"," \
  "\"torch_profiler_dir\":\"$PROFILE_DIR\"," \
  "\"torch_profiler_with_stack\":false," \
  "\"torch_profiler_with_flops\":false," \
  "\"torch_profiler_use_gzip\":true," \
  "\"torch_profiler_dump_cuda_time_total\":true," \
  "\"torch_profiler_record_shapes\":false," \
  "\"torch_profiler_with_memory\":false," \
  "\"ignore_frontend\":true," \
  "\"delay_iterations\":0," \
  "\"max_iterations\":$PROFILE_STEPS}")

printf '%s\n' "$profiler_config" >"$PROFILE_DIR/profiler_config.json"
printf 'Decode profiler directory: %s\n' "$PROFILE_DIR" >&2
printf 'Worker profiling limit: %s engine iterations\n' "$PROFILE_STEPS" >&2

# The profile target is explicitly the no-MTP, batch-one decode path.
export ENABLE_MTP=0
exec "$SCRIPT_DIR/serve_qwen36_27b_fp8_low_latency.sh" \
  --profiler-config "$profiler_config" \
  "$@"
