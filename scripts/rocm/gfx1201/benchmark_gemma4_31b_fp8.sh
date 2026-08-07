#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export MODEL_PATH=${MODEL_PATH:-/mnt/models/gemma-4-31B-it-heretic-FP8-Dynamic}
export SERVED_MODEL_NAME=${SERVED_MODEL_NAME:-gemma-4-31B-it}
export RESULT_DIR=${RESULT_DIR:-./r9700-gemma4-fp8-benchmark-results}

# The underlying runner is model-agnostic: it generates exact-length random
# token prompts against the OpenAI completions API and records telemetry.
exec "$SCRIPT_DIR/benchmark_qwen36_27b_fp8.sh" "$@"
