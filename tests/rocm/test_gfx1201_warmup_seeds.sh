#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

REPO_ROOT=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
WARMUP="$REPO_ROOT/scripts/rocm/gfx1201/warmup_qwen36_27b_fp8.sh"
TMP_ROOT=$(mktemp -d)
trap 'rm -rf "$TMP_ROOT"' EXIT

mkdir -p "$TMP_ROOT/bin"
CALL_LOG="$TMP_ROOT/vllm-calls.log"

cat >"$TMP_ROOT/bin/curl" <<'EOF'
#!/usr/bin/env bash
exit 0
EOF

cat >"$TMP_ROOT/bin/vllm" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$*" >>"$CALL_LOG"
EOF

chmod +x "$TMP_ROOT/bin/curl" "$TMP_ROOT/bin/vllm"
export CALL_LOG

PATH="$TMP_ROOT/bin:$PATH" \
VLLM_API_KEY=test \
VLLM_BIN="$TMP_ROOT/bin/vllm" \
WARMUP_CONTEXTS='512 4608' \
WARMUP_CONCURRENCY=2 \
WARMUP_SEED_BASE=100000 \
  bash "$WARMUP"

mapfile -t calls <"$CALL_LOG"
[[ ${#calls[@]} -eq 3 ]]
[[ "${calls[0]}" == *'--random-input-len 512'* ]]
[[ "${calls[0]}" == *'--seed 100512'* ]]
[[ "${calls[1]}" == *'--random-input-len 4608'* ]]
[[ "${calls[1]}" == *'--seed 104608'* ]]
[[ "${calls[2]}" == *'--num-prompts 2'* ]]
[[ "${calls[2]}" == *'--max-concurrency 2'* ]]
[[ "${calls[2]}" == *'--seed 204729'* ]]

printf 'gfx1201 warmup seed tests passed\n'
