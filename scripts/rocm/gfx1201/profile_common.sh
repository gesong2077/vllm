#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

# Shared helpers for the validated gfx1201 launch profiles. This file is meant
# to be sourced; it deliberately does not change shell options.

gfx1201_init_source_env() {
  VLLM_SOURCE_ENV=${VLLM_SOURCE_ENV:-/opt/apps/vllm-rocm/vllm-v0.25.1-source-env}
  VLLM_BIN=${VLLM_BIN:-"$VLLM_SOURCE_ENV/bin/vllm"}
  if [[ ! -x "$VLLM_BIN" ]]; then
    printf '[gfx1201 profile] ERROR: vLLM executable not found: %s\n' \
      "$VLLM_BIN" >&2
    return 2
  fi
  export PATH="$VLLM_SOURCE_ENV/bin:$PATH"
  # These are launcher variables, not vLLM configuration variables. Do not
  # leak them into the child where the VLLM_* unknown-variable audit warns.
  export -n VLLM_SOURCE_ENV VLLM_BIN 2>/dev/null || true
}

gfx1201_profile_export() {
  local name=$1
  local validated_value=$2
  local allow_overrides=${GFX1201_ALLOW_UNVALIDATED_ENV_OVERRIDES:-0}

  if [[ "$allow_overrides" == "1" && -v "$name" ]]; then
    export "$name"
    return
  fi
  printf -v "$name" '%s' "$validated_value"
  export "$name"
}

gfx1201_run_preflight() {
  local script_dir=$1
  if [[ "${R9700_PERFORMANCE_PREFLIGHT:-1}" == "0" ]]; then
    return
  fi
  R9700_PERFORMANCE_PREFLIGHT_MODE=${R9700_PERFORMANCE_PREFLIGHT_MODE:-strict}
  export R9700_PERFORMANCE_PREFLIGHT_MODE
  bash "$script_dir/check_r9700_performance.sh"
}

gfx1201_print_profile() {
  local profile=$1
  shift
  printf '[gfx1201 profile] profile=%s vllm=%s\n' \
    "$profile" "$(readlink -f -- "$VLLM_BIN")" >&2
  printf '[gfx1201 profile] %s\n' "$@" >&2
}
