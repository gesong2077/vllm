#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Capture one complete cold-prefix Qwen3.6 prefill through the API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import uuid
from pathlib import Path

from capture_qwen36_27b_fp8_decode_profile import (
    _load_model_token_metadata,
    _make_prompt,
    _post_control,
    _request,
    _trace_outputs,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Profile one complete cold 4608-token prefill request."
    )
    parser.add_argument(
        "--base-url", default=os.getenv("BASE_URL", "http://127.0.0.1:8000")
    )
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY"))
    parser.add_argument(
        "--model", default=os.getenv("SERVED_MODEL_NAME", "Qwen3.6-27B")
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(os.getenv("MODEL_PATH", "/mnt/models/Qwen3.6-27B-FP8")),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ["PROFILE_DIR"])
        if os.getenv("PROFILE_DIR")
        else None,
        required=not bool(os.getenv("PROFILE_DIR")),
    )
    parser.add_argument("--prompt-length", type=int, default=4608)
    parser.add_argument("--seed", type=int, default=12014608)
    parser.add_argument("--request-timeout", type=float, default=1800.0)
    parser.add_argument("--stop-timeout", type=float, default=1800.0)
    parser.add_argument("--expected-workers", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.api_key:
        raise SystemExit("set VLLM_API_KEY or pass --api-key")
    if args.prompt_length < 1 or args.expected_workers < 1:
        raise SystemExit("prompt length and worker count must be positive")

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    traces, tables = _trace_outputs(output_dir)
    if traces or tables:
        raise SystemExit(f"output directory already contains a profile: {output_dir}")
    profiler_config_path = output_dir / "profiler_config.json"
    if profiler_config_path.exists():
        profiler_config = json.loads(profiler_config_path.read_text(encoding="utf-8"))
        if profiler_config.get("max_iterations") != 2:
            raise SystemExit("prefill capture requires max_iterations=2")

    base_url = args.base_url.rstrip("/")
    with _request(
        f"{base_url}/health", args.api_key, timeout=args.request_timeout
    ) as response:
        response.read()

    vocab_size, special_ids = _load_model_token_metadata(args.model_path)
    prompt = _make_prompt(
        args.prompt_length, args.seed, vocab_size, special_ids
    )
    prompt_sha256 = hashlib.sha256(
        json.dumps(prompt, separators=(",", ":")).encode()
    ).hexdigest()
    run_uuid = uuid.uuid4().hex
    payload = {
        "model": args.model,
        "prompt": prompt,
        "add_special_tokens": False,
        "max_tokens": 1,
        "temperature": 0,
        "seed": args.seed,
        "ignore_eos": True,
        "stream": False,
        "return_token_ids": True,
        "cache_salt": f"gfx1201-prefill-profile-{run_uuid}",
        "request_id": f"gfx1201-prefill-profile-{run_uuid}",
    }

    start_seconds = _post_control(
        f"{base_url}/start_profile", args.api_key, args.request_timeout
    )
    request_started = time.monotonic()
    request_error: BaseException | None = None
    response_payload = None
    try:
        with _request(
            f"{base_url}/v1/completions",
            args.api_key,
            payload=payload,
            timeout=args.request_timeout,
        ) as response:
            response_payload = json.load(response)
    except BaseException as exc:
        request_error = exc
    request_seconds = time.monotonic() - request_started

    stop_seconds = None
    try:
        stop_seconds = _post_control(
            f"{base_url}/stop_profile", args.api_key, args.stop_timeout
        )
    except BaseException as stop_exc:
        if request_error is None:
            request_error = stop_exc

    traces, tables = _trace_outputs(output_dir)
    usage = response_payload.get("usage", {}) if isinstance(response_payload, dict) else {}
    metadata = {
        "base_url": base_url,
        "model": args.model,
        "model_path": str(args.model_path.resolve()),
        "prompt_length_requested": args.prompt_length,
        "prompt_tokens_returned": usage.get("prompt_tokens"),
        "completion_tokens_returned": usage.get("completion_tokens"),
        "prompt_seed": args.seed,
        "prompt_token_ids_sha256": prompt_sha256,
        "profile_steps_server_cap": 2,
        "expected_workers": args.expected_workers,
        "start_profile_seconds": start_seconds,
        "stop_profile_seconds": stop_seconds,
        "request_seconds": request_seconds,
        "trace_files": traces,
        "cuda_time_total_files": tables,
    }
    (output_dir / "capture_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if request_error is not None:
        raise request_error
    if usage.get("prompt_tokens") != args.prompt_length:
        raise RuntimeError(
            "server returned an unexpected prompt length: "
            f"{usage.get('prompt_tokens')} != {args.prompt_length}"
        )
    if len(traces) != args.expected_workers:
        raise RuntimeError(
            f"expected {args.expected_workers} worker traces, found {len(traces)}"
        )
    print(
        f"Captured cold prefill profile in {output_dir} "
        f"({request_seconds:.3f}s API time).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
