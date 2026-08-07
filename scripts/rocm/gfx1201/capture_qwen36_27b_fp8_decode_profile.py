#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Capture a bounded decode-only torch profile through the OpenAI server."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


def _request(
    url: str,
    api_key: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout: float,
) -> Any:
    headers = {"Authorization": f"Bearer {api_key}"}
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload, separators=(",", ":")).encode()
        method = "POST"
    request = urllib.request.Request(
        url,
        data=data,
        headers=headers,
        method=method,
    )
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        raise RuntimeError(f"{method} {url} failed: HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{method} {url} failed: {exc}") from exc


def _post_control(url: str, api_key: str, timeout: float) -> float:
    started = time.monotonic()
    with _request(url, api_key, payload={}, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"POST {url} returned HTTP {response.status}")
        response.read()
    return time.monotonic() - started


def _find_int_values(value: Any, key: str) -> list[int]:
    found: list[int] = []
    if isinstance(value, dict):
        item = value.get(key)
        if isinstance(item, int):
            found.append(item)
        elif isinstance(item, list):
            found.extend(entry for entry in item if isinstance(entry, int))
        for child in value.values():
            found.extend(_find_int_values(child, key))
    elif isinstance(value, list):
        for child in value:
            found.extend(_find_int_values(child, key))
    return found


def _load_model_token_metadata(model_path: Path) -> tuple[int, set[int]]:
    config_path = model_path / "config.json"
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    vocab_sizes = _find_int_values(config, "vocab_size")
    if not vocab_sizes:
        raise RuntimeError(f"vocab_size is missing from {config_path}")
    special_ids: set[int] = set()
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        special_ids.update(_find_int_values(config, key))
    generation_path = model_path / "generation_config.json"
    if generation_path.exists():
        with generation_path.open(encoding="utf-8") as generation_file:
            generation_config = json.load(generation_file)
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            special_ids.update(_find_int_values(generation_config, key))
    return max(vocab_sizes), special_ids


def _make_prompt(
    length: int,
    seed: int,
    vocab_size: int,
    excluded_ids: set[int],
) -> list[int]:
    if vocab_size < 1024:
        raise ValueError(f"unexpectedly small vocabulary: {vocab_size}")
    rng = random.Random(seed)
    lower = min(256, vocab_size - 1)
    prompt: list[int] = []
    while len(prompt) < length:
        token_id = rng.randrange(lower, vocab_size)
        if token_id not in excluded_ids:
            prompt.append(token_id)
    return prompt


def _trace_outputs(output_dir: Path) -> tuple[list[str], list[str]]:
    traces = sorted(
        str(path.relative_to(output_dir))
        for path in output_dir.rglob("*.pt.trace.json*")
    )
    tables = sorted(
        str(path.relative_to(output_dir))
        for path in output_dir.rglob("profiler_out_*.txt")
    )
    return traces, tables


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a 512-token request, start profiling only after its first "
            "generated token, then flush the bounded worker traces."
        )
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("BASE_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument("--api-key", default=os.getenv("VLLM_API_KEY"))
    parser.add_argument(
        "--model", default=os.getenv("SERVED_MODEL_NAME", "Qwen3.6-27B")
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path(
            os.getenv("MODEL_PATH", "/mnt/models/Qwen3.6-27B-FP8")
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ["PROFILE_DIR"])
        if os.getenv("PROFILE_DIR")
        else None,
        required=not bool(os.getenv("PROFILE_DIR")),
    )
    parser.add_argument("--prompt-length", type=int, default=512)
    parser.add_argument("--profile-steps", type=int, default=64)
    parser.add_argument("--expected-workers", type=int, default=2)
    parser.add_argument(
        "--guard-tokens",
        type=int,
        default=16,
        help="Extra decode tokens that let the server-side step cap fire.",
    )
    parser.add_argument("--seed", type=int, default=120164)
    parser.add_argument("--request-timeout", type=float, default=600.0)
    parser.add_argument("--stop-timeout", type=float, default=1800.0)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if not args.api_key:
        raise SystemExit("set VLLM_API_KEY or pass --api-key")
    if (
        args.prompt_length < 1
        or args.profile_steps < 1
        or args.guard_tokens < 1
        or args.expected_workers < 1
    ):
        raise SystemExit("length, step, guard, and worker counts must be positive")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_traces, existing_tables = _trace_outputs(output_dir)
    if existing_traces or existing_tables:
        raise SystemExit(f"output directory already contains a profile: {output_dir}")
    profiler_config_path = output_dir / "profiler_config.json"
    if profiler_config_path.exists():
        with profiler_config_path.open(encoding="utf-8") as config_file:
            profiler_config = json.load(config_file)
        configured_steps = profiler_config.get("max_iterations")
        if configured_steps != args.profile_steps:
            raise SystemExit(
                "profile step mismatch: server config has "
                f"{configured_steps}, client requested {args.profile_steps}"
            )

    base_url = args.base_url.rstrip("/")
    with _request(
        f"{base_url}/health",
        args.api_key,
        timeout=args.request_timeout,
    ) as health_response:
        health_response.read()

    vocab_size, special_ids = _load_model_token_metadata(args.model_path)
    prompt = _make_prompt(
        args.prompt_length,
        args.seed,
        vocab_size,
        special_ids,
    )
    prompt_sha256 = hashlib.sha256(
        json.dumps(prompt, separators=(",", ":")).encode()
    ).hexdigest()
    max_tokens = 1 + args.profile_steps + args.guard_tokens
    run_uuid = uuid.uuid4().hex
    payload = {
        "model": args.model,
        "prompt": prompt,
        "add_special_tokens": False,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": args.seed,
        "ignore_eos": True,
        "stream": True,
        "return_token_ids": True,
        "cache_salt": f"gfx1201-decode-profile-{run_uuid}",
        "request_id": f"gfx1201-decode-profile-{run_uuid}",
    }

    started_profile = False
    stopped_profile = False
    pre_profile_tokens = 0
    post_start_observed_tokens = 0
    returned_prompt_tokens: int | None = None
    start_call_seconds: float | None = None
    stop_call_seconds: float | None = None
    request_started = time.monotonic()
    request_error: BaseException | None = None
    try:
        with _request(
            f"{base_url}/v1/completions",
            args.api_key,
            payload=payload,
            timeout=args.request_timeout,
        ) as response:
            for raw_line in response:
                line = raw_line.decode(errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if "error" in chunk:
                    raise RuntimeError(f"generation failed: {chunk['error']}")
                for choice in chunk.get("choices", []):
                    prompt_ids = choice.get("prompt_token_ids")
                    if prompt_ids is not None:
                        returned_prompt_tokens = len(prompt_ids)
                    token_count = len(choice.get("token_ids") or [])
                    if not token_count:
                        continue
                    if not started_profile:
                        pre_profile_tokens += token_count
                        start_call_seconds = _post_control(
                            f"{base_url}/start_profile",
                            args.api_key,
                            args.request_timeout,
                        )
                        started_profile = True
                        print(
                            "Prefill completed; profiler started after "
                            f"{pre_profile_tokens} generated token(s).",
                            flush=True,
                        )
                    else:
                        post_start_observed_tokens += token_count
    except BaseException as exc:
        request_error = exc
    finally:
        if started_profile:
            try:
                stop_call_seconds = _post_control(
                    f"{base_url}/stop_profile",
                    args.api_key,
                    args.stop_timeout,
                )
                stopped_profile = True
            except BaseException as stop_exc:
                if request_error is None:
                    request_error = stop_exc
                else:
                    print(f"stop_profile also failed: {stop_exc}", flush=True)

    request_seconds = time.monotonic() - request_started
    traces, tables = _trace_outputs(output_dir)
    metadata = {
        "base_url": base_url,
        "model": args.model,
        "model_path": str(args.model_path.resolve()),
        "prompt_length_requested": args.prompt_length,
        "prompt_length_returned": returned_prompt_tokens,
        "prompt_seed": args.seed,
        "prompt_token_ids_sha256": prompt_sha256,
        "profile_steps_server_cap": args.profile_steps,
        "expected_workers": args.expected_workers,
        "guard_tokens": args.guard_tokens,
        "max_tokens": max_tokens,
        "pre_profile_generated_tokens": pre_profile_tokens,
        "post_start_observed_tokens": post_start_observed_tokens,
        "start_profile_seconds": start_call_seconds,
        "stop_profile_seconds": stop_call_seconds,
        "request_seconds": request_seconds,
        "start_profile_succeeded": started_profile,
        "stop_profile_succeeded": stopped_profile,
        "trace_files": traces,
        "cuda_time_total_files": tables,
    }
    metadata_path = output_dir / "capture_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, indent=2, sort_keys=True)
        metadata_file.write("\n")

    if request_error is not None:
        raise request_error
    if returned_prompt_tokens != args.prompt_length:
        raise RuntimeError(
            "server returned an unexpected prompt length: "
            f"{returned_prompt_tokens} != {args.prompt_length}"
        )
    if len(traces) < args.expected_workers or len(tables) != args.expected_workers:
        raise RuntimeError(
            "incomplete TP profile: expected at least "
            f"{args.expected_workers} traces and exactly {args.expected_workers} "
            f"cuda_time_total tables, found {len(traces)} and {len(tables)}"
        )
    print(f"Profile capture complete: {output_dir}")
    print(f"Trace files: {len(traces)}; cuda_time_total tables: {len(tables)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
