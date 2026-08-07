#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Summarize cold-prefix vLLM benchmark JSON files with one metric contract."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any


def _geomean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _context(path: Path) -> int:
    return int(path.stem.removeprefix("ctx-"))


def _load_row(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("failed", 0):
        raise ValueError(f"{path}: {result['failed']} request(s) failed")
    input_lens = result.get("input_lens", [])
    ttfts = result.get("ttfts", [])
    if not input_lens or len(input_lens) != len(ttfts):
        raise ValueError(f"{path}: missing per-request input_lens/ttfts")
    prefill_rates = [
        float(tokens) / float(ttft)
        for tokens, ttft in zip(input_lens, ttfts, strict=True)
        if tokens > 0 and ttft > 0
    ]
    output_lens = result.get("output_lens", [])
    itls = result.get("itls", [])
    if len(output_lens) != len(itls):
        raise ValueError(f"{path}: inconsistent per-request output_lens/itls")
    request_decode_rates = [
        (float(tokens) - 1.0) / sum(float(itl) for itl in request_itls)
        for tokens, request_itls in zip(output_lens, itls, strict=True)
        if tokens > 1 and request_itls and sum(request_itls) > 0
    ]
    verification_intervals_ms = [
        float(itl) * 1000.0
        for request_itls in itls
        for itl in request_itls
        if itl > 0
    ]
    tpot_ms = float(result["median_tpot_ms"])
    row = {
        "context": _context(path),
        "requests": int(result["completed"]),
        "median_ttft_ms": float(result["median_ttft_ms"]),
        "prefill_tokens_per_s": statistics.median(prefill_rates),
        "median_tpot_ms": tpot_ms,
        "decode_tokens_per_s": 1000.0 / tpot_ms,
        "peak_request_decode_tokens_per_s": (
            max(request_decode_rates) if request_decode_rates else 0.0
        ),
        "reported_peak_decode_tokens_per_s": float(
            result.get("max_output_tokens_per_s", 0.0)
        ),
        "output_throughput": float(result["output_throughput"]),
    }
    acceptance_rate = result.get("spec_decode_acceptance_rate")
    acceptance_length = result.get("spec_decode_acceptance_length")
    if acceptance_rate is not None and acceptance_length is not None:
        row["spec_decode_acceptance_rate"] = float(acceptance_rate)
        row["spec_decode_acceptance_length"] = float(acceptance_length)
        row["median_verification_interval_ms"] = (
            statistics.median(verification_intervals_ms)
            if verification_intervals_ms
            else 0.0
        )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    paths = sorted(
        (
            path
            for path in args.result_dir.glob("ctx-*.json")
            if "-telemetry-" not in path.name
        ),
        key=_context,
    )
    if not paths:
        parser.error(f"no ctx-*.json result files in {args.result_dir}")
    rows = [_load_row(path) for path in paths]
    summary = {
        "metric_contract": {
            "prefill": "median(input_tokens / TTFT_seconds)",
            "decode": "1000 / median_TPOT_ms",
            "peak_request_decode": (
                "max((output_tokens - 1) / seconds_after_first_token); "
                "full-request sustained diagnostic"
            ),
            "reported_peak_decode": "one-second benchmark window; diagnostic only",
        },
        "contexts": rows,
        "geometric_mean": {
            "prefill_tokens_per_s": _geomean(
                [row["prefill_tokens_per_s"] for row in rows]
            ),
            "decode_tokens_per_s": _geomean(
                [row["decode_tokens_per_s"] for row in rows]
            ),
        },
        "peak": {
            "prefill_tokens_per_s": max(
                row["prefill_tokens_per_s"] for row in rows
            ),
            "sustained_decode_tokens_per_s": max(
                row["decode_tokens_per_s"] for row in rows
            ),
            "request_decode_tokens_per_s": max(
                row["peak_request_decode_tokens_per_s"] for row in rows
            ),
            "reported_window_decode_tokens_per_s": max(
                row["reported_peak_decode_tokens_per_s"] for row in rows
            ),
        },
    }
    output = args.output or args.result_dir / "summary.json"
    output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    has_spec_decode = any("spec_decode_acceptance_rate" in row for row in rows)
    header = (
        f"{'context':>8} {'TTFT ms':>11} {'prefill tok/s':>15} "
        f"{'TPOT ms':>10} {'decode tok/s':>14} {'req peak':>10}"
    )
    if has_spec_decode:
        header += f" {'accept %':>9} {'accept len':>11} {'verify ms':>10}"
    print(header)
    for row in rows:
        line = (
            f"{row['context']:8d} {row['median_ttft_ms']:11.3f} "
            f"{row['prefill_tokens_per_s']:15.2f} "
            f"{row['median_tpot_ms']:10.3f} "
            f"{row['decode_tokens_per_s']:14.2f} "
            f"{row['peak_request_decode_tokens_per_s']:10.2f}"
        )
        if has_spec_decode:
            line += (
                f" {row.get('spec_decode_acceptance_rate', 0.0):9.2f} "
                f"{row.get('spec_decode_acceptance_length', 0.0):11.2f} "
                f"{row.get('median_verification_interval_ms', 0.0):10.2f}"
            )
        print(line)
    geo = summary["geometric_mean"]
    print(
        f"geomean prefill={geo['prefill_tokens_per_s']:.2f} token/s, "
        f"decode={geo['decode_tokens_per_s']:.2f} token/s"
    )
    print(
        "peak full-request decode="
        f"{summary['peak']['request_decode_tokens_per_s']:.2f} token/s"
    )
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
