#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare two vLLM serving benchmark result directories.

The script is deliberately dependency-free so it can run inside the source
environment.  It fails when a matched context has a stable regression larger
than the configured limit (3% by default), which makes it useful as a local
gfx1201 acceptance gate.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--pattern",
        default="ctx-*.json",
        help="Result filename glob present in both directories",
    )
    parser.add_argument(
        "--max-regression-pct",
        type=float,
        default=3.0,
        help="Maximum allowed per-result regression (default: 3)",
    )
    parser.add_argument(
        "--latency-only",
        action="store_true",
        help="Do not require output-throughput to remain stable",
    )
    return parser.parse_args()


def load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as result_file:
        result = json.load(result_file)
    if result.get("failed", 0):
        raise ValueError(f"{path}: contains {result['failed']} failed requests")
    return result


def positive(result: dict[str, Any], key: str) -> float | None:
    value = result.get(key)
    if isinstance(value, (int, float)) and value > 0:
        return float(value)
    return None


def prefill_tokens_per_s(result: dict[str, Any]) -> float | None:
    input_lens = result.get("input_lens")
    ttfts = result.get("ttfts")
    if (
        isinstance(input_lens, list)
        and isinstance(ttfts, list)
        and len(input_lens) == len(ttfts)
        and input_lens
    ):
        rates = [
            float(tokens) / float(ttft)
            for tokens, ttft in zip(input_lens, ttfts, strict=True)
            if tokens > 0 and ttft > 0
        ]
        if rates:
            return statistics.median(rates)
    ttft_ms = positive(result, "median_ttft_ms")
    if ttft_ms is None or not isinstance(input_lens, list) or not input_lens:
        return None
    return statistics.median(float(value) for value in input_lens) * 1000 / ttft_ms


def decode_tokens_per_s(result: dict[str, Any]) -> float | None:
    tpot_ms = positive(result, "median_tpot_ms")
    return None if tpot_ms is None else 1000 / tpot_ms


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def change(candidate: float, baseline: float) -> float:
    return (candidate / baseline - 1) * 100


def main() -> int:
    args = parse_args()
    # The benchmark directory also contains rocm-smi snapshots named
    # ``ctx-*-telemetry-*.json``. They match the default glob but are not vLLM
    # result files, so exclude them from metric and geomean calculations.
    baseline_paths = {
        path.name: path
        for path in args.baseline.glob(args.pattern)
        if "-telemetry-" not in path.name
    }
    candidate_paths = {
        path.name: path
        for path in args.candidate.glob(args.pattern)
        if "-telemetry-" not in path.name
    }
    names = sorted(baseline_paths.keys() & candidate_paths.keys())
    if not names:
        print("No matching benchmark result files", file=sys.stderr)
        return 1

    limit = -abs(args.max_regression_pct)
    regressions: list[str] = []
    base_prefill: list[float] = []
    cand_prefill: list[float] = []
    base_decode: list[float] = []
    cand_decode: list[float] = []

    print(
        f"{'result':<22} {'prefill base/cand':>25} {'delta':>9} "
        f"{'decode base/cand':>25} {'delta':>9} {'out tok/s delta':>16}"
    )
    for name in names:
        baseline = load(baseline_paths[name])
        candidate = load(candidate_paths[name])
        bp = prefill_tokens_per_s(baseline)
        cp = prefill_tokens_per_s(candidate)
        bd = decode_tokens_per_s(baseline)
        cd = decode_tokens_per_s(candidate)
        bo = positive(baseline, "output_throughput")
        co = positive(candidate, "output_throughput")

        prefill_text = decode_text = output_text = "n/a"
        prefill_delta = decode_delta = output_delta = None
        if bp is not None and cp is not None:
            prefill_delta = change(cp, bp)
            prefill_text = f"{bp:.1f}/{cp:.1f}"
            base_prefill.append(bp)
            cand_prefill.append(cp)
        if bd is not None and cd is not None:
            decode_delta = change(cd, bd)
            decode_text = f"{bd:.2f}/{cd:.2f}"
            base_decode.append(bd)
            cand_decode.append(cd)
        if bo is not None and co is not None:
            output_delta = change(co, bo)
            output_text = f"{output_delta:+.2f}%"

        print(
            f"{name:<22} {prefill_text:>25} "
            f"{prefill_delta if prefill_delta is not None else float('nan'):+8.2f}% "
            f"{decode_text:>25} "
            f"{decode_delta if decode_delta is not None else float('nan'):+8.2f}% "
            f"{output_text:>16}"
        )
        if prefill_delta is not None and prefill_delta < limit:
            regressions.append(f"{name}: prefill {prefill_delta:+.2f}%")
        if decode_delta is not None and decode_delta < limit:
            regressions.append(f"{name}: decode {decode_delta:+.2f}%")
        if (
            not args.latency_only
            and output_delta is not None
            and output_delta < limit
        ):
            regressions.append(f"{name}: output throughput {output_delta:+.2f}%")

    if base_prefill and len(base_prefill) == len(cand_prefill):
        bp_geo = geometric_mean(base_prefill)
        cp_geo = geometric_mean(cand_prefill)
        print(
            f"geomean prefill: {bp_geo:.1f} -> {cp_geo:.1f} token/s "
            f"({change(cp_geo, bp_geo):+.2f}%)"
        )
    if base_decode and len(base_decode) == len(cand_decode):
        bd_geo = geometric_mean(base_decode)
        cd_geo = geometric_mean(cand_decode)
        print(
            f"geomean decode:  {bd_geo:.2f} -> {cd_geo:.2f} token/s "
            f"({change(cd_geo, bd_geo):+.2f}%)"
        )

    if regressions:
        print(f"FAIL: regressions exceed {abs(limit):.1f}%:", file=sys.stderr)
        for regression in regressions:
            print(f"  {regression}", file=sys.stderr)
        return 2
    print(f"PASS: no matched result regressed by more than {abs(limit):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
