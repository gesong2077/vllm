# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path
from runpy import run_path


SUMMARIZER = run_path(
    str(
        Path(__file__).parents[2]
        / "scripts"
        / "rocm"
        / "gfx1201"
        / "summarize_benchmark_results.py"
    )
)


def _write_result(path: Path, *, speculative: bool) -> None:
    result = {
        "failed": 0,
        "completed": 2,
        "input_lens": [512, 512],
        "output_lens": [5, 5],
        "ttfts": [0.2, 0.1],
        "itls": [[0.02, 0.02], [0.01]],
        "median_ttft_ms": 150.0,
        "median_tpot_ms": 7.5,
        "max_output_tokens_per_s": 9.0,
        "output_throughput": 10.0,
    }
    if speculative:
        result.update(
            spec_decode_acceptance_rate=75.0,
            spec_decode_acceptance_length=3.25,
        )
    path.write_text(json.dumps(result), encoding="utf-8")


def test_load_row_reports_full_request_peak_and_mtp_diagnostics(tmp_path: Path):
    path = tmp_path / "ctx-512.json"
    _write_result(path, speculative=True)

    row = SUMMARIZER["_load_row"](path)

    assert row["prefill_tokens_per_s"] == 3840.0
    assert row["peak_request_decode_tokens_per_s"] == 400.0
    assert row["spec_decode_acceptance_rate"] == 75.0
    assert row["spec_decode_acceptance_length"] == 3.25
    assert row["median_verification_interval_ms"] == 20.0


def test_load_row_omits_mtp_diagnostics_for_non_speculative_result(tmp_path: Path):
    path = tmp_path / "ctx-512.json"
    _write_result(path, speculative=False)

    row = SUMMARIZER["_load_row"](path)

    assert "spec_decode_acceptance_rate" not in row
    assert "median_verification_interval_ms" not in row
