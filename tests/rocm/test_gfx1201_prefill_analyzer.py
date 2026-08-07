# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from runpy import run_path


ANALYZER = run_path(
    str(
        Path(__file__).parents[2]
        / "scripts"
        / "rocm"
        / "gfx1201"
        / "analyze_prefill_torch_trace.py"
    )
)


def _worker(measured_calls: int) -> dict:
    duration = 10.0 if measured_calls else None
    tflops = 200.0 if measured_calls else None
    return {
        "request_gpu_span_us": 100.0,
        "steps": [
            {
                "annotation": "execute_context_1(448)_generation_0(0)",
                "context_tokens": 448,
                "gpu_timeline": {
                    "span_us": 100.0,
                    "dispatch_gap_total_us": 5.0,
                },
                "kernel_time_sum_us": 95.0,
                "block_fp8_weighted_tflops_per_card": 200.0,
                "components": [
                    {
                        "component": "block_fp8_gemm",
                        "total_us": 80.0,
                        "kernel_time_percent": 84.0,
                    }
                ],
                "block_fp8_shapes": [
                    {
                        "M": 448,
                        "N": 8192,
                        "K": 5120,
                        "calls": measured_calls,
                        "duration": {"mean_us": duration},
                        "aggregate_tflops_per_card": tflops,
                    }
                ],
            }
        ],
    }


def test_aggregate_workers_ignores_zero_call_inferred_shapes():
    aggregate = ANALYZER["_aggregate_workers"]([_worker(48), _worker(0)])

    shape = aggregate["steps"][0]["block_fp8_shapes"][0]
    assert shape["calls_per_card"] == 48
    assert shape["worker_count_with_calls"] == 1
    assert shape["mean_duration_us_across_cards"] == 10.0
    assert shape["aggregate_tflops_per_card_mean"] == 200.0


def test_aggregate_workers_drops_unmeasured_shapes():
    aggregate = ANALYZER["_aggregate_workers"]([_worker(0), _worker(0)])

    assert aggregate["steps"][0]["block_fp8_shapes"] == []
