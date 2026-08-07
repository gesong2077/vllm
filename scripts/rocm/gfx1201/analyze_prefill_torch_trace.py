#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Summarize a bounded ROCm torch-profiler prefill trace.

GPU work is assigned to scheduler steps through the kernel event's Kineto
``External id`` and the CPU operator carrying that id inside an
``execute_context_*`` annotation.  This is necessary because CPU enqueue and
GPU execution overlap: annotation wall-clock bounds do not enclose the
corresponding GPU kernels.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


ITERATION_RE = re.compile(
    r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)"
)
GRAPH_LAUNCH_RE = re.compile(r"(?:hip|cuda).*graph.*launch", re.IGNORECASE)


def _load(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as trace_file:
        payload = json.load(trace_file)
    events = payload.get("traceEvents", []) if isinstance(payload, dict) else payload
    return [event for event in events if isinstance(event, dict)]


def _complete(event: dict[str, Any]) -> bool:
    return (
        event.get("ph") == "X"
        and isinstance(event.get("ts"), (int, float))
        and isinstance(event.get("dur"), (int, float))
    )


def _args(event: dict[str, Any]) -> dict[str, Any]:
    value = event.get("args")
    return value if isinstance(value, dict) else {}


def _external_id(event: dict[str, Any]) -> int | None:
    value = _args(event).get("External id")
    return value if isinstance(value, int) else None


def _gpu_kind(event: dict[str, Any]) -> str | None:
    if not _complete(event):
        return None
    category = str(event.get("cat", "")).lower()
    if category == "kernel" or "kernel" in category:
        return "kernel"
    if category in ("gpu_memcpy", "memcpy"):
        return "memcpy"
    if category in ("gpu_memset", "memset"):
        return "memset"
    return None


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _stats(values: Iterable[float]) -> dict[str, float | int | None]:
    samples = list(values)
    total = sum(samples)
    return {
        "count": len(samples),
        "total_us": total,
        "mean_us": total / len(samples) if samples else None,
        "p50_us": _percentile(samples, 50),
        "p95_us": _percentile(samples, 95),
        "min_us": min(samples) if samples else None,
        "max_us": max(samples) if samples else None,
    }


def _regions(
    cpu_events: list[dict[str, Any]], name: str
) -> list[tuple[float, float]]:
    return [
        (float(event["ts"]), float(event["ts"]) + float(event["dur"]))
        for event in cpu_events
        if event.get("name") == name
    ]


def _inside(timestamp: float | None, regions: list[tuple[float, float]]) -> bool:
    return timestamp is not None and any(start <= timestamp <= end for start, end in regions)


def _classify(
    event: dict[str, Any],
    enqueue_timestamp: float | None,
    gdn_regions: list[tuple[float, float]],
    attention_regions: list[tuple[float, float]],
) -> str:
    name = str(event.get("name", ""))
    lower = name.lower()
    if name == "_w8a8_triton_block_scaled_mm":
        return "block_fp8_gemm"
    if (
        "quickreduce" in lower
        or "all_reduce" in lower
        or "allreduce" in lower
        or "nccl" in lower
    ):
        return "tensor_parallel_collective"
    if "wvsplitk_hf_sml_" in lower:
        return "bf16_lm_head"
    if _inside(enqueue_timestamp, attention_regions) or any(
        marker in lower
        for marker in ("unified_attention", "reshape_and_cache", "attention")
    ):
        return "attention_and_kv_cache"
    if _inside(enqueue_timestamp, gdn_regions) or any(
        marker in lower
        for marker in (
            "gated_delta",
            "chunk_fwd_kernel_o",
            "recompute_w_u",
            "solve_tril",
            "causal_conv1d",
            "fused_post_conv",
            "merge_16x16",
            "chunk_local_cumsum",
        )
    ):
        return "gdn_core"
    if any(
        marker in lower
        for marker in (
            "quant",
            "rms_norm",
            "rms_gated",
            "sigmoid_mul",
            "silu_and_mul",
        )
    ):
        return "norm_activation_quant"
    if _gpu_kind(event) in ("memcpy", "memset") or any(
        marker in lower
        for marker in ("copy", "elementwise", "index", "masked_fill", "zeros")
    ):
        return "memory_and_metadata"
    return "other"


def _merge_intervals(
    events: list[dict[str, Any]],
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for event in sorted(events, key=lambda item: float(item["ts"])):
        start = float(event["ts"])
        end = start + float(event["dur"])
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _timeline(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {"event_count": 0, "span_us": 0.0}
    merged = _merge_intervals(events)
    gaps = [
        following[0] - current[1]
        for current, following in zip(merged, merged[1:])
    ]
    busy_us = sum(end - start for start, end in merged)
    span_us = merged[-1][1] - merged[0][0]
    return {
        "event_count": len(events),
        "streams": sorted(
            {
                f"device={_args(event).get('device')},stream={_args(event).get('stream')}"
                for event in events
            }
        ),
        "start_us": merged[0][0],
        "end_us": merged[-1][1],
        "span_us": span_us,
        "busy_union_us": busy_us,
        "dispatch_gap_total_us": span_us - busy_us,
        "busy_fraction": busy_us / span_us if span_us else None,
        "dispatch_gap_stats": _stats(gaps),
        "dispatch_gaps_ge_10us": _stats(gap for gap in gaps if gap >= 10.0),
    }


def _top_gaps(events: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    ordered = sorted(events, key=lambda event: float(event["ts"]))
    gaps: list[dict[str, Any]] = []
    if not ordered:
        return gaps
    previous = ordered[0]
    previous_end = float(previous["ts"]) + float(previous["dur"])
    for event in ordered[1:]:
        start = float(event["ts"])
        end = start + float(event["dur"])
        if start > previous_end:
            gaps.append(
                {
                    "duration_us": start - previous_end,
                    "previous": str(previous.get("name", "")),
                    "following": str(event.get("name", "")),
                }
            )
        if end > previous_end:
            previous = event
            previous_end = end
    return sorted(gaps, key=lambda item: item["duration_us"], reverse=True)[:limit]


def _shape_rows(
    kernel_events: list[dict[str, Any]], token_count: int
) -> tuple[list[dict[str, Any]], str]:
    events_by_grid: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for event in kernel_events:
        if event.get("name") != "_w8a8_triton_block_scaled_mm":
            continue
        grid = _args(event).get("grid")
        if isinstance(grid, list) and grid and isinstance(grid[0], int):
            events_by_grid[grid[0]].append(event)

    assignments: list[tuple[int, int, list[dict[str, Any]]]] = []
    if token_count == 4160:
        n5120 = sorted(events_by_grid[2600], key=lambda event: float(event["dur"]))
        if len(n5120) != 128:
            return [], "unexpected N=5120 launch count; shape inference disabled"
        assignments = [
            (8192, 5120, events_by_grid[4160]),
            (7168, 5120, events_by_grid[3640]),
            (17408, 5120, events_by_grid[8840]),
            (5120, 3072, n5120[:64]),
            (5120, 8704, n5120[64:]),
        ]
    elif token_count == 448:
        assignments = [
            (8192, 5120, events_by_grid[256]),
            (7168, 5120, events_by_grid[392]),
            (17408, 5120, events_by_grid[952]),
            (5120, 3072, events_by_grid[280]),
            (5120, 8704, events_by_grid[160]),
        ]
    else:
        return [], f"no exact gfx1201/Qwen shape map for M={token_count}"

    rows: list[dict[str, Any]] = []
    for n_size, k_size, events in assignments:
        durations = [float(event["dur"]) for event in events]
        total_us = sum(durations)
        flops = len(events) * 2 * token_count * n_size * k_size
        rows.append(
            {
                "M": token_count,
                "N": n_size,
                "K": k_size,
                "calls": len(events),
                "duration": _stats(durations),
                "aggregate_tflops_per_card": flops / total_us / 1e6
                if total_us
                else None,
            }
        )
    return rows, (
        "Shapes are inferred from the exact launch grid and the five loaded Qwen TP2 "
        "FP8 configs. For M=4160 the two N=5120 grids coincide; their two "
        "non-overlapping 64-call duration clusters identify K=3072 and K=8704."
    )


def _step_summary(
    annotation: dict[str, Any],
    gpu_events: list[dict[str, Any]],
    enqueue_timestamp: dict[int, float],
    gdn_regions: list[tuple[float, float]],
    attention_regions: list[tuple[float, float]],
) -> dict[str, Any]:
    match = ITERATION_RE.fullmatch(str(annotation.get("name", "")))
    assert match is not None
    context_requests, context_tokens, generation_requests, generation_tokens = (
        int(value) for value in match.groups()
    )
    timeline = _timeline(gpu_events)
    kernel_events = [event for event in gpu_events if _gpu_kind(event) == "kernel"]
    total_kernel_us = sum(float(event["dur"]) for event in kernel_events)
    component_us: dict[str, float] = defaultdict(float)
    component_calls: Counter[str] = Counter()
    kernel_us: dict[str, float] = defaultdict(float)
    kernel_calls: Counter[str] = Counter()
    for event in kernel_events:
        external_id = _external_id(event)
        component = _classify(
            event,
            enqueue_timestamp.get(external_id) if external_id is not None else None,
            gdn_regions,
            attention_regions,
        )
        duration = float(event["dur"])
        component_us[component] += duration
        component_calls[component] += 1
        name = str(event.get("name", ""))
        kernel_us[name] += duration
        kernel_calls[name] += 1

    components = [
        {
            "component": component,
            "calls": component_calls[component],
            "total_us": duration,
            "kernel_time_percent": 100.0 * duration / total_kernel_us
            if total_kernel_us
            else None,
            "step_span_percent": 100.0 * duration / float(timeline["span_us"])
            if timeline["span_us"]
            else None,
        }
        for component, duration in sorted(
            component_us.items(), key=lambda item: item[1], reverse=True
        )
    ]
    shapes, shape_method = _shape_rows(kernel_events, context_tokens)
    shape_flops = sum(
        row["calls"] * 2 * row["M"] * row["N"] * row["K"] for row in shapes
    )
    shape_time_us = sum(float(row["duration"]["total_us"]) for row in shapes)
    return {
        "annotation": str(annotation["name"]),
        "context_requests": context_requests,
        "context_tokens": context_tokens,
        "generation_requests": generation_requests,
        "generation_tokens": generation_tokens,
        "cpu_annotation_duration_us": float(annotation["dur"]),
        "gpu_timeline": timeline,
        "kernel_event_count": len(kernel_events),
        "kernel_time_sum_us": total_kernel_us,
        "components": components,
        "top_kernels": [
            {
                "name": name,
                "calls": kernel_calls[name],
                "total_us": duration,
                "kernel_time_percent": 100.0 * duration / total_kernel_us,
            }
            for name, duration in sorted(
                kernel_us.items(), key=lambda item: item[1], reverse=True
            )[:24]
        ],
        "block_fp8_shapes": shapes,
        "block_fp8_shape_inference": shape_method,
        "block_fp8_weighted_tflops_per_card": shape_flops / shape_time_us / 1e6
        if shape_time_us
        else None,
        "top_dispatch_gaps": _top_gaps(gpu_events),
    }


def _summarize(path: Path) -> dict[str, Any]:
    events = _load(path)
    cpu_events = [
        event
        for event in events
        if _complete(event) and event.get("cat") == "cpu_op"
    ]
    gpu_events = [event for event in events if _gpu_kind(event)]
    annotations = sorted(
        (
            event
            for event in events
            if _complete(event)
            and event.get("cat") == "user_annotation"
            and ITERATION_RE.fullmatch(str(event.get("name", "")))
        ),
        key=lambda event: float(event["ts"]),
    )

    # The first/shortest CPU op carrying an external id gives its enqueue time.
    enqueue_timestamp: dict[int, float] = {}
    for event in cpu_events:
        external_id = _external_id(event)
        if external_id is not None:
            enqueue_timestamp[external_id] = min(
                enqueue_timestamp.get(external_id, float("inf")), float(event["ts"])
            )

    step_external_ids: list[set[int]] = []
    for annotation in annotations:
        start = float(annotation["ts"])
        end = start + float(annotation["dur"])
        step_external_ids.append(
            {
                external_id
                for external_id, timestamp in enqueue_timestamp.items()
                if start <= timestamp <= end
            }
        )
    duplicates = set.intersection(*step_external_ids) if len(step_external_ids) > 1 else set()
    if duplicates:
        raise RuntimeError(f"ambiguous external ids across prefill steps: {duplicates}")

    gdn_regions = _regions(cpu_events, "vllm::qwen_gdn_attention_core")
    attention_regions = _regions(cpu_events, "vllm::unified_attention_with_output")
    assigned_ids = set().union(*step_external_ids) if step_external_ids else set()
    step_summaries = [
        _step_summary(
            annotation,
            [event for event in gpu_events if _external_id(event) in external_ids],
            enqueue_timestamp,
            gdn_regions,
            attention_regions,
        )
        for annotation, external_ids in zip(annotations, step_external_ids)
    ]
    assigned_gpu_events = [
        event for event in gpu_events if _external_id(event) in assigned_ids
    ]
    unassigned = [
        event for event in gpu_events if _external_id(event) not in assigned_ids
    ]
    graph_launches = [
        event
        for event in events
        if _complete(event)
        and event.get("cat") == "cuda_runtime"
        and GRAPH_LAUNCH_RE.search(str(event.get("name", "")))
    ]
    runtime_api_counts = Counter(
        str(event.get("name", ""))
        for event in events
        if _complete(event) and event.get("cat") == "cuda_runtime"
    )
    return {
        "trace": str(path),
        "trace_event_count": len(events),
        "gpu_event_count": len(gpu_events),
        "assigned_gpu_event_count": len(assigned_gpu_events),
        "unassigned_boundary_gpu_events": {
            "count": len(unassigned),
            "total_us": sum(float(event["dur"]) for event in unassigned),
            "names": Counter(str(event.get("name", "")) for event in unassigned),
        },
        "hip_graph_launch_count": len(graph_launches),
        "runtime_api_counts": runtime_api_counts,
        "graph_schema_interpretation": (
            "No HIP Graph launch is present: prefill is fully materialized eager/"
            "piecewise work, so within-step dispatch gaps are directly observable."
            if not graph_launches
            else "HIP Graph launches are present; do not infer unexpanded graph-child gaps."
        ),
        "request_gpu_span_us": (
            max(float(step["gpu_timeline"]["end_us"]) for step in step_summaries)
            - min(float(step["gpu_timeline"]["start_us"]) for step in step_summaries)
            if step_summaries
            else None
        ),
        "step_assignment_method": (
            "GPU External-id -> CPU-op enqueue timestamp -> enclosing "
            "execute_context annotation; annotation time bounds are not reused as GPU bounds."
        ),
        "steps": step_summaries,
    }


def _aggregate_workers(workers: list[dict[str, Any]]) -> dict[str, Any]:
    if not workers:
        return {}
    step_count = min(len(worker["steps"]) for worker in workers)
    steps: list[dict[str, Any]] = []
    for ordinal in range(step_count):
        worker_steps = [worker["steps"][ordinal] for worker in workers]
        component_names = sorted(
            {
                component["component"]
                for step in worker_steps
                for component in step["components"]
            }
        )
        component_maps = [
            {component["component"]: component for component in step["components"]}
            for step in worker_steps
        ]
        shape_keys = sorted(
            {
                (shape["M"], shape["N"], shape["K"])
                for step in worker_steps
                for shape in step["block_fp8_shapes"]
            }
        )
        shape_maps = [
            {
                (shape["M"], shape["N"], shape["K"]): shape
                for shape in step["block_fp8_shapes"]
            }
            for step in worker_steps
        ]
        aggregated_shapes = []
        for key in shape_keys:
            # Shape inference lists the model's expected projections even when
            # a chunk does not execute one of them.  A zero-call entry has
            # ``mean_us=None`` and must not be averaged as if it were a
            # measured kernel on that rank.
            measured_shapes = [
                shape_map[key]
                for shape_map in shape_maps
                if key in shape_map and int(shape_map[key]["calls"]) > 0
            ]
            if not measured_shapes:
                continue
            aggregate_tflops = [
                float(shape["aggregate_tflops_per_card"])
                for shape in measured_shapes
                if shape["aggregate_tflops_per_card"] is not None
            ]
            aggregated_shapes.append(
                {
                    "M": key[0],
                    "N": key[1],
                    "K": key[2],
                    "calls_per_card": sum(
                        int(shape["calls"]) for shape in measured_shapes
                    )
                    / len(measured_shapes),
                    "worker_count_with_calls": len(measured_shapes),
                    "mean_duration_us_across_cards": sum(
                        float(shape["duration"]["mean_us"])
                        for shape in measured_shapes
                    )
                    / len(measured_shapes),
                    "aggregate_tflops_per_card_mean": (
                        sum(aggregate_tflops) / len(aggregate_tflops)
                        if aggregate_tflops
                        else None
                    ),
                }
            )
        steps.append(
            {
                "ordinal": ordinal,
                "annotation": worker_steps[0]["annotation"],
                "context_tokens": worker_steps[0]["context_tokens"],
                "gpu_span_us_mean": sum(
                    float(step["gpu_timeline"]["span_us"])
                    for step in worker_steps
                )
                / len(worker_steps),
                "kernel_time_sum_us_mean": sum(
                    float(step["kernel_time_sum_us"]) for step in worker_steps
                )
                / len(worker_steps),
                "dispatch_gap_total_us_mean": sum(
                    float(step["gpu_timeline"]["dispatch_gap_total_us"])
                    for step in worker_steps
                )
                / len(worker_steps),
                "block_fp8_weighted_tflops_per_card_mean": sum(
                    float(step["block_fp8_weighted_tflops_per_card"])
                    for step in worker_steps
                )
                / len(worker_steps),
                "components": [
                    {
                        "component": name,
                        "total_us_mean": sum(
                            float(component_map[name]["total_us"])
                            for component_map in component_maps
                        )
                        / len(component_maps),
                        "kernel_time_percent_mean": sum(
                            float(component_map[name]["kernel_time_percent"])
                            for component_map in component_maps
                        )
                        / len(component_maps),
                    }
                    for name in component_names
                ],
                "block_fp8_shapes": aggregated_shapes,
            }
        )
    return {
        "worker_count": len(workers),
        "request_gpu_span_us_mean": sum(
            float(worker["request_gpu_span_us"]) for worker in workers
        )
        / len(workers),
        "steps": steps,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    trace_dir = args.trace_dir.resolve()
    paths = sorted(trace_dir.rglob("*.pt.trace.json"))
    paths.extend(sorted(trace_dir.rglob("*.pt.trace.json.gz")))
    if not paths:
        raise SystemExit(f"no torch profiler traces under {trace_dir}")
    metadata_path = trace_dir / "capture_metadata.json"
    metadata = (
        json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata_path.exists()
        else None
    )
    preflight_path = trace_dir / "performance_preflight.json"
    performance_preflight = (
        json.loads(preflight_path.read_text(encoding="utf-8"))
        if preflight_path.exists()
        else None
    )
    workers = [_summarize(path) for path in paths]
    summary = {
        "trace_dir": str(trace_dir),
        "time_unit": "microseconds",
        "capture_metadata": metadata,
        "performance_preflight": performance_preflight,
        "workers": workers,
        "aggregate_worker_mean": _aggregate_workers(workers),
        "interpretation": [
            "Kernel-time sums and GPU spans are distinct; dispatch/JIT gaps appear only in the span.",
            "The 4608-token request is two scheduler prefills (4160 + 448) because the aligned cache page is 832 tokens.",
            "This bounded cold request triggered Triton/Dynamo JIT; do not use its API time as warmed production throughput.",
        ],
    }
    output = (
        args.output.resolve()
        if args.output
        else trace_dir / "prefill_trace_summary.json"
    )
    output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Analyzed {len(paths)} worker traces: {output}")
    for worker in summary["workers"]:
        print(Path(worker["trace"]).name, f"request_gpu_span_us={worker['request_gpu_span_us']:.3f}")
        for step in worker["steps"]:
            print(
                " ",
                step["annotation"],
                f"span_us={step['gpu_timeline']['span_us']:.3f}",
                f"kernel_us={step['kernel_time_sum_us']:.3f}",
                f"FP8_TF={step['block_fp8_weighted_tflops_per_card']:.3f}",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
