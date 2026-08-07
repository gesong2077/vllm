#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Summarize a decode-only ROCm torch profiler trace."""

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

CATEGORY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "bf16_lm_head",
        re.compile(
            r"wvSplitK_hf_sml_<__hip_bfloat16,\s*32,\s*2,",
            re.IGNORECASE,
        ),
    ),
    (
        "block_fp8_gemm_gemv",
        re.compile(
            r"wvSplitKQ_hf_sml_|block.?fp8|block.?scale|"
            r"fp8.*(?:gemm|gemv)|(?:gemm|gemv).*fp8|skinny",
            re.IGNORECASE,
        ),
    ),
    (
        "communication",
        re.compile(
            r"all.?reduce|quick.?reduce|custom.?ar|pynccl|nccl|msccl|"
            r"peer|ipc|signal",
            re.IGNORECASE,
        ),
    ),
    (
        "gdn_recurrent_conv",
        re.compile(
            r"gated.?delta|\bgdn\b|fused.?recurrent|chunk_?[oh]|"
            r"chunk.?delta|wy.?fast|conv1d",
            re.IGNORECASE,
        ),
    ),
    (
        "attention_kv_cache",
        re.compile(
            r"attention|paged.?attn|flash.?attn|unified.?attn|"
            r"decode.?attn|reduce_segments|reshape_and_cache",
            re.IGNORECASE,
        ),
    ),
    (
        "norm_activation_quant",
        re.compile(
            r"rms.?norm|layer.?norm|quant|per.?token.?group|sigmoid|"
            r"silu|activation|gating",
            re.IGNORECASE,
        ),
    ),
    (
        "other_bf16_gemv",
        re.compile(r"wvSplitK_hf_sml_", re.IGNORECASE),
    ),
    (
        "other_gemm_gemv",
        re.compile(r"gemm|gemv|matmul|dot_scaled|rocblas", re.IGNORECASE),
    ),
    (
        "logits_sampling",
        re.compile(
            r"logit|sampl|argmax|top.?k|top.?p|multinomial|embedding",
            re.IGNORECASE,
        ),
    ),
    (
        "memory_elementwise",
        re.compile(
            r"memcpy|memset|copy|elementwise|pointwise|vectorized",
            re.IGNORECASE,
        ),
    ),
)

RUNTIME_APIS = (
    "hipGraphLaunch",
    "hipEventSynchronize",
    "hipLaunchKernel",
    "hipModuleLaunchKernel",
    "hipExtLaunchKernel",
    "hipMemcpyAsync",
    "hipStreamWaitEvent",
)


def _open_trace(path: Path) -> Any:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as trace_file:
        return json.load(trace_file)


def _events(payload: Any) -> list[dict[str, Any]]:
    value = payload.get("traceEvents", []) if isinstance(payload, dict) else payload
    return [event for event in value if isinstance(event, dict)]


def _is_complete(event: dict[str, Any]) -> bool:
    return (
        event.get("ph") == "X"
        and isinstance(event.get("ts"), (int, float))
        and isinstance(event.get("dur"), (int, float))
    )


def _gpu_event_kind(event: dict[str, Any]) -> str | None:
    if not _is_complete(event):
        return None
    category = str(event.get("cat", "")).lower()
    if "kernel" in category:
        return "kernel"
    if "gpu_memcpy" in category or category == "memcpy":
        return "memcpy"
    if "gpu_memset" in category or category == "memset":
        return "memset"
    return None


def _event_args(event: dict[str, Any]) -> dict[str, Any]:
    args = event.get("args")
    return args if isinstance(args, dict) else {}


def _correlation(event: dict[str, Any]) -> int | None:
    value = _event_args(event).get("correlation")
    return value if isinstance(value, int) else None


def _classify_kernel(name: str) -> str:
    for category, pattern in CATEGORY_PATTERNS:
        if pattern.search(name):
            return category
    return "other"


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
        "min_us": min(samples) if samples else None,
        "p50_us": _percentile(samples, 50),
        "p95_us": _percentile(samples, 95),
        "p99_us": _percentile(samples, 99),
        "max_us": max(samples) if samples else None,
    }


def _merge_intervals(
    intervals: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _timeline_summary(
    events: list[dict[str, Any]], threshold_us: float
) -> dict[str, Any]:
    if not events:
        return {
            "event_count": 0,
            "span_us": 0.0,
            "busy_union_us": 0.0,
            "uncovered_us": 0.0,
            "busy_fraction": None,
            "all_dispatch_gaps": _stats([]),
            "gaps_at_or_above_threshold": _stats([]),
        }
    intervals = _merge_intervals(
        (
            float(event["ts"]),
            float(event["ts"]) + float(event["dur"]),
        )
        for event in events
    )
    gaps = [
        next_start - current_end
        for (_, current_end), (next_start, _) in zip(intervals, intervals[1:])
    ]
    busy_us = sum(end - start for start, end in intervals)
    span_us = intervals[-1][1] - intervals[0][0]
    streams = sorted(
        {
            f"device={_event_args(event).get('device', 'unknown')},"
            f"stream={_event_args(event).get('stream', 'unknown')}"
            for event in events
        }
    )
    return {
        "event_count": len(events),
        "streams": streams,
        "span_us": span_us,
        "busy_union_us": busy_us,
        "uncovered_us": span_us - busy_us,
        "busy_fraction": busy_us / span_us if span_us else None,
        "all_dispatch_gaps": _stats(gaps),
        "gaps_at_or_above_threshold": _stats(
            gap for gap in gaps if gap >= threshold_us
        ),
    }


def _gpu_completion_markers(gpu_events: list[dict[str, Any]]) -> dict[str, Any]:
    markers = sorted(
        (
            event
            for event in gpu_events
            if _gpu_event_kind(event) == "memcpy"
            and _event_args(event).get("kind") == "DtoD"
            and _event_args(event).get("bytes") == 4
            and _event_args(event).get("stream") == 7
        ),
        key=lambda event: float(event["ts"]),
    )
    return {
        "marker_count": len(markers),
        "start_cadence": _stats(
            float(following["ts"]) - float(current["ts"])
            for current, following in zip(markers, markers[1:])
        ),
        "marker_duration": _stats(float(event["dur"]) for event in markers),
        "interpretation": (
            "The 4-byte stream-7 DtoD marker is visible once per decode step. "
            "Its cadence is device-visible completion cadence, not GPU idle."
        ),
    }


def _kernel_breakdown(
    kernel_events: list[dict[str, Any]],
    step_span_us: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], float]:
    category_duration: dict[str, float] = defaultdict(float)
    category_calls: Counter[str] = Counter()
    kernel_duration: dict[str, float] = defaultdict(float)
    kernel_calls: Counter[str] = Counter()
    for event in kernel_events:
        name = str(event.get("name", "unknown"))
        duration = float(event["dur"])
        category = _classify_kernel(name)
        category_duration[category] += duration
        category_calls[category] += 1
        kernel_duration[name] += duration
        kernel_calls[name] += 1

    total_kernel_us = sum(category_duration.values())
    categories = [
        {
            "category": category,
            "calls": category_calls[category],
            "total_us": duration,
            "kernel_time_percent": 100.0 * duration / total_kernel_us
            if total_kernel_us
            else 0.0,
            "sampled_step_span_percent": 100.0 * duration / step_span_us
            if step_span_us
            else 0.0,
        }
        for category, duration in sorted(
            category_duration.items(), key=lambda item: item[1], reverse=True
        )
    ]
    top_kernels = [
        {
            "name": name,
            "calls": kernel_calls[name],
            "total_us": duration,
            "kernel_time_percent": 100.0 * duration / total_kernel_us
            if total_kernel_us
            else 0.0,
        }
        for name, duration in sorted(
            kernel_duration.items(), key=lambda item: item[1], reverse=True
        )[:20]
    ]
    return categories, top_kernels, total_kernel_us


def _iteration_summary(events: list[dict[str, Any]]) -> dict[str, int]:
    iterations: list[tuple[int, int, int, int]] = []
    for event in events:
        if event.get("cat") != "user_annotation":
            continue
        match = ITERATION_RE.fullmatch(str(event.get("name", "")))
        if match:
            iterations.append(tuple(int(value) for value in match.groups()))
    prefill = sum(
        1
        for context_requests, context_tokens, _, _ in iterations
        if context_requests or context_tokens
    )
    decode = sum(
        1
        for context_requests, context_tokens, generation_requests, generation_tokens
        in iterations
        if not context_requests
        and not context_tokens
        and generation_requests
        and generation_tokens
    )
    return {
        "total": len(iterations),
        "decode_only": decode,
        "contains_prefill": prefill,
    }


def _graph_launches(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        (
            event
            for event in events
            if _is_complete(event)
            and event.get("cat") == "cuda_runtime"
            and GRAPH_LAUNCH_RE.search(str(event.get("name", "")))
        ),
        key=lambda event: float(event["ts"]),
    )


def _overlap_duration(
    event: dict[str, Any], start: float, end: float
) -> float:
    event_start = float(event["ts"])
    event_end = event_start + float(event["dur"])
    return max(0.0, min(event_end, end) - max(event_start, start))


def _cpu_graph_timing(
    events: list[dict[str, Any]], launches: list[dict[str, Any]]
) -> dict[str, Any]:
    if not launches:
        return {
            "launch_count": 0,
            "launch_start_cadence": _stats([]),
        }
    graph_thread = Counter(int(event["tid"]) for event in launches).most_common(1)[0][0]
    runtime_events = [
        event
        for event in events
        if _is_complete(event) and event.get("cat") == "cuda_runtime"
    ]
    intervals: list[dict[str, Any]] = []
    for current, following in zip(launches, launches[1:]):
        start = float(current["ts"])
        end = float(following["ts"])
        selected = [
            event
            for event in runtime_events
            if event.get("tid") == graph_thread and start <= float(event["ts"]) < end
        ]
        api_duration = {
            name: sum(
                _overlap_duration(event, start, end)
                for event in selected
                if event.get("name") == name
            )
            for name in RUNTIME_APIS
        }
        cadence = end - start
        sync_us = api_duration["hipEventSynchronize"]
        intervals.append(
            {
                "cadence_us": cadence,
                "main_thread_event_sync_us": sync_us,
                "cadence_minus_main_thread_event_sync_us": cadence - sync_us,
                "api_duration": api_duration,
            }
        )

    # The first launch is already queued when /start_profile becomes active.
    # Excluding its shortened interval gives a stable decode cadence summary.
    steady_intervals = intervals[1:] if len(intervals) > 2 else intervals
    auxiliary_sync: dict[str, Any] = {}
    sync_by_thread: dict[int, list[float]] = defaultdict(list)
    for event in runtime_events:
        if (
            event.get("name") == "hipEventSynchronize"
            and event.get("tid") != graph_thread
        ):
            sync_by_thread[int(event["tid"])].append(float(event["dur"]))
    for thread, durations in sync_by_thread.items():
        auxiliary_sync[str(thread)] = _stats(durations)

    runtime_per_interval = {
        name: _stats(
            interval["api_duration"][name] for interval in steady_intervals
        )
        for name in RUNTIME_APIS
    }
    return {
        "launch_count": len(launches),
        "main_worker_thread": graph_thread,
        "steady_state_excluded_front_intervals": len(intervals)
        - len(steady_intervals),
        "launch_api_duration": _stats(float(event["dur"]) for event in launches),
        "launch_start_cadence_all": _stats(
            float(following["ts"]) - float(current["ts"])
            for current, following in zip(launches, launches[1:])
        ),
        "launch_start_cadence_steady": _stats(
            interval["cadence_us"] for interval in steady_intervals
        ),
        "main_thread_event_sync_per_interval": _stats(
            interval["main_thread_event_sync_us"]
            for interval in steady_intervals
        ),
        "cadence_minus_main_thread_event_sync": _stats(
            interval["cadence_minus_main_thread_event_sync_us"]
            for interval in steady_intervals
        ),
        "main_thread_runtime_api_per_interval": runtime_per_interval,
        "auxiliary_event_sync_threads": auxiliary_sync,
        "interpretation": (
            "Cadence and CPU runtime blocking are directly observed. "
            "EventSynchronize time is a CPU wait and is not proof of GPU idle."
        ),
    }


def _cpu_iteration_timing(
    events: list[dict[str, Any]], launches: list[dict[str, Any]]
) -> dict[str, Any]:
    if not launches:
        return {"matched_intervals": 0}
    graph_thread = Counter(int(event["tid"]) for event in launches).most_common(1)[0][0]
    annotations = sorted(
        (
            event
            for event in events
            if _is_complete(event)
            and event.get("cat") == "user_annotation"
            and ITERATION_RE.fullmatch(str(event.get("name", "")))
        ),
        key=lambda event: float(event["ts"]),
    )
    blocking_syncs = [
        event
        for event in events
        if _is_complete(event)
        and event.get("cat") == "cuda_runtime"
        and event.get("name") == "hipEventSynchronize"
        and event.get("tid") == graph_thread
        and float(event["dur"]) >= 1000.0
    ]
    rows: list[dict[str, float]] = []
    for current, following in zip(annotations, annotations[1:]):
        annotation_start = float(current["ts"])
        annotation_end = annotation_start + float(current["dur"])
        next_start = float(following["ts"])
        matching_launches = [
            launch
            for launch in launches
            if annotation_start <= float(launch["ts"]) < annotation_end
        ]
        matching_syncs = [
            sync
            for sync in blocking_syncs
            if annotation_end <= float(sync["ts"]) < next_start
        ]
        if len(matching_launches) != 1 or len(matching_syncs) != 1:
            continue
        launch = matching_launches[0]
        sync = matching_syncs[0]
        launch_end = float(launch["ts"]) + float(launch["dur"])
        sync_end = float(sync["ts"]) + float(sync["dur"])
        rows.append(
            {
                "annotation_start_cadence_us": next_start - annotation_start,
                "annotation_duration_us": float(current["dur"]),
                "annotation_start_to_graph_launch_us": float(launch["ts"])
                - annotation_start,
                "graph_launch_end_to_annotation_end_us": annotation_end
                - launch_end,
                "annotation_end_to_blocking_sync_start_us": float(sync["ts"])
                - annotation_end,
                "blocking_sync_duration_us": float(sync["dur"]),
                "blocking_sync_end_to_next_annotation_us": next_start - sync_end,
            }
        )
    fields = (
        "annotation_start_cadence_us",
        "annotation_duration_us",
        "annotation_start_to_graph_launch_us",
        "graph_launch_end_to_annotation_end_us",
        "annotation_end_to_blocking_sync_start_us",
        "blocking_sync_duration_us",
        "blocking_sync_end_to_next_annotation_us",
    )
    return {
        "matched_intervals": len(rows),
        **{field: _stats(row[field] for row in rows) for field in fields},
        "interpretation": (
            "The long main-thread hipEventSynchronize is observed CPU blocking "
            "on device work, not CPU compute overhead and not evidence of GPU idle."
        ),
    }


def _expanded_graph_sample(
    gpu_events: list[dict[str, Any]],
    launches: list[dict[str, Any]],
    idle_threshold_us: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    launch_correlations = {
        correlation
        for event in launches
        if (correlation := _correlation(event)) is not None
    }
    child_counts: Counter[int] = Counter()
    for event in gpu_events:
        correlation = _correlation(event)
        if (
            correlation in launch_correlations
            and _event_args(event).get("kind") == "Dispatch Task"
        ):
            child_counts[correlation] += 1

    if not child_counts:
        return (
            {
                "mode": "no_expanded_graph_children",
                "expanded_launch_count": 0,
                "warning": (
                    "No graph child dispatches were expanded; this trace cannot "
                    "provide a per-step GPU kernel breakdown."
                ),
            },
            {},
        )

    expanded_launches = [
        launch
        for launch in launches
        if _correlation(launch) in child_counts
    ]
    # Recent ROCm/Kineto versions expand every replay in the active profiler
    # window, while older versions expanded only one.  Select a middle replay
    # and bound it by the first child of the following replay so eager LM-head
    # and sampler kernels remain part of exactly one decode step.
    sample_index = len(expanded_launches) // 2
    sample_launch = expanded_launches[sample_index]
    sample_correlation = _correlation(sample_launch)
    assert sample_correlation is not None
    graph_children = [
        event
        for event in gpu_events
        if _correlation(event) == sample_correlation
        and _event_args(event).get("kind") == "Dispatch Task"
    ]
    child_start = min(float(event["ts"]) for event in graph_children)
    next_child_start = None
    if sample_index + 1 < len(expanded_launches):
        next_correlation = _correlation(expanded_launches[sample_index + 1])
        next_children = [
            event
            for event in gpu_events
            if _correlation(event) == next_correlation
            and _event_args(event).get("kind") == "Dispatch Task"
        ]
        if next_children:
            next_child_start = min(float(event["ts"]) for event in next_children)
    sampled_step_events = [
        event
        for event in gpu_events
        if float(event["ts"]) >= child_start
        and (next_child_start is None or float(event["ts"]) < next_child_start)
        and (
            _correlation(event) == sample_correlation
            or (
                _correlation(event) is not None
                and _correlation(event) > sample_correlation
            )
        )
    ]
    sampled_timeline = _timeline_summary(sampled_step_events, idle_threshold_us)
    sampled_kernels = [
        event for event in sampled_step_events if _gpu_event_kind(event) == "kernel"
    ]
    categories, top_kernels, total_kernel_us = _kernel_breakdown(
        sampled_kernels,
        float(sampled_timeline["span_us"]),
    )
    launch_ordinal = launches.index(sample_launch) + 1
    capture = {
        "mode": "single_expanded_replay",
        "expanded_launch_count": len(child_counts),
        "total_launch_count": len(launches),
        "sampled_launch_ordinal": launch_ordinal,
        "sampled_launch_correlation": sample_correlation,
        "graph_child_event_count": len(graph_children),
        "graph_child_timeline": _timeline_summary(
            graph_children, idle_threshold_us
        ),
        "next_graph_child_start_us": next_child_start,
        "warning": (
            "The sampled step is bounded by adjacent expanded HIP Graph "
            "replays. Inter-replay cadence still includes profiler overhead."
            if next_child_start is not None
            else "Only one expanded HIP Graph replay was available; "
            "inter-replay GPU idle cannot be derived from this trace."
        ),
    }
    sample = {
        "selection": (
            "Expanded graph children plus eager tail kernels bounded by the "
            "following expanded replay."
        ),
        "gpu_timeline": sampled_timeline,
        "kernel_event_count": len(sampled_kernels),
        "kernel_time_sum_us": total_kernel_us,
        "kernel_categories": categories,
        "top_kernels": top_kernels,
    }
    return capture, sample


def _summarize_trace(path: Path, idle_threshold_us: float) -> dict[str, Any]:
    trace_events = _events(_open_trace(path))
    gpu_events = [event for event in trace_events if _gpu_event_kind(event)]
    raw_kernel_count = sum(
        1 for event in gpu_events if _gpu_event_kind(event) == "kernel"
    )
    launches = _graph_launches(trace_events)
    graph_capture, sampled_step = _expanded_graph_sample(
        gpu_events,
        launches,
        idle_threshold_us,
    )
    return {
        "trace": str(path),
        "trace_event_count": len(trace_events),
        "raw_gpu_event_count": len(gpu_events),
        "raw_kernel_event_count": raw_kernel_count,
        "iteration_annotations": _iteration_summary(trace_events),
        "gpu_completion_markers": _gpu_completion_markers(gpu_events),
        "cpu_graph_timing": _cpu_graph_timing(trace_events, launches),
        "cpu_iteration_timing": _cpu_iteration_timing(trace_events, launches),
        "graph_child_capture": graph_capture,
        "sampled_decode_step": sampled_step,
        "cuda_time_total_interpretation": (
            "profiler_out includes one expanded graph replay, repeated visible "
            "non-graph events, and boundary work; it is not 64 times the per-step "
            "GPU kernel cost."
        ),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace_dir", type=Path)
    parser.add_argument("--idle-threshold-us", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    trace_dir = args.trace_dir.resolve()
    trace_paths = sorted(trace_dir.rglob("*.pt.trace.json"))
    trace_paths.extend(sorted(trace_dir.rglob("*.pt.trace.json.gz")))
    if not trace_paths:
        raise SystemExit(f"no torch profiler traces found under {trace_dir}")
    if args.idle_threshold_us < 0:
        raise SystemExit("--idle-threshold-us must be non-negative")

    summary = {
        "trace_dir": str(trace_dir),
        "time_unit": "microseconds",
        "idle_threshold_us": args.idle_threshold_us,
        "cuda_time_total_files": sorted(
            str(path.relative_to(trace_dir))
            for path in trace_dir.rglob("profiler_out_*.txt")
        ),
        "workers": [
            _summarize_trace(path, args.idle_threshold_us) for path in trace_paths
        ],
    }
    output_path = (
        args.output.resolve()
        if args.output
        else trace_dir / "decode_trace_summary.json"
    )
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(summary, output_file, indent=2, sort_keys=True)
        output_file.write("\n")

    print(f"Analyzed {len(trace_paths)} worker trace(s): {output_path}")
    for worker in summary["workers"]:
        annotations = worker["iteration_annotations"]
        cpu_timing = worker["cpu_graph_timing"]
        capture = worker["graph_child_capture"]
        sample = worker["sampled_decode_step"]
        cadence = cpu_timing.get("launch_start_cadence_steady", {}).get("p50_us")
        span = sample.get("gpu_timeline", {}).get("span_us")
        print(
            f"{Path(worker['trace']).name}: "
            f"decode_annotations={annotations['decode_only']}, "
            f"prefill_annotations={annotations['contains_prefill']}, "
            f"graph_launches={cpu_timing['launch_count']}, "
            f"expanded_replays={capture['expanded_launch_count']}, "
            f"cadence_p50_us={cadence}, sampled_step_span_us={span}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
