#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Measure removing Qwen GDN's fused ``b``/``a`` materialization.

The Qwen non-interleaved projection produces ``[b, a]`` in one tensor.  The
legacy graph materializes both halves before the recurrent kernel.  On gfx1201
the no-spec packed recurrent kernel consumes the token stride directly, so the
copy can be skipped.  This benchmark models the single fused copy emitted by
Inductor (rather than timing two eager ``contiguous`` calls) and compares the
complete copy+recurrent CUDA/HIP graph against the strided-view graph.

Qwen3.6-27B TP2 production dimensions are H=8, HV=24, K=V=128.  Token count 4
also represents the target+MTP3 verification shape; MTP keeps the legacy copy
and is checked here for exact layout semantics, but is intentionally not routed
through the strided optimization.
"""

import argparse
import json
import statistics
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from vllm.model_executor.layers.fla.ops.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from vllm.model_executor.layers.fla.ops.fused_gdn_prefill_post_conv import (
    fused_post_conv_prep,
)
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    _materialize_gdn_ba,
)


KEY_HEADS = 8
VALUE_HEADS = 24
KEY_DIM = 128
VALUE_DIM = 128


def _capture(fn: Callable[[], Any]) -> tuple[Callable[[], None], object]:
    # Compile every Triton specialization outside capture first.
    fn()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    return graph.replay, graph


def _measure_round(
    fn: Callable[[], Any], iterations: int
) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iterations


def _summary(samples_us: list[float]) -> dict[str, Any]:
    ordered = sorted(samples_us)
    p95_index = min(len(ordered) - 1, round(0.95 * (len(ordered) - 1)))
    return {
        "raw_us": samples_us,
        "median_us": statistics.median(samples_us),
        "min_us": ordered[0],
        "p95_us": ordered[p95_index],
    }


def _make_inputs(
    tokens: int, *, include_recurrent_state: bool = True
) -> dict[str, torch.Tensor]:
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(19100 + tokens)
    qkv_dim = 2 * KEY_HEADS * KEY_DIM + VALUE_HEADS * VALUE_DIM
    inputs = {
        "mixed_qkv": torch.randn(
            (tokens, qkv_dim),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        ),
        "ba": torch.randn(
            (tokens, 2 * VALUE_HEADS),
            device=device,
            dtype=torch.bfloat16,
            generator=generator,
        ),
        "A_log": torch.randn(
            (VALUE_HEADS,),
            device=device,
            dtype=torch.float32,
            generator=generator,
        ),
        "dt_bias": torch.randn(
            (VALUE_HEADS,),
            device=device,
            dtype=torch.float32,
            generator=generator,
        ),
    }
    if include_recurrent_state:
        inputs["state"] = torch.randn(
            (tokens + 1, VALUE_HEADS, VALUE_DIM, KEY_DIM),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        inputs["indices"] = torch.arange(
            1, tokens + 1, device=device, dtype=torch.int32
        )
    return inputs


def _run_case(
    tokens: int, warmup: int, iterations: int, repeats: int
) -> dict[str, Any]:
    x = _make_inputs(tokens)
    ba = x["ba"]
    b_view, a_view = ba.chunk(2, dim=-1)
    assert b_view.stride() == a_view.stride() == (2 * VALUE_HEADS, 1)

    b_contig = torch.empty_like(b_view, memory_format=torch.contiguous_format)
    a_contig = torch.empty_like(a_view, memory_format=torch.contiguous_format)
    state_baseline = x["state"].clone()
    state_strided = x["state"].clone()
    out_baseline = ba.new_empty(tokens, 1, VALUE_HEADS, VALUE_DIM)
    out_strided = torch.empty_like(out_baseline)

    def recurrent(
        a: torch.Tensor,
        b: torch.Tensor,
        state: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=x["mixed_qkv"],
            a=a,
            b=b,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            scale=KEY_DIM**-0.5,
            initial_state=state,
            out=out,
            ssm_state_indices=x["indices"],
            use_qk_l2norm_in_kernel=True,
        )

    def baseline() -> None:
        _materialize_gdn_ba(ba, b_contig, a_contig)
        recurrent(a_contig, b_contig, state_baseline, out_baseline)

    def strided() -> None:
        recurrent(a_view, b_view, state_strided, out_strided)

    # Compare from identical state before the timing graphs mutate it.
    baseline()
    strided()
    torch.accelerator.synchronize()
    output_exact = torch.equal(out_baseline, out_strided)
    state_exact = torch.equal(state_baseline, state_strided)
    torch.testing.assert_close(out_strided, out_baseline, rtol=0, atol=0)
    torch.testing.assert_close(state_strided, state_baseline, rtol=0, atol=0)
    torch.testing.assert_close(b_contig, b_view, rtol=0, atol=0)
    torch.testing.assert_close(a_contig, a_view, rtol=0, atol=0)

    # MTP3 is deliberately guarded to the legacy layout.  Verify its shape,
    # values, storage and stride without benchmarking a path we do not change.
    mtp_b, mtp_a = b_view.contiguous(), a_view.contiguous()
    torch.testing.assert_close(mtp_b, b_view, rtol=0, atol=0)
    torch.testing.assert_close(mtp_a, a_view, rtol=0, atol=0)
    mtp_layout_exact = bool(
        mtp_b.is_contiguous()
        and mtp_a.is_contiguous()
        # A [1, HV] split view is already contiguous by PyTorch's definition,
        # so eager ``contiguous`` may legally share storage for that degenerate
        # shape.  MTP3's production target+draft shape has four rows and must
        # materialize both halves.
        and (
            tokens == 1
            or (
                mtp_b.untyped_storage().data_ptr()
                != ba.untyped_storage().data_ptr()
                and mtp_a.untyped_storage().data_ptr()
                != ba.untyped_storage().data_ptr()
            )
        )
    )

    baseline_replay, baseline_graph = _capture(baseline)
    strided_replay, strided_graph = _capture(strided)
    copy_replay, copy_graph = _capture(
        lambda: _materialize_gdn_ba(ba, b_contig, a_contig)
    )
    # Keep graph pools alive until all measurements finish.
    graph_lifetimes = (baseline_graph, strided_graph, copy_graph)

    for _ in range(warmup):
        baseline_replay()
        strided_replay()
        copy_replay()
    torch.accelerator.synchronize()

    timings: dict[str, list[float]] = {
        "legacy_copy_plus_recurrent": [],
        "strided_recurrent": [],
        "copy_only": [],
    }
    # A/B then B/A gives an ABBA sequence across each pair of repeats.  Keep
    # the diagnostic copy-only timing outside that sequence so it cannot bias
    # the comparison through a third graph replay between B and B.
    for repeat in range(repeats):
        order = (
            (
                ("legacy_copy_plus_recurrent", baseline_replay),
                ("strided_recurrent", strided_replay),
            )
            if repeat % 2 == 0
            else (
                ("strided_recurrent", strided_replay),
                ("legacy_copy_plus_recurrent", baseline_replay),
            )
        )
        for name, fn in order:
            timings[name].append(_measure_round(fn, iterations))
    for _ in range(repeats):
        timings["copy_only"].append(_measure_round(copy_replay, iterations))

    baseline_us = statistics.median(timings["legacy_copy_plus_recurrent"])
    strided_us = statistics.median(timings["strided_recurrent"])
    saved_us = baseline_us - strided_us
    del graph_lifetimes
    return {
        "tokens": tokens,
        "correctness": {
            "no_mtp_output_bit_exact": output_exact,
            "no_mtp_state_bit_exact": state_exact,
            "mtp3_legacy_layout_exact": mtp_layout_exact,
            "strided_stride": list(b_view.stride()),
            "mtp3_stride": list(mtp_b.stride()),
        },
        "timings": {name: _summary(values) for name, values in timings.items()},
        "effect": {
            "saved_us": saved_us,
            "recurrent_graph_speedup_percent": (
                saved_us / baseline_us * 100.0
            ),
            "estimated_48_layer_saved_ms_per_decode_step": saved_us * 48 / 1000,
        },
    }


def _run_prefill_case(
    tokens: int, warmup: int, iterations: int, repeats: int
) -> dict[str, Any]:
    x = _make_inputs(tokens, include_recurrent_state=False)
    ba = x["ba"]
    b_view, a_view = ba.chunk(2, dim=-1)
    b_contig = torch.empty_like(b_view, memory_format=torch.contiguous_format)
    a_contig = torch.empty_like(a_view, memory_format=torch.contiguous_format)

    def post_conv(a: torch.Tensor, b: torch.Tensor):
        return fused_post_conv_prep(
            conv_output=x["mixed_qkv"],
            a=a,
            b=b,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            num_k_heads=KEY_HEADS,
            head_k_dim=KEY_DIM,
            head_v_dim=VALUE_DIM,
            apply_l2norm=True,
            output_g_exp=False,
        )

    def baseline():
        _materialize_gdn_ba(ba, b_contig, a_contig)
        return post_conv(a_contig, b_contig)

    def strided():
        return post_conv(a_view, b_view)

    baseline_outputs = baseline()
    strided_outputs = strided()
    torch.accelerator.synchronize()
    output_bit_exact = True
    for actual, expected in zip(strided_outputs, baseline_outputs):
        output_bit_exact &= torch.equal(actual, expected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    baseline_replay, baseline_graph = _capture(baseline)
    strided_replay, strided_graph = _capture(strided)
    copy_replay, copy_graph = _capture(
        lambda: _materialize_gdn_ba(ba, b_contig, a_contig)
    )
    graph_lifetimes = (baseline_graph, strided_graph, copy_graph)
    for _ in range(warmup):
        baseline_replay()
        strided_replay()
        copy_replay()
    torch.accelerator.synchronize()

    timings: dict[str, list[float]] = {
        "legacy_copy_plus_post_conv": [],
        "strided_post_conv": [],
        "copy_only": [],
    }
    for repeat in range(repeats):
        order = (
            ("legacy_copy_plus_post_conv", baseline_replay),
            ("strided_post_conv", strided_replay),
            ("copy_only", copy_replay),
        )
        if repeat % 2:
            order = tuple(reversed(order))
        for name, fn in order:
            timings[name].append(_measure_round(fn, iterations))

    baseline_us = statistics.median(timings["legacy_copy_plus_post_conv"])
    strided_us = statistics.median(timings["strided_post_conv"])
    saved_us = baseline_us - strided_us
    del graph_lifetimes
    return {
        "tokens": tokens,
        "correctness": {
            "prefill_outputs_bit_exact": output_bit_exact,
            "strided_stride": list(b_view.stride()),
        },
        "timings": {name: _summary(values) for name, values in timings.items()},
        "effect": {
            "saved_us": saved_us,
            "post_conv_graph_speedup_percent": saved_us / baseline_us * 100.0,
            "estimated_48_layer_saved_ms_per_prefill": saved_us * 48 / 1000,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument(
        "--prefill-tokens", type=int, nargs="+", default=[32, 512, 2048, 8192]
    )
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--prefill-warmup", type=int, default=20)
    parser.add_argument("--prefill-iterations", type=int, default=100)
    parser.add_argument("--skip-prefill", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--allow-other-arch", action="store_true")
    args = parser.parse_args()

    torch.cuda.set_device(args.device)
    props = torch.cuda.get_device_properties(args.device)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if arch != "gfx1201" and not args.allow_other_arch:
        raise RuntimeError(f"expected gfx1201, found {arch or props.name}")

    report: dict[str, Any] = {
        "metadata": {
            "arch": arch,
            "key_heads": KEY_HEADS,
            "value_heads": VALUE_HEADS,
            "key_dim": KEY_DIM,
            "value_dim": VALUE_DIM,
            "dtype": "bfloat16",
            "state_dtype": "float32",
            "hip_graph": True,
            "warmup": args.warmup,
            "iterations": args.iterations,
            "repeats": args.repeats,
        },
        "decode_results": [],
        "prefill_results": [],
    }
    for tokens in args.tokens:
        result = _run_case(tokens, args.warmup, args.iterations, args.repeats)
        report["decode_results"].append(result)
        print(json.dumps({"mode": "decode", **result}, sort_keys=True))
    if not args.skip_prefill:
        for tokens in args.prefill_tokens:
            result = _run_prefill_case(
                tokens,
                args.prefill_warmup,
                args.prefill_iterations,
                args.repeats,
            )
            report["prefill_results"].append(result)
            print(json.dumps({"mode": "prefill", **result}, sort_keys=True))

    if args.json_output is not None:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
