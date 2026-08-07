# SPDX-License-Identifier: Apache-2.0
"""Isolated AITER fused FP8-quant microbench for Qwen3.5/3.6-27B.

This benchmark does not alter vLLM's production dispatch.  It compares the
candidate fused Triton kernels with the separate operators used on ROCm:

* RMSNorm + dynamic per-1x128 FP8 quant, hidden size 5120.
* GDN gated RMSNorm + dynamic per-1x128 FP8 quant, 24 TP-local heads x 128.
* SiLU-and-mul + dynamic per-1x128 FP8 quant, TP-local 17408 -> 8704.

Run from an environment containing this vLLM checkout and its AITER checkout:

  python benchmarks/kernels/benchmark_aiter_fused_fp8_quant_r9700.py
"""

from __future__ import annotations

import argparse
import gc
from collections.abc import Callable

import torch

import aiter
from aiter.ops.triton.activation import act_mul_and_fp8_group_quant
from aiter.ops.triton.quant import (
    fused_rms_fp8_group_quant,
    fused_rms_gated_fp8_group_quant,
)
from vllm import _custom_ops as vllm_ops
from vllm.model_executor.layers.fla.ops.layernorm_guard import rmsnorm_fn
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.platforms import current_platform


HIDDEN = 5120
TP_LOCAL_GATE_UP = 17408
TP_LOCAL_INTERMEDIATE = TP_LOCAL_GATE_UP // 2
GDN_LOCAL_HEADS = 24
GDN_HEAD_DIM = 128
GROUP_SIZE = 128
EPS = 1e-6
FP8_DTYPE = current_platform.fp8_dtype()


def quant_1x128(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The native vLLM quant used by the live gfx1201 configuration."""
    return per_token_group_quant_fp8(
        x.contiguous(),
        GROUP_SIZE,
        dtype=FP8_DTYPE,
        use_ue8m0=False,
    )


def dequant(q: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return (
        q.float().view(q.shape[0], -1, GROUP_SIZE)
        * scales.float().unsqueeze(-1)
    ).flatten(1)


@torch.inference_mode()
def time_us(fn: Callable[[], object], warmup: int, repeat: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeat):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / repeat


def error_summary(
    fused_q: torch.Tensor,
    fused_s: torch.Tensor,
    reference: torch.Tensor,
) -> str:
    restored = dequant(fused_q, fused_s)
    diff = (restored - reference.float()).abs()
    denom = reference.float().abs().clamp_min(1e-6)
    return (
        f"max_abs={diff.max().item():.4g} "
        f"mean_abs={diff.mean().item():.4g} "
        f"max_rel={(diff / denom).max().item():.4g}"
    )


@torch.inference_mode()
def bench_rms(m: int, dtype: torch.dtype, warmup: int, repeat: int) -> None:
    x = torch.randn((m, HIDDEN), device="cuda", dtype=dtype)
    weight = 0.5 + torch.rand((HIDDEN,), device="cuda", dtype=dtype)
    residual = torch.randn_like(x)

    def native_rms():
        # Keep this benchmark independent of AITER's large CK RMSNorm JIT
        # module.  The candidate below is a Triton kernel, while the live
        # gfx1201 baseline uses vLLM's already-built native RMSNorm path.
        out = torch.empty_like(x)
        vllm_ops.rms_norm(out, x, weight, EPS)
        return out

    def baseline():
        return quant_1x128(native_rms())

    def fused():
        (q, s), _, _, _ = fused_rms_fp8_group_quant(
            x,
            weight,
            EPS,
            group_size=GROUP_SIZE,
            dtype_quant=FP8_DTYPE,
        )
        return q, s

    def vllm_fused():
        return vllm_ops.rms_norm_per_block_quant(
            x,
            weight,
            EPS,
            FP8_DTYPE,
            [1, GROUP_SIZE],
        )

    def vllm_fused_residual():
        return vllm_ops.rms_norm_per_block_quant(
            x,
            weight,
            EPS,
            FP8_DTYPE,
            [1, GROUP_SIZE],
            residual=residual,
        )

    def fused_residual():
        (q, s), _, _, residual_out = fused_rms_fp8_group_quant(
            x,
            weight,
            EPS,
            group_size=GROUP_SIZE,
            dtype_quant=FP8_DTYPE,
            res1=residual,
        )
        return q, s, residual_out

    reference = native_rms()
    q, s = fused()
    base_us = time_us(baseline, warmup, repeat)
    vllm_us = time_us(vllm_fused, warmup, repeat)
    fused_us = time_us(fused, warmup, repeat)
    print(
        f"rms128      M={m:5d} N={HIDDEN:5d} separate={base_us:9.2f}us "
        f"vllm={vllm_us:9.2f}us aiter={fused_us:9.2f}us "
        f"vs-vllm={vllm_us / fused_us:6.3f}x "
        f"{error_summary(q, s, reference)}"
    )

    # Qwen's two pre-projection norms are fused-add variants.  Keep this
    # separate from the no-residual line so the production opportunity is not
    # inferred from a cheaper contract.
    residual.copy_(torch.randn_like(residual))
    vllm_res_us = time_us(vllm_fused_residual, warmup, repeat)
    residual.copy_(torch.randn_like(residual))
    aiter_res_us = time_us(fused_residual, warmup, repeat)
    print(
        f"rms128+res  M={m:5d} N={HIDDEN:5d} vllm={vllm_res_us:9.2f}us "
        f"aiter={aiter_res_us:9.2f}us "
        f"vs-vllm={vllm_res_us / aiter_res_us:6.3f}x"
    )


@torch.inference_mode()
def bench_gated(m: int, dtype: torch.dtype, warmup: int, repeat: int) -> None:
    # Qwen3.5/3.6 TP=2: 48 value heads become 24 local heads. RMSNormGated
    # operates independently on each 128-wide head before the heads are merged.
    rows = m * GDN_LOCAL_HEADS
    x = torch.randn((rows, GDN_HEAD_DIM), device="cuda", dtype=dtype)
    z = torch.randn_like(x)
    weight = 0.5 + torch.rand((GDN_HEAD_DIM,), device="cuda", dtype=dtype)

    def norm():
        return rmsnorm_fn(
            x,
            weight,
            None,
            z=z,
            eps=EPS,
            group_size=None,
            norm_before_gate=True,
            activation="silu",
        )

    def baseline():
        return quant_1x128(norm())

    def fused():
        return fused_rms_gated_fp8_group_quant(
            x,
            weight,
            None,
            z,
            EPS,
            norm_before_gate=True,
            activation="silu",
            out_dtype=FP8_DTYPE,
            group_size=GROUP_SIZE,
        )

    reference = norm()
    q, s = fused()
    base_us = time_us(baseline, warmup, repeat)
    fused_us = time_us(fused, warmup, repeat)
    print(
        f"gated-rms  Mtok={m:5d} rows={rows:6d} N={GDN_HEAD_DIM:3d} "
        f"base={base_us:9.2f}us fused={fused_us:9.2f}us "
        f"speedup={base_us / fused_us:6.3f}x {error_summary(q, s, reference)}"
    )


@torch.inference_mode()
def bench_silu(m: int, dtype: torch.dtype, warmup: int, repeat: int) -> None:
    x = torch.randn((m, TP_LOCAL_GATE_UP), device="cuda", dtype=dtype)
    activated = torch.empty(
        (m, TP_LOCAL_INTERMEDIATE), device="cuda", dtype=dtype
    )

    def activation():
        torch.ops._C.silu_and_mul(activated, x)
        return activated

    def baseline():
        return quant_1x128(activation())

    def fused():
        return act_mul_and_fp8_group_quant(
            x,
            activation="silu",
            group_size=GROUP_SIZE,
            dtype_quant=FP8_DTYPE,
        )

    def vllm_fused():
        return vllm_ops.silu_and_mul_per_block_quant(
            x,
            GROUP_SIZE,
            FP8_DTYPE,
        )

    reference = activation().clone()
    q, s = fused()
    base_us = time_us(baseline, warmup, repeat)
    vllm_us = time_us(vllm_fused, warmup, repeat)
    fused_us = time_us(fused, warmup, repeat)
    print(
        f"silu128     M={m:5d} N={TP_LOCAL_GATE_UP:5d}->{TP_LOCAL_INTERMEDIATE:4d} "
        f"separate={base_us:9.2f}us vllm={vllm_us:9.2f}us "
        f"aiter={fused_us:9.2f}us vs-vllm={vllm_us / fused_us:6.3f}x "
        f"{error_summary(q, s, reference)}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m-values", default="1,16,128,512,4096,8192", help="comma-separated"
    )
    parser.add_argument(
        "--ops", default="rms,gated,silu", help="subset of rms,gated,silu"
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=100)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.cuda.set_device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    m_values = [int(v) for v in args.m_values.split(",")]
    selected = set(args.ops.split(","))
    benches = {"rms": bench_rms, "gated": bench_gated, "silu": bench_silu}
    unknown = selected - benches.keys()
    if unknown:
        raise ValueError(f"unknown --ops values: {sorted(unknown)}")

    props = torch.cuda.get_device_properties(args.device)
    print(
        f"device={props.name} CUs={props.multi_processor_count} dtype={dtype} "
        f"fp8={FP8_DTYPE} warmup={args.warmup} repeat={args.repeat}"
    )
    for m in m_values:
        for name, bench in benches.items():
            if name in selected:
                bench(m, dtype, args.warmup, args.repeat)
                torch.cuda.synchronize()
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
