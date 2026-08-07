# R9700 gfx1201 final validation — 2026-07-26

> 2026-07-27 hardware addendum: GPU1 has been restored to x16 and verified
> with TransferBench. The x8 qualification and x8 end-to-end figures below are
> retained as the regression baseline, not as the current hardware state.

## Outcome

The current scripts now reproduce the current worktree rather than the older
unsourced peak figures. Decode remains near the requested no-MTP target.
Configured Gemma AITER prefill GEMMs exceed 220 TFLOP/s/card in the tuner
aggregate, but Qwen block-FP8 and end-to-end prefill do not yet meet the
220 TFLOP/s/card and 4200 token/s targets.

The known GPU1 PCIe link is currently Gen4 x8. The user plans to reseat/fix it.
No communication result from this run was used to accept a compute kernel.
Single-card tuner and clock A/B results are independent of that link.

## Fixed issues

1. Gemma's 10 full-attention layers use two projection shapes that were absent
   from the production AITER table: `(10240,5376)` and `(5376,8192)`. They are
   now tuned and dispatched by tensor contract. The other 50 sliding-attention
   layers keep their existing four shapes.
2. AITER mid-M capability was narrowed after a real server capture showed no
   valid CK solution at M=32 for `(5376,8192)`. M `9..255` therefore retains
   the safe Triton fallback.
3. Qwen aligned-cache requests use physical M=4160/448 rather than only the
   logical prompt length. Three M=4160 block-FP8 configurations passed a
   repeated 3% microbenchmark gate and are exact-M-only.
4. The benchmark runner now runs context-matched warmup by default. This
   removes first-request block-FP8 and Unified Attention JIT from scored
   samples. Set `RUN_WARMUP=0` only when deliberately measuring cold start.
5. The prefill trace analyzer no longer fails on inferred shapes with zero
   calls.
6. The stale `triton-3.7.1.dist-info` was removed. Triton import and package
   metadata now both report 3.6.0 from source commit `0f380657`.

## Current end-to-end results

All entries use TP2, no MTP, `ROCM_AITER_UNIFIED_ATTN`, five cold-prefix scored
requests per context, output length 256, concurrency one, and median per-request
TTFT/TPOT. The power policy is 300 W, COMPUTE profile, automatic DPM.

### Qwen3.6-27B-FP8

Raw directory:
`/tmp/gfx1201-final-validation/qwen-e2e-post-real-m`

| Context | Prefill token/s | Decode token/s |
|---:|---:|---:|
| 512 | 2917.14 | 39.03 |
| 4608 | 2961.54 | 38.61 |
| 8704 | 2907.62 | 38.34 |
| 32768 | 2533.04 | 36.48 |
| Geometric mean | 2824.32 | 38.10 |

The prior same-worktree four-point run was 2831.73/38.10 geometric mean. The
new exact-M configurations are end-to-end neutral within noise, while the
accepted individual M=4160 shapes improve 3.2%, 3.2% and 4.6% in repeated
single-card tests. They remain enabled because their dispatch is exact-only
and no context regressed by 3%.

### Gemma-4-31B-it-heretic-FP8-Dynamic

Raw directory:
`/tmp/gfx1201-final-validation/gemma-e2e-global-shapes`

| Context | Prefill token/s | Decode token/s |
|---:|---:|---:|
| 512 | 2926.31 | 30.87 |
| 4608 | 2663.74 | 29.53 |
| 8704 | 2378.43 | 29.17 |
| 32768 | 1433.48 | 27.24 |
| Geometric mean | 2270.51 | 29.17 |

The older 3500-class Gemma values have no retained raw request JSON and are
not used as an acceptance baseline.

## Compute-kernel results

### Gemma dynamic FP8

The six real TP2 projection shapes, weighted by the 50 sliding-attention,
10 full-attention and 60 MLP layer call counts, measure:

| M | Tuned weighted TFLOP/s/card |
|---:|---:|
| 512 | 225.08 |
| 4608 | 232.43 |
| 8192 | 228.89 |
| all points | 228.80 |

These are short, hot tuner measurements. Public hot-path checks for the two
new full-attention shapes measured 183.75–231.45 TFLOP/s for AITER versus
116.93–166.97 TFLOP/s for the previous generic route, with all outputs
correct and maximum absolute error no greater than 0.0078125.

Raw files:

- `/tmp/gfx1201-final-validation/gemma-global-attn-aiter-tuned.csv`
- `/tmp/gfx1201-final-validation/gemma-global-attn-public-hot.json`
- `/tmp/gfx1201-final-validation/gemma-global-skinny-auto.json`

### Qwen block FP8

The physical M=4160 sweep produces a call-weighted 185.17 TFLOP/s/card after
accepted tuning versus 183.21 before. The earlier multi-M production screen
measured approximately 200.03 TFLOP/s/card; the packed-B candidate measured
194.62 and was rejected.

Raw files:

- `/tmp/gfx1201-final-validation/qwen-real-m-tuning-report.json`
- `/tmp/gfx1201-final-validation/qwen-block-fp8-packed-screen.json`

Qwen block-FP8 therefore remains below the 220 TFLOP/s/card target. A Gemma
per-channel AITER result must not be presented as a Qwen blockscale result;
they have different quantization contracts and layouts.

## Non-PCIe bottleneck findings

A bounded 4608-token prefill trace is stored under
`/tmp/gfx1201-final-validation/qwen-prefill-profile-current-20260726`.
The deliberately cold trace observed runtime JIT and is not a throughput
number. Its useful kernel breakdown was:

- block-FP8 GEMM: about 42% of rank-mean kernel time for the 4160-token chunk;
- GDN core: about 5.7%;
- attention/KV cache: about 2.7%;
- norm/activation/quant: about 5.3%.

The trace also shows large collective wait and profiler/JIT gaps. Because GPU1
is currently x8, those values are recorded but excluded from compute-kernel
acceptance.

Manual clock masks are not a solution. On the representative Gemma GEMM,
automatic DPM measured 224.96 and 223.36 TFLOP/s in the two A runs; the manual
SCLK/MCLK/FCLK run measured 208.36 TFLOP/s, a roughly 7% regression. Final
profiles keep automatic DPM after setting 300 W and COMPUTE.

Raw directory:
`/tmp/gfx1201-final-validation/clock-ab`

## Final model launch profiles

Run the performance policy once after boot:

```bash
sudo /opt/apps/vllm-rocm/vllm/scripts/rocm/gfx1201/configure_r9700_performance.sh
export VLLM_API_KEY='replace-with-your-key'
```

### Profile 1: Qwen3.6-27B-FP8, latency/no-MTP

```bash
/opt/apps/vllm-rocm/vllm/scripts/rocm/gfx1201/serve_qwen36_27b_fp8_low_latency.sh
```

Key parameters are TP2, Unified Attention, 0.88 memory utilization,
81920 maximum length, 8192 batched tokens, 16 sequences, AITER GDN prefill,
FP QuickReduce, fused activation quantization and fused AllReduce+RMS.
MTP is off unless `ENABLE_MTP=1` is explicitly supplied.

### Profile 2: Gemma-4-31B Dense-FP8, latency

```bash
/opt/apps/vllm-rocm/vllm/scripts/rocm/gfx1201/serve_gemma4_31b_fp8_low_latency.sh
```

Key parameters are TP2, Unified Attention, FP8 KV cache, 0.90 memory
utilization, 81920 maximum length, 8192 batched tokens, 16 sequences, the
six-shape AITER preshuffled FP8 dispatcher, and D256/D512 attention settings.
`GPU_MEMORY_UTILIZATION=0.95` may be used for KV capacity; it is not expected
to increase compute throughput.

For Qwen concurrency throughput, the retained alternative is:

```bash
/opt/apps/vllm-rocm/vllm/scripts/rocm/gfx1201/serve_qwen36_27b_fp8_throughput.sh
```

It keeps 8192 batched tokens and raises resident sequences to 32. The rejected
16384/32 combination is not the default.

## Reproducible benchmark commands

The benchmark runs its own context-matched warmup:

```bash
RESULT_DIR=/tmp/qwen-final \
  /opt/apps/vllm-rocm/vllm/scripts/rocm/gfx1201/benchmark_qwen36_27b_fp8.sh

RESULT_DIR=/tmp/gemma-final \
  /opt/apps/vllm-rocm/vllm/scripts/rocm/gfx1201/benchmark_gemma4_31b_fp8.sh
```

Use a new result directory and a freshly started server for each comparison
when prefix caching is enabled.

## Goal status

| Goal | Current status |
|---|---|
| 220 TFLOP/s/card main FP8 GEMM | Met by configured Gemma tuner aggregate; not met by Qwen block-FP8 |
| 4200 prefill token/s | Not met |
| no-MTP 40 token/s | Near target; 39.03 in the current four-point run and 40-class peak in prior retained runs |
| no stable regression over 3% | Passed for accepted exact-M and Gemma shape changes |

The next compute-only work should target a general blockscale kernel/layout
improvement shared by arbitrary 128x128 Dense-FP8 checkpoints. Re-tuning more
anchors alone is unlikely to close the Qwen 185–200 to 220 gap. After GPU1 is
restored to Gen4 x16, the end-to-end prefill matrix should be rerun before
attributing the remaining token/s gap to GDN or GEMM.
