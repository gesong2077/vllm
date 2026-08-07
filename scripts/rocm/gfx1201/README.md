# R9700 gfx1201 Qwen3.6 FP8 profiles

The current authoritative patch boundary and measured results are:

- [PATCH_MANIFEST.md](PATCH_MANIFEST.md)
- [FINAL_VALIDATION_2026-07-26.md](FINAL_VALIDATION_2026-07-26.md)
- [PREFILL_REGRESSION_RECOVERY_2026-07-27.md](PREFILL_REGRESSION_RECOVERY_2026-07-27.md)

The historical `PERFORMANCE_REPORT.md` is retained for experiment history, but
figures without raw request JSON are not the current acceptance baseline.

These profiles target two Radeon AI PRO R9700 cards connected directly to
PCIe 4.0 x16 motherboard slots. They preserve the model's 128x128 block-FP8
format and OpenAI API behavior.

## Bring-up

Apply the compute power profile once after boot (root is required):

```bash
sudo scripts/rocm/gfx1201/configure_r9700_performance.sh
```

Both launch profiles run a read-only preflight immediately before starting
vLLM. By default it checks only that both R9700 cards negotiated at least PCIe
x16. It does not read, warn about, or change the power cap or power profile;
lower caps are a valid way to avoid thermal throttling. Set
`R9700_CHECK_POWER_POLICY=1` only for an explicit 300 W/COMPUTE diagnostic.
The validated launchers use strict mode for confirmed PCIe-width mismatches.
Running `check_r9700_performance.sh` directly remains warning-only. An idle,
runtime-suspended GPU can make sysfs return `EBUSY`; in that case the link is
reported as *unverified* and startup continues. TransferBench remains the
authoritative bandwidth check; the preflight catches obvious width regressions
such as x8. Set
`R9700_PERFORMANCE_PREFLIGHT=0` only when this launch-time diagnostic is not
wanted.

Start the latency profile:

```bash
export VLLM_API_KEY='your-key'
scripts/rocm/gfx1201/serve_qwen36_27b_fp8_low_latency.sh
```

The benchmark clients perform context-matched warmup by default so runtime
Triton and Unified Attention JIT is excluded from scored samples. Set
`RUN_WARMUP=0` only for an intentional cold-start measurement. Warmup seeds
are derived from each run and kept disjoint from scored seeds, preventing a
repeated benchmark on a live prefix-cache-enabled server from skipping the
warmup work.

Set `ENABLE_MTP=1` to enable MTP3. The non-MTP path remains the default so a
profile change cannot silently change generation behavior. The MTP profile
also pins the validated gfx1201 FP8 local LM head, exact BF16 candidate
refinement, and production M=3/4 skinny dispatcher. This prevents stale debug
exports from silently selecting the bandwidth-heavy BF16 head or a rejected
kernel. Set `GFX1201_ALLOW_UNVALIDATED_ENV_OVERRIDES=1` only for an intentional
A/B run.

Start the Gemma-4 31B Dense-FP8 latency profile with the same Unified
Attention baseline:

```bash
export VLLM_API_KEY='your-key'
scripts/rocm/gfx1201/serve_gemma4_31b_fp8_low_latency.sh
```

Gemma defaults to the generic `auto` preshuffled-FP8 skinny dispatcher. It
selects kernels and resident workgroups by `(N,K)` rather than model name, so
another Dense-FP8 checkpoint with the same projections inherits the tuning.
Its 0.90 memory-utilization default and expandable allocator leave enough
contiguous workspace for the 8192-token channel-wise FP8 prefill path while
still providing 3.3x KV-cache capacity at the configured 81920-token limit.

After the health endpoint is ready, compile the runtime-only batch and MTP
Triton keys before admitting traffic:

```bash
export VLLM_API_KEY='your-key'
scripts/rocm/gfx1201/warmup_qwen36_27b_fp8.sh
```

Start the throughput profile:

```bash
export VLLM_API_KEY='your-key'
scripts/rocm/gfx1201/serve_qwen36_27b_fp8_throughput.sh
```

Its validated defaults are 8192 batched tokens and 32 sequences. On the test
system, 16384/32 reduced output throughput by 3-12%, while 8192/32 improved
the concurrency-16 output rate by 13.5% and reached 505 token/s at concurrency
32. Override `MAX_BATCHED_TOKENS` and `MAX_NUM_SEQS` to reproduce the sweep.

## Reproducible benchmark

The benchmark summary reports both median TPOT throughput and the fastest
full 256-token request. For MTP it also records acceptance rate, mean
acceptance length, and median verification-step interval. MTP rate must be
interpreted together with acceptance: two requests using the same kernels can
have different effective token/s when their generated trajectories accept a
different number of draft tokens.

```bash
export VLLM_API_KEY='your-key'
RESULT_DIR=/tmp/r9700-results \
  scripts/rocm/gfx1201/benchmark_qwen36_27b_fp8.sh
```

The runner records five raw requests at every 4096-token step from 512 through
32768, with a distinct seed at each length. Distinct seeds are important:
reusing a seed makes a longer random prompt share a prefix with an earlier
short prompt and measures prefix-cache hits instead of cold prefill.

Compare a candidate against a saved baseline and enforce the 3% per-context
regression limit:

```bash
scripts/rocm/gfx1201/compare_benchmark_results.py \
  /tmp/r9700-baseline /tmp/r9700-candidate
```

## Decode-only torch profile

The profiling wrapper reuses the low-latency launcher but adds a worker-only
torch profiler with a hard 64-engine-iteration limit. It forces no-MTP for a
one-token-per-step trace and does not change either production launcher's
defaults. Start it in the first terminal with a new, empty output directory:

```bash
export VLLM_API_KEY='your-key'
export PROFILE_DIR=/tmp/r9700-decode-profile-baseline
scripts/rocm/gfx1201/serve_qwen36_27b_fp8_decode_profile.sh
```

After `/health` is ready, run the capture client in a second terminal with the
same `PROFILE_DIR`:

```bash
export VLLM_API_KEY='your-key'
export PROFILE_DIR=/tmp/r9700-decode-profile-baseline
scripts/rocm/gfx1201/capture_qwen36_27b_fp8_decode_profile.py
```

The client submits one deterministic 512-token streaming completion and waits
for its first generated token before calling `/start_profile`. The prefill and
first sample are therefore outside the trace. The request has 16 guard tokens
after the 64 profiled decode steps so the server-side `max_iterations=64` cap
can stop recording even if SSE delivery is buffered. `/stop_profile` is always
called afterward to flush the traces. Keep `PROFILE_STEPS` on the server equal
to `--profile-steps` on the client when overriding 64.

Each TP rank writes a compressed `*.pt.trace.json.gz` trace and a
`profiler_out_<rank>.txt` table sorted by `self_cuda_time_total` (the PyTorch
field name is retained on ROCm). `capture_metadata.json` records the exact
prompt length and endpoint timing without storing the API key. Summarize the
single expanded replay's kernel classes and dispatch gaps, plus graph-launch
cadence, GPU-visible completion-marker cadence, and main-worker CPU
synchronization time, with:

```bash
scripts/rocm/gfx1201/analyze_decode_torch_trace.py \
  /tmp/r9700-decode-profile-baseline
```

The analyzer also counts vLLM iteration annotations. A valid decode-only run
has `contains_prefill=0`. ROCm/Kineto currently expands child kernels for only
one of the 64 HIP Graph replays; the analyzer labels this explicitly and does
not infer inter-replay GPU idle from the other launch timestamps. Use rocprof
when every replay's device-side timeline is required.

## Backend policy

- AITER Unified Attention is enabled as an operator capability.
- Plain AITER Custom AR is disabled.  A separate gfx1201 capability enables
  only graph-captured AllReduce+RMSNorm fusions for token counts 1-8.  This
  includes Qwen's per-group FP8 quantization and BF16 sparse-indexer output;
  larger prefill graphs retain QuickReduce/PyNCCL collectives.
- `VLLM_ROCM_GFX1201_AITER_PLAIN_AR=1` is a debug-only TP2 HIP-Graph
  experiment with an exact measured shape allow-list.  Its end-to-end decode
  gain was only 0.09% on top of the signal-lane fence experiment, so it is not
  set by either launcher.  The AITER signal-lane fence build switch is also
  default-off; see `PERFORMANCE_REPORT.md` for its correctness and A/B data.
- The tuned Triton block-FP8 GEMM remains the prefill backend. The current
  gfx1201 AITER CK-Tile blockscale implementation is not automatically selected.
- The RDNA4 skinny block-FP8 kernel remains the decode backend for measured
  Qwen TP2 shapes.
- Dense per-token/per-channel FP8 decode uses the `auto` preshuffled kernel
  table for the validated Gemma projection shapes and falls back to the
  existing `p16_y8_u1` schedule for unknown shapes. Ordinary row-major
  channel-wise weights retain an independent `p16_y2_u2` selector.
- QuickReduce is limited to its measured 1-64 MiB medium-message window on
  gfx1201. Decode-sized collectives use PyNCCL because per-layer QuickReduce
  rendezvous amplifies TP rank arrival skew even though an isolated
  QuickReduce launch is faster.
- `VLLM_ROCM_GFX1201_FP8_SKINNY_CONFIG` and
  `VLLM_ROCM_GFX1201_FP8_SKINNY_MTP_CONFIG` are debug-only tuning overrides;
  their production defaults retain the validated kernels.
- `VLLM_ROCM_GFX1201_BF16_LM_HEAD_CONFIG` exposes the measured BF16 vocabulary
  projection candidates. They all reached about 635 GB/s, so the original
  `p16_y2_u2` remains the production default.
- `VLLM_ROCM_GFX1201_BLOCK_FP8_COLMAJOR_A_SCALE` is a rejected diagnostic,
  not a production optimization.  Including the required scale-layout copy
  produced only +0.27% weighted and regressed one production shape by 3.41%.

Reproduce the fused collective/quant microbenchmark with:

```bash
torchrun --standalone --nproc-per-node=2 \
  benchmarks/kernels/benchmark_rdna4_aiter_fused_ar_rms_group_quant.py \
  --cuda-graph --correctness-iterations 50 --iterations 500 \
  --json-output /tmp/r9700-ar-rms-group-quant-graph.json
```

The implementation and acceptance results are recorded in
`PERFORMANCE_REPORT.md`. The latest power-policy and MTP launcher recovery,
including same-seed raw artifact locations, is recorded in
`MTP_STARTUP_RECOVERY_2026-07-27.md`.
