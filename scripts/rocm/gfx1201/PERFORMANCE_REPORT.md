# R9700 TP2 FP8 implementation report

Date: 2026-07-20

> Historical experiment log. For the current reproducible baseline, raw
> artifact locations, patch boundary and final launch profiles, use
> `FINAL_VALIDATION_2026-07-26.md` and `PATCH_MANIFEST.md`. Older peak values
> without retained per-request JSON are not acceptance baselines.

## Scope and hardware

- vLLM: `releases/v0.25.1-gfx1201`, version
  `0.25.2.dev3+ge4748516a.d20260720`
- AITER: `releases/v0.1.16.post2-gfx1201`
- Triton: `0f380657dbf3ee86eb57558ff71df24f03b5d4e7`
- GPU: two Radeon AI PRO R9700 (`gfx1201`), direct PCIe 4.0 x16 slots
- User-measured simultaneous bidirectional P2P ceiling: 56 GB/s
- Model: Qwen3.6-27B-FP8, exact 128x128 block-FP8, TP2

The checkpoint, quantization metadata, API protocol, and model quality were
not changed.

## Accepted implementation

- Added gfx1201 block-FP8 Triton tuning entries for all five TP2 production
  shapes. The accepted configurations improve individual M=512/4608/8192
  cases by 3.9-9.1% with no numerical regression.
- Added a second-stage pipeline configuration for the production
  `M=8192,N=5120,K=3072` point.  Two independent ABBA runs improved that
  point by 5.86% and 5.08%; all random, finite-extreme and NaN/Inf checks
  matched the previous configuration.
- Retained the RDNA4 block-FP8 skinny kernel for decode and added reproducible
  batch-one/MTP debug selectors. Tested alternatives did not beat the
  production kernel by 3%, so the default is unchanged.
- Added gfx1201 GDN prefill configurations for `chunk_delta_h` and `chunk_o`.
  The AITER `opt_vk` prefill capability is deliberately limited to the exact
  Qwen TP2 tensor contract; it is not a global AITER GDN enablement.  Fresh
  prefill batches up to 2048 tokens use its null-initial-state specialization,
  avoiding a state gather/zero without changing output or final state.
- Fixed the CPU context-length mirror for a UBatch that starts in the middle of
  a request.  Without this correction the continuation could be mistaken for
  a fresh prefill and incorrectly select the null-state specialization.
- Removed the redundant GDN output-buffer clear only when the packed pure
  decode kernel provably writes the complete physical buffer, including exact
  zeros for graph-padding slots.  Mixed, speculative and partial writes retain
  the clear.
- Kept AITER Unified Attention as an operator-level capability. Generic AITER
  blockscale GEMM, GDN, and custom all-reduce are not globally enabled.
- Added a gfx1201-scoped AITER fused-collective capability.  Plain AITER
  Custom AR remains disabled; only graph-captured `token_num=1..8`
  AllReduce+RMSNorm patterns are selected.  The gfx12 implementation uses
  system-scope release/acquire synchronization so peer writes are visible
  across the direct PCIe link.
- Extended that fusion to the Qwen native per-group FP8 quantizer and BF16
  sparse-indexer output.  The compiler still emits native collectives for the
  `(9, 8192)` prefill range.  The compiled production backbone contains 33
  fused small-token subgraphs and zero fused large-token subgraphs.
- Made QuickReduce CUDA-Graph epochs replay-safe. The gfx1201 FP/BF16-cast
  dispatch window is 1-64 MiB; decode-size collectives remain on PyNCCL.
- Retained `fuse_norm_quant` and `fuse_act_quant` after graph verification.
- Added low-latency and throughput launch profiles, telemetry-aware benchmark
  runner, P2P/collective/GEMM/GDN microbenchmarks, and a 3% regression gate.
- Added a warning-only launch preflight for the validated 300 W/COMPUTE GPU
  configuration.  Runtime-suspended devices or unreadable sysfs files never
  block startup.

## Kernel measurements

| Kernel/path | Result | Decision |
|---|---:|---|
| Triton block-FP8 main shapes, row-major scales | 203.65 weighted, 219.84 peak TFLOP/s/card | production |
| AITER CK-Tile blockscale | 57.31 TFLOP/s/card | rejected |
| RDNA4 FP8 skinny, batch 1 | 560-624 GB/s | production |
| BF16 LM head, 124160x5120 | 2.003 ms, 634.6 GB/s | production default retained |
| QuickReduce graph, 1.02 MiB | 0.0606 ms, 17.1% faster than PyNCCL | QuickReduce |
| QuickReduce graph, 5 MiB | 0.2681 ms, 5.0% faster than PyNCCL | QuickReduce |
| QuickReduce graph, 20 MiB | 1.0118 ms, 7.5% faster than PyNCCL | QuickReduce |

The row-major block-FP8 figure above is the weighted result across the five
production TP2 shapes and M=512/4608/8192 after restoring both boards to
300 W/COMPUTE.  The per-M weighted results are 195.75, 205.53 and
203.12 TFLOP/s/card, respectively.  The 219.84 point is the first-run peak
for `M=8192,N=5120,K=3072`; its repeated long-hot result is
207.2-212.15 TFLOP/s/card.  The requested 220 TFLOP/s/card weighted target
therefore remains open.

Two follow-up compiler searches did not clear the regression gate.  The
previously untested `BM64,num_stages=2,waves_per_eu=1` cross-product reached
only 1.003-1.009x on the highest-weight gate projection and 1.014-1.029x on
the down projection.  GDN qkvz at M=8192 initially reached 1.0314x, but an
independent 61-group run reproduced only 1.0204-1.0223x, so it was rejected.
Replacing the Python K loop with
`tl.range(num_stages=2,disallow_acc_multi_buffer=...)` regressed gate, down
and the accepted output-projection control to 0.938-0.990x.  It doubled the
static WMMA count from 64 to 128 and raised VGPR use to 256.  All normal,
finite-extreme and NaN/Inf comparisons remained bit-exact, but no production
configuration was changed.

The machine had temporarily regressed to a 250 W power cap and
`BOOTUP_DEFAULT` profile.  Restoring 300 W/COMPUTE improved the same GPU0,
BF16-weight-scale production GEMMs as follows:

| M/N/K | 250 W | 300 W | Gain |
|---:|---:|---:|---:|
| 4608/17408/5120 | 185.902 | 199.108 TFLOP/s | 7.10% |
| 8192/17408/5120 | 185.537 | 197.479 TFLOP/s | 6.44% |
| 4608/8192/5120 | 186.491 | 199.154 TFLOP/s | 6.79% |
| 8192/8192/5120 | 186.729 | 199.719 TFLOP/s | 6.96% |

This is a required baseline restoration: it repaired the observed long-prefill
regression, but it must not be counted as a new software speedup over earlier
runs that already had the correct board configuration.

The fresh-prefill AITER null-state specialization produced bitwise-identical
outputs and final states.  Its paired kernel results were:

| Tokens | Materialized zero state | Null state | Speedup |
|---:|---:|---:|---:|
| 256 | 0.3088 ms | 0.2608 ms | 1.184x |
| 512 | 0.3097 ms | 0.2604 ms | 1.189x |
| 1024 | 0.3140 ms | 0.2647 ms | 1.187x |
| 2048 | 0.5040 ms | 0.4796 ms | 1.051x |
| 4096 | 1.0213 ms | 0.9956 ms | 1.026x, rejected |

The 4096-token point is below the 3% gate, so the production threshold is
2048.  No stable end-to-end TTFT gain was measurable from this change alone.

For packed pure decode, eliminating the provably redundant output clear saves
2.32-2.57 microseconds per GDN layer for physical token counts 1/4/8/16, or
about 0.11-0.12 ms across 48 GDN layers.  The measured no-MTP TPOT improvement
against the stable anchor was 0.49-0.56%.

The LM-head sweep covered five tile/unroll variants; their medians differed by
less than 0.1%. At 99.2% of the nominal 640 GB/s memory bandwidth, changing its
kernel geometry cannot provide a material lossless decode gain.

The dedicated TP2 graph benchmark for fused AllReduce+RMSNorm+group-FP8
quantization (`hidden=5120`, group size 128) measured:

| Tokens | AITER fused | PyNCCL + native RMS + quant | Speedup |
|---:|---:|---:|---:|
| 1 | 0.0164 ms | 0.0336 ms | 2.05x |
| 2 | 0.0162 ms | 0.0328 ms | 2.03x |
| 4 | 0.0187 ms | 0.0335 ms | 1.80x |
| 8 | 0.0239 ms | 0.0351 ms | 1.47x |
| 16 | 0.0368 ms | 0.0404 ms | 1.10x |

Random, high-dynamic-range, and zero-group inputs all passed repeated eager
and graph-replay checks.  Dequantized relative L2 error was 0.6-1.6%, the
residual was exact, and nonzero scale relative L2 error was 0.17-0.37%.

An additional gfx1201 system-fence prototype reduced the number of lanes
executing `threadfence_system` while retaining system-scope release/acquire
atomics and CTA barriers.  Twenty thousand changing-input graph replays per
card had zero-bit error.  At hidden size 5120 it changed plain AITER
AllReduce from 19.53/29.76/47.29 microseconds to 17.03/20.59/27.89
microseconds for M=1/4/8.  The fused AllReduce+RMSNorm+group-FP8 path changed
from 16.17/18.57/24.46 to 15.58/16.32/18.38 microseconds.

The production graph already fuses the main decode collectives, so those
large microbenchmark ratios do not translate into the same end-to-end gain.
The same-seed four-context A/B measured:

| Collective experiment | Prefill geometric mean | Decode geometric mean | Versus baseline |
|---|---:|---:|---:|
| Full-CTA fence, plain AITER off | 3580.42 token/s | 37.990 token/s | baseline |
| Signal-lane fence, plain AITER off | 3569.64 token/s | 38.127 token/s | -0.30% / +0.36% |
| Signal-lane fence, graph-only plain AITER | 3574.25 token/s | 38.162 token/s | -0.17% / +0.45% |

The plain path itself added only 0.09% decode geometrically.  Both features
remain default-off because they missed the 3% end-to-end gate.  The graph-only
prototype is nevertheless constrained to gfx1201, TP2, FP16/BF16, exact
measured M/hidden pairs and active graph capture; all other calls fall back
to PyNCCL.

The strict greedy post-processing experiment captured the entire BF16 LM
head, TP full-vocabulary AllGather, FP32 conversion and argmax.  Exact token
IDs were preserved for changing and zero inputs, but the complete path was
2.0608 ms eager versus 2.0611 ms under HIP Graph.  Although the collective
alone improved from 0.0543 to 0.0330 ms, graph replay did not improve the
bandwidth-bound LM head, so no production sampler change was made.

## End-to-end results

### Historical complete sweep

The following cold-prefix, no-MTP, output-length-256 sweep is retained as the
complete nine-point historical comparison.  It predates the final 300 W
restoration check below and must not be mixed with that four-point run:

| Context | Median TTFT | Derived prefill | Median TPOT | Decode rate |
|---:|---:|---:|---:|---:|
| 512 | 151.96 ms | 3369 token/s | 26.81 ms | 37.31 token/s |
| 4608 | 1255.43 ms | 3670 token/s | 27.09 ms | 36.92 token/s |
| 8704 | 2485.41 ms | 3502 token/s | 27.30 ms | 36.63 token/s |
| 12800 | 3686.68 ms | 3472 token/s | 27.54 ms | 36.30 token/s |
| 16896 | 5122.91 ms | 3298 token/s | 27.76 ms | 36.02 token/s |
| 20992 | 6541.63 ms | 3209 token/s | 27.97 ms | 35.75 token/s |
| 25088 | 8080.32 ms | 3105 token/s | 28.23 ms | 35.43 token/s |
| 29184 | 9628.23 ms | 3031 token/s | 28.44 ms | 35.16 token/s |
| 32768 | 11073.81 ms | 2959 token/s | 28.63 ms | 34.93 token/s |

Relative to the original no-MTP values in this report (28.06/28.57/29.93 ms),
decode improved 4.55-4.68%, with a 4.63% geometric-mean gain.  Adding group
quantization to the already accepted AR+RMS fusion contributed another 1.34%
geometric-mean decode gain.  Its prefill geometric mean changed by +0.13%, so
the large-token guard successfully prevented a prefill regression.  Across
the complete 512-32768 sweep, median TTFT remains about 4-5% ahead of the v0.25
baseline used during this work.  The final nine-point geometric means are
3283 prefill token/s and 36.04 decode token/s; peak prefill is 3670 token/s.
The requested 4200 token/s target was not reached.

### Current 300 W confirmation

The current low-latency configuration was rechecked with five cold-prefix
requests at each representative context, a new random seed for every context,
no MTP, concurrency one and output length 256:

| Context | Median TTFT | Derived prefill | Median TPOT | Decode rate |
|---:|---:|---:|---:|---:|
| 512 | 136.164 ms | 3760.17 token/s | 25.726 ms | 38.871 token/s |
| 4608 | 1182.851 ms | 3895.67 token/s | 25.996 ms | 38.468 token/s |
| 8704 | 2389.252 ms | 3642.98 token/s | 26.222 ms | 38.136 token/s |
| 32768 | 10725.359 ms | 3055.19 token/s | 27.532 ms | 36.321 token/s |

The four-point geometric means are 3573.31 prefill token/s and 37.936 decode
token/s.  Relative to the stable pre-regression anchor they change by +0.36%
and +0.41%, respectively.  Relative to the immediately preceding 250 W
three-point check, prefill recovered 2.58% geometrically; decode was neutral,
as expected for its memory-bandwidth-bound weight streaming.  Current measured
peaks are therefore 3895.67 prefill token/s and 38.871 no-MTP decode token/s.

MTP3 results depend strongly on acceptance rate:

| Context/case | TPOT | Effective rate | Acceptance |
|---|---:|---:|---:|
| 512 | 12.25 ms | 81.6 token/s | 63.35% |
| 4608 | 12.44 ms | 80.4 token/s | 62.55% |
| 8704 | 12.01 ms | 83.3 token/s | 66.90% |
| 12800 | 10.35 ms | 96.6 token/s | 83.84% |
| 16896 | 10.50 ms | 95.2 token/s | 83.06% |
| 20992 | 10.32 ms | 96.9 token/s | 85.42% |
| 25088 | 12.00 ms | 83.3 token/s | 69.56% |
| 29184 | 12.03 ms | 83.1 token/s | 70.38% |
| 32768 | 13.12 ms | 76.2 token/s | 62.19% |

The complete sweep has an 85.99 token/s effective-rate geometric mean and an
acceptance-rate range of 62.19-85.42%.

Because speculative TPOT moves with acceptance, the group-quant fusion was
also compared using mean verification-step interval against the preceding
AR+RMS-only build.  It changed 35.63/36.21/37.70 ms to
35.34/35.94/37.43 ms, a consistent 0.72-0.83% improvement and a 0.77%
geometric-mean gain.  Raw TPOT geometric mean was effectively neutral
(-0.45%) because the generated trajectories had different acceptance rates.

Concurrency results for 512 input and 256 output tokens:

| Profile | Concurrency | Output throughput | Total throughput | p95 TPOT |
|---|---:|---:|---:|---:|
| low latency 8192/16 | 4 | 116.13 token/s | 348.38 token/s | 33.79 ms |
| low latency 8192/16 | 8 | 184.31 token/s | 552.94 token/s | 41.50 ms |
| low latency 8192/16 | 16 | 295.05 token/s | 885.15 token/s | 42.67 ms |
| throughput 8192/32 | 16 | 334.85 token/s | 1004.55 token/s | 41.10 ms |
| throughput 8192/32 | 32 | 505.17 token/s | 1515.51 token/s | 54.38 ms |

The 16384/32 profile regressed output throughput by 3-12%, so it was rejected.

## Decode profile

The final no-MTP diagnostic used one deterministic 512-token request and
called `/start_profile` only after the first generated token.  Both TP workers
recorded exactly 64 decode annotations and zero prefill annotations.  The
server-side `max_iterations=64` cap bounded the trace, and `/stop_profile`
flushed both compressed traces and both `self_cuda_time_total` tables.

ROCm/Kineto emitted 64 `hipGraphLaunch` calls per worker but expanded graph
child kernels for only the final launch correlation: 867 `Dispatch Task`
events spanning 25.578 ms.  The eager LM-head/sampling tail makes the complete
sampled decode-step span 27.694-27.695 ms.  Earlier analysis that assigned the
single expanded child set across all 64 launches and inferred about 28 ms of
inter-graph GPU idle was invalid and has been removed.  The profiler tables
likewise contain one expanded replay plus repeated visible non-graph and
boundary work; their aggregate CUDA time must not be divided by 64.

The corrected single-step attribution is:

| Component | Time/rank | Kernel-time share | Sampled-step-span share |
|---|---:|---:|---:|
| RDNA4 block-FP8 skinny GEMV (`wvSplitKQ_hf_sml_`) | 19.639-19.653 ms | 81.10-81.24% | 70.91-70.96% |
| BF16 LM head (`wvSplitK_hf_sml_`) | 2.008-2.009 ms | 8.30% | 7.25-7.26% |
| TP communication | 1.409-1.442 ms | 5.83-5.95% | 5.09-5.21% |
| GDN recurrent and convolution | 0.400-0.402 ms | 1.65-1.66% | 1.44-1.45% |
| Attention and KV-cache work | 0.182-0.183 ms | 0.75% | 0.66% |
| Norm, activation and quantization | 0.173-0.179 ms | 0.71-0.74% | 0.62-0.65% |
| Other BF16 GEMV | 0.140-0.144 ms | 0.58-0.59% | 0.50-0.52% |

Mapping the fixed 256-call layer order to the five Qwen TP2 projections gives
an inferred effective bandwidth of 598.7-624.3 GB/s for the skinny FP8 shapes,
or 93.6-97.5% of the nominal 640 GB/s.  The graph contains 128 AITER fused
AllReduce kernels totaling about 1.38 ms; their 8.14-microsecond median and
17.24-microsecond p95 imply that eliminating the measured long tail could save
at most about 0.34 ms/token before other bottlenecks become dominant.

Kernel-duration sum is 24.190-24.216 ms per rank.  Within this one actually
expanded sampled step, the union of device events is 24.195-24.221 ms and the
uncovered dispatch gaps total 3.473-3.500 ms.  There are 875 gaps with a
3.921-microsecond median.  This is an intra-step/intra-replay device dispatch
measurement, not an inter-replay idle estimate, and profiler instrumentation
can enlarge it.

The host-side steady `hipGraphLaunch` cadence is directly observable:
28.101 ms on rank 0 and 28.127 ms on rank 1 at the median.  Main-worker
`hipEventSynchronize` blocking is 23.767 and 24.334 ms; the remaining cadence
is 4.221 and 3.776 ms.  The graph-launch API itself takes 0.480 and 0.457 ms at
the median.  The long synchronization begins only 50-58 microseconds after
the CPU execute annotation and ends about 385-517 microseconds before the next
annotation.  These waits describe the CPU critical path waiting on device
work; they are neither CPU compute overhead nor proof that the GPU is idle.
The per-step, 4-byte DtoD completion marker on GPU stream 7 independently has
an approximately 28.13 ms median cadence (about 35.6 token/s under profiling),
which confirms the launch cadence without claiming that the interval is idle.
These profiled cadences must not replace the unprofiled 38-39 token/s
performance baseline.

The actionable decode order from this trace is therefore:

1. Keep skinny FP8 shape work limited to cases below 90% memory-bandwidth
   utilization; it already dominates the step and is fundamentally
   weight-streaming bound.
2. Reduce graph node/dispatch count through additional lossless fusion.  The
   sampled replay has 876 device events and about 3.5 ms of cumulative
   between-event gaps, so residual/norm/quant and producer-consumer fusion is
   a more plausible route than another attention tile sweep.
3. Reduce the 129 communication kernels/synchronization points per sampled
   step.  Their 1.41-1.44 ms cost is larger than all GDN and Attention kernels
   combined; the objective is fewer collectives or deeper overlap, not the
   rejected global backend switches.
4. Treat the 2.01 ms BF16 LM head as a bandwidth ceiling.  A vocabulary-shard
   fast sampler is worth revisiting only if full logits/logprobs API semantics
   retain the current fallback; HIP Graph capture alone already measured
   neutral.
5. Deprioritize standalone GDN and Attention decode tuning: together they are
   only about 2.4% of sampled kernel time.

The reproducible launcher, streaming capture client and corrected offline
analyzer are documented in `README.md`.  A device-side timeline for every
graph replay requires rocprof; this torch-profiler workflow intentionally
refuses to fabricate that missing data.

## Validation

- 64 focused kernel/unit tests passed, one skipped.
- Two independent two-GPU QuickReduce correctness tests passed (FP and BF16
  cast modes).
- QuickReduce graph replay passed repeated correctness checks at 1.02, 5, and
  20 MiB.
- BF16 LM-head reference comparison passed for every candidate.
- Fused AR+RMS+group-FP8 quantization passed random, dynamic-range, and zero
  group correctness tests for token counts 1/2/4/8/16 in eager and graph mode.
- The two-GPU compiler test passed under the actual gfx1201 production policy:
  fused-only AITER capability, eight tokens, native group quantization, and a
  3% relative-L2 bound.
- Compiled-artifact audit found 33 fused `(1, 8)` backbone subgraphs, no fused
  `(9, 8192)` subgraphs, and no unintended fusion in the MTP draft head.
- `git diff --check` and Python bytecode checks passed.
- This iteration's affected CPU/GPU suites added 63 passing tests: 23 attention
  split tests, 27 GDN CPU tests and 13 packed recurrent GPU tests.  They include
  middle-request UBatch continuation, null-state fallback, full physical-output
  writes and exact-zero graph padding.
- The performance preflight fixture covers correct 300 W/COMPUTE settings,
  250 W/default-profile warnings, unreadable/runtime-suspended sysfs, and no
  visible devices.  It is warning-only in every case.
- The gfx1201 graph-only plain-AllReduce dispatch suite has 43 passing tests,
  including the exact measured-shape allow-list, eager/TP4/dtype fallbacks,
  default-off behavior, gfx1200 exclusion and standalone graph-lifecycle
  handling.  AITER's architecture preprocessor suite adds eight passing
  cases, and changing-input two-card stress completed 20,000 graph replays per
  card without an error.
- Strict greedy LM-head graph validation preserved token IDs exactly across
  both TP ranks, original/zero/dynamically changed inputs and 64 repeated graph
  replays.
- AITER and vLLM were installed with their official `setup.py develop` flows
  for `gfx1201`; the Triton source checkout is at the required commit.

## Remaining limits

The main Dense-FP8 GEMM target is now met on the 12 tuned Gemma TP2 cases: the
arithmetic mean is 228.93 TFLOP/s/card (geometric mean 228.77), with a
205.74-238.84 TFLOP/s range. Every M=4608 and M=8192 case exceeds 224
TFLOP/s/card; the remaining sub-220 point is the smallest M=512 narrow-output
case. The 4200 token/s end-to-end prefill target remains open. Qwen now reaches
a 40 token/s reported decode peak and 39.17 token/s from median TPOT. The
measured decode kernels consume 87-99% of nominal memory bandwidth, so the
remaining sustained decode opportunity is concentrated in TP synchronization
and launch/data-flow overhead rather than another large skinny GEMV geometry
gain.

Column-major activation scales were also tested without changing any values.
When the required transpose-copy materialization was included, M=512 improved
by only 0.53%, M=8192 by 0.25%, and the combined weighted gain was 0.27%; the
worst production shape regressed by 3.41%.  Materialization itself cost
10.9-18.9 microseconds.  The debug implementation remains default-off and is
not present in either launcher.

## 2026-07-22 Dense-FP8 stage closure

All numbers below use two directly attached PCIe 4.0 x16 R9700 cards,
`ROCM_AITER_UNIFIED_ATTN`, five cold-prefix requests, 256 output tokens and
concurrency one. Prefill is input tokens divided by median TTFT; sustained
decode is the reciprocal of median TPOT. The benchmark's one-second-window
peak is shown separately.

| Model / context | Prefill token/s | Sustained decode token/s | Reported peak decode |
|---|---:|---:|---:|
| Qwen3.6-27B-FP8 / 512 | 3772.71 | 39.17 | 40 |
| Qwen3.6-27B-FP8 / 4608 | 3932.07 | 38.66 | 39 |
| Qwen3.6-27B-FP8 / 8704 | 3739.25 | 38.45 | 39 |
| Qwen3.6-27B-FP8 / 32768 | 3102.12 | 36.60 | 37 |
| Gemma-4-31B FP8 / 512 | 3509.90 | 30.99 | 32 |
| Gemma-4-31B FP8 / 4608 | 3245.50 | 29.44 | 30 |

Qwen therefore clears the requested 3800 prefill and 38.5 decode stage gates;
Gemma clears the requested 3000 prefill gate and reaches the requested 32
token/s reported peak. Gemma's generic channel-wise large-M fallback now
passes 8704 and 32768-token requests without the former FP32-intermediate OOM.
The direct hipBLASLt row/column-scale path removes multiple MxN FP32
temporaries, and in-place scaling remains the faster fallback for smaller
matrices. The final Gemma decode dispatcher is shape-based, not model-based,
and all four production shapes passed exact-reference checks.
