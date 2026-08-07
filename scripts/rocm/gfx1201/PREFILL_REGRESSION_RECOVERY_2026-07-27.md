# R9700 gfx1201 prefill regression recovery — 2026-07-27

## Outcome

The 2800 token/s-class Qwen prefill regression is no longer reproducible after
GPU1 was restored from PCIe x8 to x16. No compute-kernel rollback was required.
With the current low-latency launcher, the recovered cold-prefix sweep reaches
3873.38 token/s and has a nine-context geometric mean of 3431.33 token/s.

The result isolates the dominant regression to the reduced TP interconnect
width. This agrees with the x8 trace, where tensor-parallel collective kernels
accounted for about 43% of prefill GPU kernel time. Restoring x16 improves the
four directly comparable contexts by 20.68% to 30.79%, with a 25.79%
geometric-mean gain.

## Measurement contract

- Model: `/mnt/models/Qwen3.6-27B-FP8`
- Launcher: `serve_qwen36_27b_fp8_low_latency.sh`
- Attention: `ROCM_AITER_UNIFIED_ATTN`
- Tensor parallelism: 2
- MTP: disabled
- Power policy: 300 W, COMPUTE, automatic DPM
- PCIe negotiated width: x16 on both R9700 cards
- Contexts: 512 through 32768 in 4096-token steps
- Requests: five cold-prefix requests per context
- Output: 256 tokens
- Concurrency: one
- Run seed: `2026072711`
- Warmup: context-matched, with seeds disjoint from scored requests

Raw request JSON, telemetry, manifest, and machine-readable summary:
`/tmp/gfx1201-gen4x16-qwen-full-seed11-20260727`

## Recovered full sweep

| Context | Median TTFT (ms) | Prefill token/s | Median TPOT (ms) | Decode token/s |
|---:|---:|---:|---:|---:|
| 512 | 139.627 | 3666.90 | 25.719 | 38.88 |
| 4608 | 1189.659 | 3873.38 | 25.936 | 38.56 |
| 8704 | 2371.863 | 3669.69 | 26.180 | 38.20 |
| 12800 | 3548.078 | 3607.59 | 26.359 | 37.94 |
| 16896 | 4919.011 | 3434.84 | 26.633 | 37.55 |
| 20992 | 6344.485 | 3308.70 | 26.853 | 37.24 |
| 25088 | 7808.243 | 3213.01 | 27.087 | 36.92 |
| 29184 | 9289.014 | 3141.78 | 27.299 | 36.63 |
| 32768 | 10719.532 | 3056.85 | 27.504 | 36.36 |
| Geometric mean | — | 3431.33 | — | 37.58 |

No JIT warning occurred during the scored phase. The warmup and scored random
seeds were disjoint, so prefix caching did not convert scored cold prefill into
cache-hit measurements.

## Direct regression comparison

| Context | PCIe x8 prefill | Restored x16 prefill | Gain |
|---:|---:|---:|---:|
| 512 | 2917.14 | 3666.90 | +25.70% |
| 4608 | 2961.54 | 3873.38 | +30.79% |
| 8704 | 2907.62 | 3669.69 | +26.21% |
| 32768 | 2533.04 | 3056.85 | +20.68% |
| Four-point geometric mean | 2824.32 | 3552.82 | +25.79% |

Against the retained 2026-07-22 x16 stage-closure values, the same four
contexts are lower by 2.80%, 1.49%, 1.86%, and 1.46%, respectively. All remain
inside the project's 3% stable-regression gate; the prior 3800+ operating
range is therefore recovered.

## Preventive fixes

1. The production launch preflight verifies `current_link_width` for both
   R9700 cards. In launcher strict mode, a confirmed x8 link blocks startup and
   prints targeted card-seating/slot/BIOS guidance. Power-cap/profile checks
   are opt-in so deliberate thermal-stability limits are not warned about or
   changed. Missing or runtime-suspended link data remains warning-only.
2. Benchmark warmup seeds are now derived from each run and offset from scored
   seeds. Repeated testing against the same live prefix cache therefore still
   executes real warmup work.
3. The preflight shell fixture covers good x16, confirmed x8, bad power/profile,
   and unreadable sysfs cases.

## Validation

- `tests/rocm/test_gfx1201_performance_preflight.sh`: passed
- `bash -n` on all gfx1201 shell scripts and the preflight test: passed
- `git diff --check` for the gfx1201 scripts/tests: passed
- Strict live preflight: both cards reported 300 W, COMPUTE, PCIe x16
