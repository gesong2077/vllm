# gfx1201 startup and MTP recovery

Date: 2026-07-27

## Power-policy preflight

The launch preflight is read-only and now treats the board power cap and power
profile as an operator policy rather than a performance invariant.

- The default launch path does not read `power1_cap` or
  `pp_power_profile_mode`.
- It does not warn when a deliberate thermal-stability power limit differs
  from 300 W/COMPUTE.
- It never writes a power cap or profile and never invokes the configuration
  helper.
- PCIe width remains a strict launch check because a confirmed x8 link changes
  the TP2 benchmark contract.
- `R9700_CHECK_POWER_POLICY=1` is retained only as an explicit diagnostic.

The live strict preflight after the change prints only:

```text
[gfx1201 preflight] card1: PCIe x16
[gfx1201 preflight] card2: PCIe x16
```

## MTP regression diagnosis

The launcher previously left all MTP-specific kernel selectors in the
caller's environment. A stale debug export could therefore silently:

- disable the gfx1201 FP8 local LM head and scan the 1.27-GiB/rank BF16 head
  for every draft token;
- disable BF16 candidate refinement;
- select an experimental M=3/4 skinny kernel.

When `ENABLE_MTP=1`, the validated launcher now pins:

```text
VLLM_ROCM_MTP_FP8_LM_HEAD=1
VLLM_ROCM_MTP_FP8_LM_HEAD_REFINE=1
VLLM_ROCM_MTP_FP8_LM_HEAD_TOPK=1
VLLM_ROCM_GFX1201_FP8_SKINNY_MTP_CONFIG=production
VLLM_ROCM_GFX1201_FP8_SKINNY_SCALE_DEDUP=0
```

`GFX1201_ALLOW_UNVALIDATED_ENV_OVERRIDES=1` remains the explicit escape hatch
for controlled A/B work.

## Same-seed A/B

All end-to-end rows below use context 512, five sequential requests, output
length 256, greedy sampling, seed `2026072801`, TP2 and
`ROCM_AITER_UNIFIED_ATTN`.

| Path | Median decode | Full-request peak | Acceptance | Acceptance length | Verification interval |
|---|---:|---:|---:|---:|---:|
| Pinned production FP8+refine | 84.61 token/s | **111.84 token/s** | 72.89% | 3.19 | 35.05 ms |
| Exact BF16 local head | 76.38 token/s | 103.19 token/s | 69.31% | 3.08 | 37.99 ms |
| Experimental `p16_y2_u2` MTP skinny | 83.44 token/s | 94.13 token/s | 65.89% | 2.98 | 34.73 ms |

The exact BF16 head did not improve acceptance and increased the verification
interval by about 8.4%, so it is not a recovery path. The experimental skinny
configuration reduced the kernel interval by less than 1%, changed generated
trajectories, and did not improve effective decode; production remains
selected.

MTP output arrives in bursts after each verification step. Median TPOT is an
acceptance-weighted aggregate, not the peak of an individual sustained
request. In the pinned production run the five individual 256-token request
rates include 110+ token/s cases, while lower-acceptance random prompts pull
the median down to 84.61 token/s. The benchmark summary now reports both
values plus acceptance and verification timing so acceptance variance cannot
be mistaken for a kernel regression.

## Raw artifacts

- Pinned production:
  `/tmp/gfx1201-mtp-pinned-production-20260727`
- FP8 production baseline before launcher pinning:
  `/tmp/gfx1201-mtp-fp8-local-argmax-baseline-20260727`
- Exact BF16 local-head A/B:
  `/tmp/gfx1201-mtp-bf16-local-argmax-20260727`
- Experimental skinny end-to-end A/B:
  `/tmp/gfx1201-mtp-skinny-p16-y2-u2-e2e-20260727`
- Skinny microbenchmark and correctness artifacts:
  `/tmp/gfx1201-mtp-skinny-*-20260727.json`

## Final launch

```bash
export VLLM_API_KEY='replace-with-your-key'
ENABLE_MTP=1 \
  scripts/rocm/gfx1201/serve_qwen36_27b_fp8_low_latency.sh
```

Startup identifies the selected MTP path with:

```text
[gfx1201 profile] mtp_head=fp8-refine mtp_skinny=production drafts=3
```
