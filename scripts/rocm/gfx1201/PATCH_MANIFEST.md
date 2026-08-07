# gfx1201 patch manifest

This manifest is the consolidation boundary for the R9700 worktree. It
separates production paths from measurement prototypes so the changes can be
rebased or rolled back by feature instead of treating the dirty worktree as
one indivisible patch.

## Source and build baseline

| Component | Source baseline | Runtime |
|---|---|---|
| vLLM | `e4748516a4cd804a23ef7b51e09a3e1e774feaa8` on `releases/v0.25.1-gfx1201` | `0.25.2.dev3+ge4748516a.d20260722` |
| AITER | `7b597efbabc2e26dafcbb62f2905c078324ee3ea` on `releases/v0.1.16.post2-gfx1201` | source/develop under `/opt/apps/vllm-rocm/aiter` |
| Triton | `0f380657dbf3ee86eb57558ff71df24f03b5d4e7` | import and metadata both `3.6.0` |
| Python environment | `/opt/apps/vllm-rocm/vllm-v0.25.1-source-env` | Python 3.12, PyTorch `2.11.0+rocm7.2` |

The final official build commands are:

```bash
cd /opt/apps/vllm-rocm/triton
PATH=/opt/apps/vllm-rocm/vllm-v0.25.1-source-env/bin:$PATH \
  /opt/apps/vllm-rocm/vllm-v0.25.1-source-env/bin/python setup.py install

cd /opt/apps/vllm-rocm/aiter
git submodule sync
git submodule update --init --recursive
/opt/apps/vllm-rocm/vllm-v0.25.1-source-env/bin/python setup.py develop

cd /opt/apps/vllm-rocm/vllm
PYTORCH_ROCM_ARCH=gfx1201 \
  /opt/apps/vllm-rocm/vllm-v0.25.1-source-env/bin/python setup.py develop
```

The vLLM repository is intentionally not installed with `pip install .`.
Triton's setup script requires the virtual environment's `ninja` to be on
`PATH`; omitting that path makes `CMAKE_MAKE_PROGRAM` resolve to `None`.

## Accepted production groups

### 1. Shape-based FP8 dispatch

- `vllm/_aiter_ops.py` implements operator/shape capability checks. No model
  name is used as the correctness contract.
- Qwen block-FP8 continues to use the in-tree Triton kernel for prefill and the
  gfx1201 skinny path for decode.
- Gemma dynamic per-token/per-channel FP8 uses AITER preshuffled GEMM only for
  validated shapes and M ranges. M `1..8` uses the skinny path, M `9..255`
  retains the Triton fallback, and M `>=256` may use configured AITER CK
  kernels.
- Gemma full-attention projections `(N=10240,K=5376)` and
  `(N=5376,K=8192)` are included. They are operator shapes, not a
  Gemma-specific global enable switch.
- Unknown shapes and unsupported layouts always retain the existing fallback.

Primary files:

- `vllm/_aiter_ops.py`
- `vllm/model_executor/layers/quantization/compressed_tensors/gfx1201_preshuffled_fp8.py`
- `vllm/model_executor/kernels/linear/scaled_mm/{aiter,rocm,triton,pytorch}.py`
- `aiter/aiter/configs/a8w8_bpreshuffle_tuned_gemm.csv`

### 2. Qwen block-FP8 tuning and selection

- Five TP2 shapes have R9700 configuration maps under
  `vllm/model_executor/layers/quantization/utils/configs`.
- Selection metadata is removed before a Triton launch.
- Sharp or trace-derived anchors can be marked `_vllm_exact_m_only`; they do
  not change adjacent dynamic M values.
- The logical 4608-token aligned-cache request produces physical M=4160 and
  M=448. Three M=4160 entries passed the repeated 3% microbenchmark gate.

Primary files:

- `vllm/model_executor/layers/quantization/utils/fp8_utils.py`
- `benchmarks/kernels/benchmark_w8a8_block_fp8.py`
- the five `AMD_Radeon_R9700` block-FP8 JSON maps

### 3. Unified Attention and GDN

- Both final model profiles select `ROCM_AITER_UNIFIED_ATTN`.
- gfx1201 AITER changes remain per operator. The architecture is not advertised
  as globally compatible with every AITER implementation.
- Qwen AITER GDN prefill is limited to its exact TP2 tensor/dtype contract.
- Gemma D256 and D512 Unified Attention settings remain independent and retain
  resource guards.

Primary files:

- `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`
- `vllm/model_executor/layers/fla/ops/*`
- `aiter/aiter/ops/triton/attention/unified_attention.py`
- `aiter/aiter/ops/triton/_triton_kernels/gated_delta_rule/*`

### 4. Decode and fusion

- gfx1201 skinny FP8 kernels are used only for validated small-M contracts.
- residual/RMS/quant and AITER AllReduce+RMS fusions are guarded by
  architecture, dtype, shape, graph state and token count.
- Plain collectives are not globally switched to AITER Custom AllReduce.
- Full-logits/logprobs behavior remains available; no vocabulary-sharded API
  shortcut is enabled.

Primary files:

- `csrc/rocm/skinny_gemms.cu`
- `vllm/compilation/passes/fusion/*`
- `vllm/distributed/device_communicators/*`
- `aiter/csrc/include/custom_all_reduce*`

### 5. Reproducible launch and measurement

- Validated launchers use the exact virtual-environment executable, force
  Unified Attention, and run a strict PCIe-x16 preflight. Power-cap/profile
  checks are opt-in so deliberate thermal-stability limits are preserved.
- Caller tuning variables are ignored unless
  `GFX1201_ALLOW_UNVALIDATED_ENV_OVERRIDES=1` is explicitly set.
- The Qwen MTP profile explicitly pins the validated FP8 local LM head,
  candidate refinement and production M=3/4 skinny dispatcher, so stale
  shell exports cannot silently select a slower MTP path.
- The benchmark runner now performs context-matched warmup by default, records
  its seed and manifest, refuses mixed result directories, and produces one
  metric-contract summary. MTP summaries include full-request peak rate,
  acceptance and verification-step timing instead of conflating acceptance
  variance with a kernel regression.
- The prefill analyzer ignores inferred zero-call shapes instead of converting
  `None` durations to floats.

Primary directory:

- `scripts/rocm/gfx1201`

## Measurement-only and rejected candidates

Files named `benchmark_*`, `*_prototype.cu`, and
`GFX1201_BLOCK_FP8_AITER_PRESHUFFLE.md` are retained as reproducible
experiments. They are not selected merely because they exist in the worktree.
In particular:

- the packed-B block-FP8 experiment was slower than the production contiguous
  path and is not enabled;
- the rocWMMA prototype remained far below Triton and is not enabled;
- global AITER blockscale GEMM takeover is not enabled;
- manual SCLK/MCLK/FCLK masks regressed the representative GEMM and are not in
  a launcher;
- unvalidated plain AITER Custom AllReduce is not globally enabled;
- 16384 batched tokens with 32 sequences is not the default throughput
  profile because the measured output throughput regressed.

## Validation gates

The current consolidation passed:

- `git diff --check` in both vLLM and AITER;
- shell syntax checks for all `scripts/rocm/gfx1201/*.sh`;
- Python bytecode checks for the gfx1201 scripts;
- JSON parsing for every R9700 block-FP8 configuration;
- 28 focused vLLM quantization/dispatch/analyzer tests;
- 26 AITER architecture/preprocessor/GDN/tuning-CSV tests;
- the standalone performance-preflight shell suite;
- a Qwen TP2 server boot with Unified Attention and AITER GDN;
- a Gemma TP2 server boot with Unified Attention and all six projection
  shapes;
- cold-prefix, warmed end-to-end Qwen and Gemma API tests.

Raw performance artifacts and the authoritative interpretation are listed in
`FINAL_VALIDATION_2026-07-26.md`.
