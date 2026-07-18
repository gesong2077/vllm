// SPDX-License-Identifier: Apache-2.0
//
// Standalone gfx1201 block-FP8 GEMM prototype used only by
// benchmark_rdna4_block_fp8_wmma.py. This file is intentionally not linked
// into vLLM's production extension.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>

namespace {

constexpr int kBlockM = 32;
constexpr int kBlockN = 64;
constexpr int kScaleK = 128;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kWaveSize = 32;
constexpr int kWavesM = kBlockM / kWmmaM;
constexpr int kWavesN = kBlockN / kWmmaN;
constexpr int kNumWaves = kWavesM * kWavesN;
constexpr int kThreads = kNumWaves * kWaveSize;

using Fp8 = rocwmma::float8_t;
using FragA = rocwmma::fragment<rocwmma::matrix_a,
                                kWmmaM,
                                kWmmaN,
                                kWmmaK,
                                Fp8,
                                rocwmma::row_major>;
using FragB = rocwmma::fragment<rocwmma::matrix_b,
                                kWmmaM,
                                kWmmaN,
                                kWmmaK,
                                Fp8,
                                rocwmma::col_major>;
using FragC = rocwmma::fragment<rocwmma::accumulator,
                                kWmmaM,
                                kWmmaN,
                                kWmmaK,
                                float,
                                rocwmma::row_major>;

// A is [M, K], B is [N, K], and C is [M, N]. A_scale is [M, K/128]
// and B_scale is [N/128, K/128]. All benchmarked Qwen shapes are exact
// multiples of the tile sizes, which keeps this first prototype focused on
// the native WMMA dataflow rather than boundary handling.
__global__ __launch_bounds__(kThreads)
void rdna4_block_fp8_wmma_kernel(const Fp8* __restrict__ a,
                                 const Fp8* __restrict__ b,
                                 const float* __restrict__ a_scale,
                                 const __hip_bfloat16* __restrict__ b_scale,
                                 __hip_bfloat16* __restrict__ c,
                                 int m,
                                 int n,
                                 int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & (kWaveSize - 1);
  const int wave = tid / kWaveSize;
  const int wave_m = wave / kWavesN;
  const int wave_n = wave % kWavesN;
  const int block_m = static_cast<int>(blockIdx.y) * kBlockM;
  const int block_n = static_cast<int>(blockIdx.x) * kBlockN;
  const int scale_k_count = k / kScaleK;

  // Eight output values per lane cover one complete 16x16 WMMA tile.
  float accum[8] = {0.0f, 0.0f, 0.0f, 0.0f,
                    0.0f, 0.0f, 0.0f, 0.0f};

  extern __shared__ __align__(16) unsigned char shared_raw[];
  auto* shared_a = reinterpret_cast<Fp8*>(shared_raw);
  auto* shared_b = shared_a + kBlockM * kScaleK;

  for (int scale_k = 0; scale_k < scale_k_count; ++scale_k) {
    const int k_base = scale_k * kScaleK;

    // Vectorized cooperative global -> LDS loads. Each vector stays within a
    // 128-byte K row, so both source and destination are naturally aligned.
    constexpr int kVecBytes = 16;
    constexpr int kAVectors = kBlockM * kScaleK / kVecBytes;
    constexpr int kBVectors = kBlockN * kScaleK / kVecBytes;
    auto* shared_a_vec = reinterpret_cast<uint4*>(shared_a);
    auto* shared_b_vec = reinterpret_cast<uint4*>(shared_b);

    for (int vec = tid; vec < kAVectors; vec += kThreads) {
      const int byte_offset = vec * kVecBytes;
      const int row = byte_offset / kScaleK;
      const int col = byte_offset % kScaleK;
      const auto* src = reinterpret_cast<const uint4*>(
          a + (block_m + row) * k + k_base + col);
      shared_a_vec[vec] = *src;
    }
    for (int vec = tid; vec < kBVectors; vec += kThreads) {
      const int byte_offset = vec * kVecBytes;
      const int row = byte_offset / kScaleK;
      const int col = byte_offset % kScaleK;
      const auto* src = reinterpret_cast<const uint4*>(
          b + (block_n + row) * k + k_base + col);
      shared_b_vec[vec] = *src;
    }
    __syncthreads();

    FragC block_acc;
    rocwmma::fill_fragment(block_acc, 0.0f);

#pragma unroll
    for (int kk = 0; kk < kScaleK; kk += kWmmaK) {
      FragA frag_a;
      FragB frag_b;
      const Fp8* a_tile =
          shared_a + wave_m * kWmmaM * kScaleK + kk;
      // B is stored [N, K]. Interpreting a 16xK row-major slice as a
      // column-major Kx16 matrix gives the required B^T operand.
      const Fp8* b_tile =
          shared_b + wave_n * kWmmaN * kScaleK + kk;
      rocwmma::load_matrix_sync(frag_a, a_tile, kScaleK);
      rocwmma::load_matrix_sync(frag_b, b_tile, kScaleK);
      rocwmma::mma_sync(block_acc, frag_a, frag_b, block_acc);
    }

    const int b_scale_row = block_n / 128;
    const float ws = static_cast<float>(
        b_scale[b_scale_row * scale_k_count + scale_k]);
    // gfx12's row-major accumulator storage maps each lane to one column and
    // eight adjacent rows: lanes 0..15 own rows 0..7 and lanes 16..31 own
    // rows 8..15. Applying row scales directly to fragment registers avoids
    // materializing every K-block accumulator in LDS and removes two barriers.
    const int fragment_row_base = (lane / kWmmaN) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int global_row =
          block_m + wave_m * kWmmaM + fragment_row_base + i;
      const float as =
          a_scale[global_row * scale_k_count + scale_k];
      accum[i] += block_acc[i] * as * ws;
    }
    // Prevent the next cooperative load from overwriting operands while a
    // slower wave is still consuming them.
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int fragment_row_base = (lane / kWmmaN) * 8;
    const int global_row =
        block_m + wave_m * kWmmaM + fragment_row_base + i;
    const int global_col = block_n + wave_n * kWmmaN + lane % kWmmaN;
    c[global_row * n + global_col] = __float2bfloat16(accum[i]);
  }
#else
  (void)a;
  (void)b;
  (void)a_scale;
  (void)b_scale;
  (void)c;
  (void)m;
  (void)n;
  (void)k;
#endif
}

torch::Tensor rdna4_block_fp8_wmma(torch::Tensor a,
                                   torch::Tensor b,
                                   torch::Tensor a_scale,
                                   torch::Tensor b_scale) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda() && a_scale.is_cuda() &&
                  b_scale.is_cuda(),
              "all inputs must be on a ROCm device");
  TORCH_CHECK(a.scalar_type() == at::ScalarType::Float8_e4m3fn &&
                  b.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "A and B must be float8_e4m3fn");
  TORCH_CHECK(a_scale.scalar_type() == at::ScalarType::Float,
              "A_scale must be float32");
  TORCH_CHECK(b_scale.scalar_type() == at::ScalarType::BFloat16,
              "B_scale must be bfloat16 (matching the Qwen checkpoint)");
  TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a_scale.dim() == 2 &&
                  b_scale.dim() == 2,
              "all inputs must be 2D");
  TORCH_CHECK(a.is_contiguous() && b.is_contiguous() &&
                  a_scale.is_contiguous() && b_scale.is_contiguous(),
              "all inputs must be contiguous");

  const int64_t m = a.size(0);
  const int64_t k = a.size(1);
  const int64_t n = b.size(0);
  TORCH_CHECK(b.size(1) == k, "A/B K dimensions must match");
  TORCH_CHECK(m % kBlockM == 0 && n % kBlockN == 0 && k % kScaleK == 0,
              "prototype requires M%32==0, N%64==0, K%128==0");
  TORCH_CHECK(a_scale.size(0) == m && a_scale.size(1) == k / kScaleK,
              "unexpected A_scale shape");
  TORCH_CHECK(b_scale.size(0) == n / 128 &&
                  b_scale.size(1) == k / kScaleK,
              "unexpected B_scale shape");

  auto out = torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
  const dim3 grid(static_cast<unsigned>(n / kBlockN),
                  static_cast<unsigned>(m / kBlockM));
  constexpr size_t shared_bytes =
      (kBlockM + kBlockN) * kScaleK * sizeof(Fp8);
  auto stream = at::cuda::getCurrentCUDAStream();
  hipLaunchKernelGGL(rdna4_block_fp8_wmma_kernel,
                     grid,
                     dim3(kThreads),
                     shared_bytes,
                     stream,
                     reinterpret_cast<const Fp8*>(a.data_ptr()),
                     reinterpret_cast<const Fp8*>(b.data_ptr()),
                     a_scale.data_ptr<float>(),
                     reinterpret_cast<const __hip_bfloat16*>(
                         b_scale.data_ptr()),
                     reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
                     static_cast<int>(m),
                     static_cast<int>(n),
                     static_cast<int>(k));
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "rdna4 block-FP8 WMMA launch failed: ",
              hipGetErrorString(err));
  return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block_fp8_wmma", &rdna4_block_fp8_wmma,
        "gfx1201 exact 128x128 block-FP8 WMMA prototype");
}
