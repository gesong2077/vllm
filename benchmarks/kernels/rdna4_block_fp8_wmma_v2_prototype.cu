// SPDX-License-Identifier: Apache-2.0
//
// Standalone second-generation gfx1201 block-FP8 rocWMMA prototype. This file
// is JIT-built only by benchmark_rdna4_block_fp8_wmma.py and is never linked
// into vLLM's production extension.

#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>

namespace {

constexpr int kBlockM = 64;
constexpr int kBlockN = 128;
constexpr int kScaleK = 128;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;
constexpr int kWaveSize = 32;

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

// Each wave owns a 32xWaveTileN output rectangle and computes its constituent
// 16x16 fragments. WaveTileN=64 gives four waves/CTA and eight fragments/wave;
// WaveTileN=32 gives eight waves/CTA and four fragments/wave. Both cover one
// 64x128 CTA tile and share one 64x128 A tile and one 128x128 B tile in LDS for
// every exact K-scale group.
template <int WaveTileN>
__global__ __launch_bounds__((kBlockM / 32) * (kBlockN / WaveTileN) *
                             kWaveSize) void rdna4_block_fp8_wmma_v2_kernel(
    const Fp8* __restrict__ a,
    const Fp8* __restrict__ b,
    const float* __restrict__ a_scale,
    const __hip_bfloat16* __restrict__ b_scale,
    __hip_bfloat16* __restrict__ c,
    int n,
    int k) {
#if defined(__gfx1200__) || defined(__gfx1201__)
  static_assert(WaveTileN == 32 || WaveTileN == 64,
                "v2 supports 32- or 64-column wave tiles");
  constexpr int kWaveTileM = 32;
  constexpr int kWavesM = kBlockM / kWaveTileM;
  constexpr int kWavesN = kBlockN / WaveTileN;
  constexpr int kNumWaves = kWavesM * kWavesN;
  constexpr int kThreads = kNumWaves * kWaveSize;
  constexpr int kFragM = kWaveTileM / kWmmaM;
  constexpr int kFragN = WaveTileN / kWmmaN;
  constexpr int kOutputsPerThread = kBlockM * kBlockN / kThreads;
  static_assert(kBlockM * kBlockN % kThreads == 0,
                "CTA output must divide evenly across threads");

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid / kWaveSize;
  const int wave_m = wave / kWavesN;
  const int wave_n = wave % kWavesN;
  const int block_m = static_cast<int>(blockIdx.y) * kBlockM;
  const int block_n = static_cast<int>(blockIdx.x) * kBlockN;
  const int scale_k_count = k / kScaleK;

  float final_acc[kOutputsPerThread];
#pragma unroll
  for (int i = 0; i < kOutputsPerThread; ++i) {
    final_acc[i] = 0.0f;
  }

  // LDS layout, in bytes:
  //   A       64x128 FP8   =  8 KiB
  //   B      128x128 FP8   = 16 KiB
  //   partial 64x128 FP32  = 32 KiB
  //   scales 64 FP32 + one FP32
  // Total = 56.25 KiB, below gfx1201's 64 KiB workgroup LDS limit.
  extern __shared__ __align__(16) unsigned char shared_raw[];
  auto* shared_a = reinterpret_cast<Fp8*>(shared_raw);
  auto* shared_b = shared_a + kBlockM * kScaleK;
  auto* shared_partial =
      reinterpret_cast<float*>(shared_b + kBlockN * kScaleK);
  float* shared_as = shared_partial + kBlockM * kBlockN;
  float* shared_bs = shared_as + kBlockM;

  constexpr int kVecBytes = 16;
  constexpr int kAVectors = kBlockM * kScaleK / kVecBytes;
  constexpr int kBVectors = kBlockN * kScaleK / kVecBytes;
  auto* shared_a_vec = reinterpret_cast<uint4*>(shared_a);
  auto* shared_b_vec = reinterpret_cast<uint4*>(shared_b);

  for (int scale_k = 0; scale_k < scale_k_count; ++scale_k) {
    const int k_base = scale_k * kScaleK;

    // Cooperative, aligned global -> LDS loads. The larger CTA reuses every A
    // byte across eight output-column fragments and every B byte across four
    // output-row fragments.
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
    if (tid < kBlockM) {
      shared_as[tid] =
          a_scale[(block_m + tid) * scale_k_count + scale_k];
    }
    if (tid == 0) {
      // kBlockN exactly equals the N-scale group, and every CTA begins on a
      // 128-column boundary, so the weight scale is a CTA scalar.
      shared_bs[0] = static_cast<float>(
          b_scale[(block_n / kBlockN) * scale_k_count + scale_k]);
    }
    __syncthreads();

    // Keep one 32-row wave strip live at a time. A fragment is loaded once per
    // kk and reused by all N fragments in the strip; B fragments are loaded
    // from LDS. Holding only kFragN accumulators limits VGPR pressure compared
    // with keeping all 4/8 output fragments plus final scaled sums live twice.
#pragma unroll
    for (int frag_m = 0; frag_m < kFragM; ++frag_m) {
      FragC frag_acc[kFragN];
#pragma unroll
      for (int frag_n = 0; frag_n < kFragN; ++frag_n) {
        rocwmma::fill_fragment(frag_acc[frag_n], 0.0f);
      }

#pragma unroll
      for (int kk = 0; kk < kScaleK; kk += kWmmaK) {
        FragA frag_a;
        const int local_a_row =
            wave_m * kWaveTileM + frag_m * kWmmaM;
        rocwmma::load_matrix_sync(
            frag_a, shared_a + local_a_row * kScaleK + kk, kScaleK);

#pragma unroll
        for (int frag_n = 0; frag_n < kFragN; ++frag_n) {
          FragB frag_b;
          const int local_b_row =
              wave_n * WaveTileN + frag_n * kWmmaN;
          // B is physically [N,K]. A row-major 16xK slice is the same memory
          // as the required column-major Kx16 operand B^T with ldm=K.
          rocwmma::load_matrix_sync(
              frag_b, shared_b + local_b_row * kScaleK + kk, kScaleK);
          rocwmma::mma_sync(
              frag_acc[frag_n], frag_a, frag_b, frag_acc[frag_n]);
        }
      }

#pragma unroll
      for (int frag_n = 0; frag_n < kFragN; ++frag_n) {
        const int local_row =
            wave_m * kWaveTileM + frag_m * kWmmaM;
        const int local_col =
            wave_n * WaveTileN + frag_n * kWmmaN;
        rocwmma::store_matrix_sync(
            shared_partial + local_row * kBlockN + local_col,
            frag_acc[frag_n],
            kBlockN);
      }
    }
    __syncthreads();

    // rocWMMA explicitly does not guarantee fragment register element order.
    // Reading the row-major LDS image gives an API-defined row/column mapping
    // for the row-varying activation scale.
    const float ws = shared_bs[0];
#pragma unroll
    for (int i = 0; i < kOutputsPerThread; ++i) {
      const int linear = tid + i * kThreads;
      const int local_row = linear / kBlockN;
      final_acc[i] +=
          shared_partial[linear] * shared_as[local_row] * ws;
    }
    // Protect both the partial tile and shared scales from the next K-group's
    // cooperative writes. In particular, tid<64 overwrites shared_as early.
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < kOutputsPerThread; ++i) {
    const int linear = tid + i * kThreads;
    const int local_row = linear / kBlockN;
    const int local_col = linear % kBlockN;
    c[(block_m + local_row) * n + block_n + local_col] =
        __float2bfloat16(final_acc[i]);
  }
#else
  (void)a;
  (void)b;
  (void)a_scale;
  (void)b_scale;
  (void)c;
  (void)n;
  (void)k;
#endif
}

template <int WaveTileN>
torch::Tensor launch_v2(torch::Tensor a,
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
              "B_scale must be bfloat16");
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
  TORCH_CHECK(m % kBlockM == 0 && n % kBlockN == 0 &&
                  k % kScaleK == 0,
              "v2 requires M%64==0, N%128==0, K%128==0");
  TORCH_CHECK(a_scale.size(0) == m &&
                  a_scale.size(1) == k / kScaleK,
              "unexpected A_scale shape");
  TORCH_CHECK(b_scale.size(0) == n / kBlockN &&
                  b_scale.size(1) == k / kScaleK,
              "unexpected B_scale shape");

  constexpr int kWaveTileM = 32;
  constexpr int kNumWaves =
      (kBlockM / kWaveTileM) * (kBlockN / WaveTileN);
  constexpr int kThreads = kNumWaves * kWaveSize;
  constexpr size_t kSharedBytes =
      (kBlockM + kBlockN) * kScaleK * sizeof(Fp8) +
      kBlockM * kBlockN * sizeof(float) +
      (kBlockM + 1) * sizeof(float);

  auto out = torch::empty({m, n}, a.options().dtype(torch::kBFloat16));
  const dim3 grid(static_cast<unsigned>(n / kBlockN),
                  static_cast<unsigned>(m / kBlockM));
  auto stream = at::cuda::getCurrentCUDAStream();
  hipLaunchKernelGGL((rdna4_block_fp8_wmma_v2_kernel<WaveTileN>),
                     grid,
                     dim3(kThreads),
                     kSharedBytes,
                     stream,
                     reinterpret_cast<const Fp8*>(a.data_ptr()),
                     reinterpret_cast<const Fp8*>(b.data_ptr()),
                     a_scale.data_ptr<float>(),
                     reinterpret_cast<const __hip_bfloat16*>(
                         b_scale.data_ptr()),
                     reinterpret_cast<__hip_bfloat16*>(out.data_ptr()),
                     static_cast<int>(n),
                     static_cast<int>(k));
  const hipError_t err = hipGetLastError();
  TORCH_CHECK(err == hipSuccess,
              "rdna4 block-FP8 rocWMMA v2 launch failed: ",
              hipGetErrorString(err));
  return out;
}

torch::Tensor rdna4_block_fp8_wmma_v2_4wave(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor a_scale,
    torch::Tensor b_scale) {
  return launch_v2<64>(a, b, a_scale, b_scale);
}

torch::Tensor rdna4_block_fp8_wmma_v2_8wave(
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor a_scale,
    torch::Tensor b_scale) {
  return launch_v2<32>(a, b, a_scale, b_scale);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block_fp8_wmma_v2_4wave", &rdna4_block_fp8_wmma_v2_4wave,
        "gfx1201 64x128 block-FP8 rocWMMA v2, four waves");
  m.def("block_fp8_wmma_v2_8wave", &rdna4_block_fp8_wmma_v2_8wave,
        "gfx1201 64x128 block-FP8 rocWMMA v2, eight waves");
}
