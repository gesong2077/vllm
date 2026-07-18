// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// RDNA4-specific W4A16 prefill kernels. Waves own 64x64 output tiles, read A
// directly through cache, and reuse dequantized B from double-buffered LDS.

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "qdq_4_rdna3.cuh"

torch::Tensor gptq_gemm_rdna3_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales,
                                   torch::Tensor b_g_idx, bool use_v2_format);

#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
  #define __HIP__RDNA4__
#endif

namespace vllm {
namespace gptq_rdna4_wmma {

using bf16_t = vllm::gptq_rdna3::bf16_t;
using bf162_t = vllm::gptq_rdna3::bf162_t;
using bit16x8 = uint16_t __attribute__((__vector_size__(8 * sizeof(uint16_t))));
using v8fp32 = float __attribute__((ext_vector_type(8)));

#if defined(__HIP__RDNA4__) || !defined(__HIP_DEVICE_COMPILE__)

template <typename T>
__device__ __forceinline__ v8fp32 wmma_gfx12(bit16x8 a, bit16x8 b,
                                             v8fp32 c) {
  if constexpr (std::is_same<T, half>::value) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
  } else {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
  }
}

__device__ __forceinline__ bf16_t f32_to_bf16(float value) {
  uint32_t bits = __float_as_uint(value);
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint16_t narrowed = (uint16_t)((bits + 0x7fffu + lsb) >> 16);
  bf16_t result;
  __builtin_memcpy(&result, &narrowed, sizeof(result));
  return result;
}

__device__ __forceinline__ void prep_fp16(uint32_t zero, half scale,
                                          half2& zero2, half2& scale2) {
  union {
    uint16_t u;
    half h;
  } value;
  value.u = (uint16_t)(0x6400u | zero);
  zero2 = __half2half2(value.h);
  scale2 = __half2half2(scale);
}

__device__ __forceinline__ void dequant_fp16(uint32_t packed,
                                             half2 (&result)[4],
                                             half2 zero2, half2 scale2) {
  constexpr uint32_t magic = 0x64006400u;
  union Pair {
    uint32_t u;
    half2 h;
  } q0, q1, q2, q3;
  q0.u = ((packed >> 0) & 0x000f000fu) | magic;
  q1.u = ((packed >> 4) & 0x000f000fu) | magic;
  q2.u = ((packed >> 8) & 0x000f000fu) | magic;
  q3.u = ((packed >> 12) & 0x000f000fu) | magic;
  result[0] = __hmul2(__hsub2(q0.h, zero2), scale2);
  result[1] = __hmul2(__hsub2(q1.h, zero2), scale2);
  result[2] = __hmul2(__hsub2(q2.h, zero2), scale2);
  result[3] = __hmul2(__hsub2(q3.h, zero2), scale2);
}

__device__ __forceinline__ void prep_bf16(uint32_t zero, bf16_t scale,
                                          float& bias, float& multiplier) {
  multiplier = __bfloat162float(scale);
  bias = -(128.0f + (float)zero) * multiplier;
}

__device__ __forceinline__ void dequant_bf16(uint32_t packed,
                                             bf162_t (&result)[4],
                                             float bias, float multiplier) {
  constexpr uint32_t magic = 0x43004300u;
  const uint32_t q[4] = {
      ((packed >> 0) & 0x000f000fu) | magic,
      ((packed >> 4) & 0x000f000fu) | magic,
      ((packed >> 8) & 0x000f000fu) | magic,
      ((packed >> 12) & 0x000f000fu) | magic,
  };
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float lo = __uint_as_float((q[i] & 0xffffu) << 16);
    const float hi = __uint_as_float(q[i] & 0xffff0000u);
    result[i].x = f32_to_bf16(__fmaf_rn(lo, multiplier, bias));
    result[i].y = f32_to_bf16(__fmaf_rn(hi, multiplier, bias));
  }
}

template <typename T, int BlockM, int WaveM, int KTile = 32,
          int GroupSize = 0, bool AWQLayout = false>
__global__ __launch_bounds__((BlockM / WaveM) * 64, 1)
    void gemm_q4_128n_k32(
    const T* __restrict__ a, const uint32_t* __restrict__ qweight,
    const uint32_t* __restrict__ qzeros, const T* __restrict__ scales,
    T* __restrict__ output, int size_m, int size_n, int size_k, int groups,
    int zero_offset) {
  static_assert((BlockM == 64 && WaveM == 32) ||
                (BlockM == 128 && (WaveM == 32 || WaveM == 64)) ||
                ((BlockM == 256 || BlockM == 512) && WaveM == 64));
  static_assert(KTile == 32 || KTile == 64);
  static_assert(GroupSize == 0 || GroupSize == 32 || GroupSize == 64 ||
                GroupSize == 128 || GroupSize == 256);
  constexpr int MTiles = WaveM / 16;
  constexpr int Threads = (BlockM / WaveM) * 64;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane_lo = lane & 15;
  const int lane_hi = lane >> 4;
  const int m_tile = blockIdx.y * BlockM;
  const int n_tile = blockIdx.x * 128;
  const int wave_m = wave >> 1;
  const int wave_n = wave & 1;
  const int wave_m_base = wave_m * WaveM;
  const int wave_n_base = wave_n * 64;
  const int groupsize = GroupSize == 0 ? size_k / groups : GroupSize;

  __shared__ T b_lds[2][128][KTile + 2];

  v8fp32 accum[MTiles][4];
  const v8fp32 zero_acc = {0, 0, 0, 0, 0, 0, 0, 0};
  #pragma unroll
  for (int mi = 0; mi < MTiles; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) accum[mi][ni] = zero_acc;
  }

  int cached_group = -1;
  half2 fp16_zero = {}, fp16_scale = {};
  float bf16_bias = 0.0f, bf16_scale = 0.0f;

  auto load_stage = [&](int buffer, int k_tile) __attribute__((always_inline)) {
    constexpr int MaxNWorkers = KTile / 8;
    constexpr int NWorkers =
        Threads / 128 < MaxNWorkers ? Threads / 128 : MaxNWorkers;
    constexpr int ProducerThreads = 128 * NWorkers;
    if (tid >= ProducerThreads) return;

    const int local_n = tid & 127;
    const int global_n = n_tile + local_n;
    const int nibble_position =
        AWQLayout ? ((global_n & 7) >> 1) + ((global_n & 1) << 2)
                  : (global_n & 7);
    constexpr int OctetsPerThread = KTile / 8 / NWorkers;
    const int first_octet = (tid >> 7) * OctetsPerThread;

    // KTile=64 has four 128-thread producer cohorts.  With group_size=32,
    // cohorts 0/1 dequantize the first group while cohorts 2/3 dequantize the
    // second.  Indexing metadata from k_tile alone therefore reused group 0's
    // scale/zero for the upper half of the tile.  Derive the group from the
    // cohort's actual first K value so group-32 checkpoints can safely use the
    // higher-throughput KTile=64 path.
    const int group = (k_tile + first_octet * 8) / groupsize;
    if (group != cached_group) {
      cached_group = group;
      uint32_t packed_zero = 0;
      if ((lane & 7) == 0) {
        packed_zero = qzeros[group * (size_n / 8) + global_n / 8];
      }
      packed_zero = __shfl(packed_zero, lane & ~7);
      const uint32_t zero =
          ((packed_zero >> (nibble_position * 4)) & 0xfu) + zero_offset;
      if constexpr (std::is_same<T, half>::value) {
        prep_fp16(zero, scales[group * size_n + global_n], fp16_zero,
                  fp16_scale);
      } else {
        prep_bf16(zero, scales[group * size_n + global_n], bf16_bias,
                  bf16_scale);
      }
    }

    #pragma unroll
    for (int i = 0; i < OctetsPerThread; ++i) {
      const int octet = first_octet + i;
      uint32_t packed;
      if constexpr (AWQLayout) {
        const int packed_n = size_n / 8;
        const int source_k = k_tile + octet * 8 + (lane & 7);
        const uint32_t source =
            qweight[source_k * packed_n + global_n / 8];
        packed = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
          const uint32_t word = __shfl(source, (lane & ~7) + j);
          const uint32_t value = (word >> (nibble_position * 4)) & 0xfu;
          const int target = (j >> 1) + ((j & 1) << 2);
          packed |= value << (target * 4);
        }
      } else {
        packed = qweight[((k_tile >> 3) + octet) * size_n + global_n];
      }
      if constexpr (std::is_same<T, half>::value) {
        half2 values[4];
        dequant_fp16(packed, values, fp16_zero, fp16_scale);
        __builtin_memcpy(&b_lds[buffer][local_n][octet * 8], values,
                         sizeof(values));
      } else {
        bf162_t values[4];
        dequant_bf16(packed, values, bf16_bias, bf16_scale);
        __builtin_memcpy(&b_lds[buffer][local_n][octet * 8], values,
                         sizeof(values));
      }
    }
  };

  load_stage(0, 0);
  __syncthreads();
  int current = 0;

  for (int k_tile = 0; k_tile < size_k; k_tile += KTile) {
    const int next = current ^ 1;
    if (k_tile + KTile < size_k) load_stage(next, k_tile + KTile);

    #pragma unroll
    for (int half_k = 0; half_k < KTile / 16; ++half_k) {
      bit16x8 a_frag[MTiles];
      #pragma unroll
      for (int mi = 0; mi < MTiles; ++mi) {
        const int row = wave_m_base + mi * 16 + lane_lo;
        const T* source =
            a + (m_tile + row) * size_k + k_tile + half_k * 16 + lane_hi * 8;
        __builtin_memcpy(&a_frag[mi], source, sizeof(bit16x8));
      }
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        bit16x8 b_frag;
        const int col = wave_n_base + ni * 16 + lane_lo;
        __builtin_memcpy(&b_frag,
                         &b_lds[current][col][half_k * 16 + lane_hi * 8],
                         sizeof(bit16x8));
        #pragma unroll
        for (int mi = 0; mi < MTiles; ++mi) {
          accum[mi][ni] =
              wmma_gfx12<T>(a_frag[mi], b_frag, accum[mi][ni]);
        }
      }
    }

    __syncthreads();
    current = next;
  }

  #pragma unroll
  for (int mi = 0; mi < MTiles; ++mi) {
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int out_n = n_tile + wave_n_base + ni * 16 + lane_lo;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int out_m =
            m_tile + wave_m_base + mi * 16 + lane_hi * 8 + i;
        if constexpr (std::is_same<T, half>::value) {
          output[out_m * size_n + out_n] = __float2half_rn(accum[mi][ni][i]);
        } else {
          output[out_m * size_n + out_n] =
              __float2bfloat16(accum[mi][ni][i]);
        }
      }
    }
  }
}

__global__ void repack_awq_weights(const uint32_t* __restrict__ input,
                                   uint32_t* __restrict__ output, int size_k,
                                   int packed_n) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  const int elements = size_k * packed_n;
  if (index >= elements) return;

  const int size_n = packed_n * 8;
  const int k_octet = index / size_n;
  const int n = index - k_octet * size_n;
  const int awq_nibble = ((n & 7) >> 1) + ((n & 1) << 2);
  uint32_t packed = 0;
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint32_t source = input[(k_octet * 8 + j) * packed_n + n / 8];
    const uint32_t value = (source >> (awq_nibble * 4)) & 0xfu;
    const int target = (j >> 1) + ((j & 1) << 2);
    packed |= value << (target * 4);
  }
  output[index] = packed;
}

__global__ void repack_awq_zeros(const uint32_t* __restrict__ input,
                                 uint32_t* __restrict__ output, int elements) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= elements) return;

  const uint32_t source = input[index];
  uint32_t packed = 0;
  #pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int awq_nibble = (n >> 1) + ((n & 1) << 2);
    packed |= ((source >> (awq_nibble * 4)) & 0xfu) << (n * 4);
  }
  output[index] = packed;
}

#else

template <typename T, int BlockM, int WaveM, int KTile = 32,
          int GroupSize = 0, bool AWQLayout = false>
__global__ void gemm_q4_128n_k32(const T*, const uint32_t*, const uint32_t*,
                                 const T*, T*, int, int, int, int, int) {}

#endif

enum class KernelMode {
  Auto,
  Legacy,
  Macro128,
};

inline KernelMode kernel_mode() {
  const char* value = std::getenv("VLLM_ROCM_RDNA4_W4A16_KERNEL");
  if (value == nullptr || std::strcmp(value, "auto") == 0) {
    return KernelMode::Auto;
  }
  if (std::strcmp(value, "128x128") == 0) return KernelMode::Macro128;
  return KernelMode::Legacy;
}

template <typename T, int BlockM, int WaveM, bool AWQLayout = false,
          int KTile = 32>
void launch_direct(const T* a, const uint32_t* qweight,
                   const uint32_t* qzeros, const T* scales, T* output,
                   int size_m, int size_n, int size_k, int groups,
                   int zero_offset, dim3 grid, dim3 block,
                   cudaStream_t stream) {
#define LAUNCH_DIRECT(GROUP_SIZE)                                             \
  gemm_q4_128n_k32<T, BlockM, WaveM, KTile, GROUP_SIZE, AWQLayout>           \
      <<<grid, block, 0, stream>>>(a, qweight, qzeros, scales, output,       \
                                   size_m, size_n, size_k, groups, zero_offset)

  const int groupsize = size_k / groups;
  switch (groupsize) {
    case 32:
      LAUNCH_DIRECT(32);
      break;
    case 64:
      LAUNCH_DIRECT(64);
      break;
    case 128:
      LAUNCH_DIRECT(128);
      break;
    case 256:
      LAUNCH_DIRECT(256);
      break;
    default:
      LAUNCH_DIRECT(0);
      break;
  }
#undef LAUNCH_DIRECT
}

template <typename T, bool AWQLayout = false>
void launch_macro(const T* a, const uint32_t* qweight,
                  const uint32_t* qzeros, const T* scales, T* output,
                  int size_m, int size_n, int size_k, int groups,
                  int zero_offset, KernelMode mode,
                  cudaStream_t stream) {
  if (size_m < 512) {
    dim3 block(128);
    dim3 grid(size_n / 128, size_m / 64);
    launch_direct<T, 64, 32, AWQLayout>(
        a, qweight, qzeros, scales, output, size_m, size_n, size_k, groups,
        zero_offset, grid, block, stream);
  } else if (mode == KernelMode::Auto && size_m >= 1024 &&
             size_m % 512 == 0) {
    dim3 block(512);
    dim3 grid(size_n / 128, size_m / 512);
    const int groupsize = size_k / groups;
    if (size_k % 64 == 0 && groupsize % 32 == 0) {
      if constexpr (!AWQLayout) {
        launch_direct<T, 512, 64, false, 64>(
            a, qweight, qzeros, scales, output, size_m, size_n, size_k, groups,
            zero_offset, grid, block, stream);
      } else {
        launch_direct<T, 512, 64, true, 64>(
            a, qweight, qzeros, scales, output, size_m, size_n, size_k, groups,
            zero_offset, grid, block, stream);
      }
    } else {
      launch_direct<T, 512, 64, AWQLayout>(
          a, qweight, qzeros, scales, output, size_m, size_n, size_k, groups,
          zero_offset, grid, block, stream);
    }
  } else if (mode == KernelMode::Auto && size_m % 256 == 0) {
    dim3 block(256);
    dim3 grid(size_n / 128, size_m / 256);
    launch_direct<T, 256, 64, AWQLayout>(
        a, qweight, qzeros, scales, output, size_m, size_n, size_k, groups,
        zero_offset, grid, block, stream);
  } else {
    dim3 block(128);
    dim3 grid(size_n / 128, size_m / 128);
    launch_direct<T, 128, 64, AWQLayout>(
        a, qweight, qzeros, scales, output, size_m, size_n, size_k, groups,
        zero_offset, grid, block, stream);
  }
}

}  // namespace gptq_rdna4_wmma
}  // namespace vllm

torch::Tensor gptq_gemm_rdna4_wmma(torch::Tensor a, torch::Tensor b_q_weight,
                                   torch::Tensor b_qzeros,
                                   torch::Tensor b_scales,
                                   torch::Tensor b_g_idx, bool use_v2_format) {
  TORCH_CHECK(a.is_cuda() && b_q_weight.is_cuda() && b_qzeros.is_cuda() &&
                  b_scales.is_cuda(),
              "RDNA4 W4A16 inputs must be HIP tensors");
  TORCH_CHECK(a.dim() == 2 && b_q_weight.dim() == 2,
              "a and b_q_weight must be matrices");
  TORCH_CHECK(a.scalar_type() == torch::kHalf ||
                  a.scalar_type() == torch::kBFloat16,
              "a must be fp16 or bf16");
  TORCH_CHECK(a.scalar_type() == b_scales.scalar_type(),
              "scales must match the activation dtype");

  const int size_m = (int)a.size(0);
  const int size_k = (int)a.size(1);
  const int size_n = (int)b_q_weight.size(1);
  const int groups = (int)b_qzeros.size(0);
  TORCH_CHECK(groups > 0 && size_k % groups == 0,
              "groups must evenly divide K");

  const int groupsize = size_k / groups;
  const bool has_perm = !b_g_idx.device().is_meta() && b_g_idx.numel() > 0;
  const bool tile_aligned = size_n % 128 == 0 &&
                            (size_m < 512 ? size_m % 64 == 0
                                          : size_m % 128 == 0);
  const bool eligible = size_m >= 128 && size_n >= 128 && tile_aligned &&
                        size_k % 32 == 0 && groupsize >= 32 &&
                        groupsize % 32 == 0 && !has_perm;
  const auto mode = vllm::gptq_rdna4_wmma::kernel_mode();
  // The legacy WMMA path wins for small group-32 GEMMs because the macro
  // kernel cannot amortize its more frequent scale/zero refreshes yet.
  const bool prefer_legacy_small_group32 = groupsize == 32 && size_m < 512;
  if (!eligible || prefer_legacy_small_group32 ||
      mode == vllm::gptq_rdna4_wmma::KernelMode::Legacy) {
    return gptq_gemm_rdna3_wmma(a, b_q_weight, b_qzeros, b_scales, b_g_idx,
                                use_v2_format);
  }

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto output = torch::empty({size_m, size_n}, a.options());
  const int zero_offset = use_v2_format ? 0 : 1;

  if (a.scalar_type() == torch::kHalf) {
    vllm::gptq_rdna4_wmma::launch_macro(
        (const half*)a.data_ptr(), (const uint32_t*)b_q_weight.data_ptr(),
        (const uint32_t*)b_qzeros.data_ptr(),
        (const half*)b_scales.data_ptr(), (half*)output.data_ptr(), size_m,
        size_n, size_k, groups, zero_offset, mode, stream);
  } else {
    vllm::gptq_rdna4_wmma::launch_macro(
        (const vllm::gptq_rdna4_wmma::bf16_t*)a.data_ptr(),
        (const uint32_t*)b_q_weight.data_ptr(),
        (const uint32_t*)b_qzeros.data_ptr(),
        (const vllm::gptq_rdna4_wmma::bf16_t*)b_scales.data_ptr(),
        (vllm::gptq_rdna4_wmma::bf16_t*)output.data_ptr(), size_m, size_n,
        size_k, groups, zero_offset, mode, stream);
  }
  return output;
}

torch::Tensor awq_gemm_rdna4(torch::Tensor a, torch::Tensor qweight,
                             torch::Tensor scales, torch::Tensor qzeros) {
  TORCH_CHECK(a.is_cuda() && qweight.is_cuda() && scales.is_cuda() &&
                  qzeros.is_cuda(),
              "RDNA4 AWQ inputs must be HIP tensors");
  TORCH_CHECK(a.dim() == 2 && qweight.dim() == 2 && scales.dim() == 2 &&
                  qzeros.dim() == 2,
              "RDNA4 AWQ inputs must be matrices");
  TORCH_CHECK(a.scalar_type() == torch::kHalf ||
                  a.scalar_type() == torch::kBFloat16,
              "RDNA4 AWQ activations must be fp16 or bf16");
  TORCH_CHECK(a.scalar_type() == scales.scalar_type(),
              "RDNA4 AWQ scales must match the activation dtype");
  TORCH_CHECK(qweight.scalar_type() == torch::kInt &&
                  qzeros.scalar_type() == torch::kInt,
              "RDNA4 AWQ packed weights and zeros must be int32");

  const int size_m = (int)a.size(0);
  const int size_k = (int)a.size(1);
  const int size_n = (int)qweight.size(1) * 8;
  const int groups = (int)scales.size(0);
  TORCH_CHECK(qweight.size(0) == size_k && scales.size(1) == size_n &&
                  qzeros.size(0) == groups && qzeros.size(1) * 8 == size_n,
              "RDNA4 AWQ weight, scale, and zero shapes are inconsistent");
  TORCH_CHECK(groups > 0 && size_k % groups == 0,
              "RDNA4 AWQ groups must evenly divide K");

  const int groupsize = size_k / groups;
  const bool tile_aligned = size_n % 128 == 0 &&
                            (size_m < 512 ? size_m % 64 == 0
                                          : size_m % 128 == 0);
  TORCH_CHECK(size_m >= 128 && size_n >= 128 && tile_aligned &&
                  size_k % 32 == 0 && groupsize >= 32 &&
                  groupsize % 32 == 0,
              "RDNA4 AWQ macro kernel requires M>=128, N%128==0, K%32==0, "
              "group_size%32==0, and an aligned M tile");

  const auto mode = vllm::gptq_rdna4_wmma::kernel_mode();
  TORCH_CHECK(mode != vllm::gptq_rdna4_wmma::KernelMode::Legacy,
              "RDNA4 AWQ kernel disabled by VLLM_ROCM_RDNA4_W4A16_KERNEL");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto output = torch::empty({size_m, size_n}, a.options());
  if (a.scalar_type() == torch::kHalf) {
    vllm::gptq_rdna4_wmma::launch_macro<half, true>(
        (const half*)a.data_ptr(), (const uint32_t*)qweight.data_ptr(),
        (const uint32_t*)qzeros.data_ptr(), (const half*)scales.data_ptr(),
        (half*)output.data_ptr(), size_m, size_n, size_k, groups, 0, mode,
        stream);
  } else {
    vllm::gptq_rdna4_wmma::launch_macro<
        vllm::gptq_rdna4_wmma::bf16_t, true>(
        (const vllm::gptq_rdna4_wmma::bf16_t*)a.data_ptr(),
        (const uint32_t*)qweight.data_ptr(),
        (const uint32_t*)qzeros.data_ptr(),
        (const vllm::gptq_rdna4_wmma::bf16_t*)scales.data_ptr(),
        (vllm::gptq_rdna4_wmma::bf16_t*)output.data_ptr(), size_m, size_n,
        size_k, groups, 0, mode, stream);
  }
  return output;
}

torch::Tensor awq_to_gptq_rdna4(torch::Tensor packed, bool is_qweight) {
  TORCH_CHECK(packed.is_cuda() && packed.dim() == 2 &&
                  packed.scalar_type() == torch::kInt,
              "RDNA4 AWQ repack input must be a HIP int32 matrix");
  TORCH_CHECK(!is_qweight || packed.size(0) % 8 == 0,
              "RDNA4 AWQ qweight K must be divisible by 8");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(packed));
  auto stream = at::cuda::getCurrentCUDAStream();
  auto output = is_qweight
                    ? torch::empty({packed.size(0) / 8, packed.size(1) * 8},
                                   packed.options())
                    : torch::empty_like(packed);
  constexpr int Threads = 256;
  const int elements = (int)packed.numel();
  const int blocks = (elements + Threads - 1) / Threads;
  if (is_qweight) {
    vllm::gptq_rdna4_wmma::repack_awq_weights<<<blocks, Threads, 0, stream>>>(
        (const uint32_t*)packed.data_ptr(), (uint32_t*)output.data_ptr(),
        (int)packed.size(0), (int)packed.size(1));
  } else {
    vllm::gptq_rdna4_wmma::repack_awq_zeros<<<blocks, Threads, 0, stream>>>(
        (const uint32_t*)packed.data_ptr(), (uint32_t*)output.data_ptr(),
        elements);
  }
  return output;
}
