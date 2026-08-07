// SPDX-License-Identifier: Apache-2.0

// Benchmark-only, fixed-shape prototype for Qwen3.5 TP2 decode.  This is not
// registered with vLLM and is loaded only by the companion microbenchmark.

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <string>

namespace {

constexpr int kK = 5120;
constexpr int kQkvzN = 8192;
constexpr int kBaN = 48;
constexpr int kGrid = 32;
constexpr int kWave = 32;
constexpr int kWavesPerBlock = 16;
constexpr int kQTile = 2;
constexpr int kQUnroll = 2;
constexpr int kQChunk = 16;
constexpr int kBaUnroll = 4;
constexpr int kBaChunk = 8;
constexpr int kBlockK = 128;
constexpr int kSharedBytes = 64 * 1024;

using int4x = int __attribute__((__vector_size__(4 * sizeof(int))));
using float4x = float __attribute__((__vector_size__(4 * sizeof(float))));

template <typename T>
__device__ __forceinline__ T load_nt(const T* ptr) {
  return __builtin_nontemporal_load(ptr);
}

__device__ __forceinline__ float reduce_wave32(float value) {
  asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:8 bound_ctrl:0 "
      : "=v"(value)
      : "0"(value), "v"(value), "v"(value));
  asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:4 bound_ctrl:0 "
      : "=v"(value)
      : "0"(value), "v"(value), "v"(value));
  asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:2 bound_ctrl:0 "
      : "=v"(value)
      : "0"(value), "v"(value), "v"(value));
  asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:1 bound_ctrl:0 "
      : "=v"(value)
      : "0"(value), "v"(value), "v"(value));
  return value + __shfl_xor(value, 16);
}

__device__ __forceinline__ float bf16_dot2(float lhs, float rhs) {
  const auto lhs2 = *reinterpret_cast<const __hip_bfloat162*>(&lhs);
  const auto rhs2 = *reinterpret_cast<const __hip_bfloat162*>(&rhs);
  const float2 product = __bfloat1622float2(lhs2) * __bfloat1622float2(rhs2);
  return product.x + product.y;
}

// The first phase is the production gfx1201 block-FP8 skinny algorithm,
// specialized to M=1/N=8192/K=5120.  The second phase is the production BF16
// wvSplitK reduction specialized to M=1/N=48/K=5120.  Keeping both phases in
// one kernel isolates the value of removing the graph-node boundary without
// changing either checkpoint format.
__global__ void __launch_bounds__(kWave * kWavesPerBlock)
    fused_qkvz_fp8_ba_bf16_kernel(
        const uint8_t* __restrict__ q_weight,
        const uint8_t* __restrict__ q_activation,
        const float* __restrict__ q_activation_scale,
        const float* __restrict__ q_weight_scale,
        const __hip_bfloat16* __restrict__ hidden,
        const __hip_bfloat16* __restrict__ ba_weight,
        __hip_bfloat16* __restrict__ q_output,
        __hip_bfloat16* __restrict__ ba_output) {
  __shared__ __align__(16) uint8_t shared[kSharedBytes];

  const int lane = threadIdx.x;
  const int wave = threadIdx.y;
  const int linear_thread = wave * kWave + lane;

  // Match wvSplitKQ_hf_sml_: stage the one FP8 activation row in LDS.
  const int q_activation_offset = linear_thread * kQChunk;
  if (q_activation_offset < kK) {
    *reinterpret_cast<int4x*>(&shared[q_activation_offset]) =
        *reinterpret_cast<const int4x*>(
            &q_activation[q_activation_offset]);
  }
  asm volatile("s_waitcnt vmcnt(0)");
  __syncthreads();

  int output_row = (blockIdx.x * kWavesPerBlock + wave) * kQTile;
  while (output_row < kQkvzN) {
    float sums[kQTile] = {};

#pragma unroll
    for (int k1 = 0; k1 < kK;
         k1 += kWave * kQChunk * kQUnroll) {
      int4x activation[kQUnroll] = {};
      int4x weights[kQTile][kQUnroll];

#pragma unroll
      for (int k2 = 0; k2 < kQUnroll; ++k2) {
        const int k = k1 + k2 * kWave * kQChunk + lane * kQChunk;
        activation[k2] =
            *reinterpret_cast<const int4x*>(&shared[k]);
#pragma unroll
        for (int y = 0; y < kQTile; ++y) {
          weights[y][k2] = load_nt(reinterpret_cast<const int4x*>(
              &q_weight[(output_row + y) * kK + k]));
        }
      }

#pragma unroll
      for (int k2 = 0; k2 < kQUnroll; ++k2) {
        const int scale_k =
            (k1 + k2 * kWave * kQChunk + lane * kQChunk) / kBlockK;
        const float activation_scale = q_activation_scale[scale_k];
#pragma unroll
        for (int y = 0; y < kQTile; ++y) {
          const float scale = activation_scale *
              q_weight_scale[(output_row + y) / kBlockK *
                                 (kK / kBlockK) +
                             scale_k];
#pragma unroll
          for (int packed = 0; packed < kQChunk / 4; ++packed) {
            const int a = reinterpret_cast<const int*>(&activation[k2])[packed];
            const int b =
                reinterpret_cast<const int*>(&weights[y][k2])[packed];
            const float dot =
                __builtin_amdgcn_dot4_f32_fp8_fp8(a, b, 0.0f);
            sums[y] += dot * scale;
          }
        }
      }
    }

#pragma unroll
    for (int y = 0; y < kQTile; ++y) {
      sums[y] = reduce_wave32(sums[y]);
      if (lane == kWave - 1) {
        q_output[output_row + y] = __float2bfloat16(sums[y]);
      }
    }
    output_row += kGrid * kWavesPerBlock * kQTile;
  }

  // All waves participate in both barriers.  Reuse LDS for the original BF16
  // hidden state; using the FP8 activation here would change BA semantics.
  __syncthreads();
  auto* shared_bf16 = reinterpret_cast<__hip_bfloat16*>(shared);
  for (int k = linear_thread * kBaChunk; k < kK;
       k += kWave * kWavesPerBlock * kBaChunk) {
    *reinterpret_cast<int4x*>(&shared_bf16[k]) =
        *reinterpret_cast<const int4x*>(&hidden[k]);
  }
  __syncthreads();

  // wvSplitK selects four active waves per block for N=48/grid=32/YTILE=1.
  if (wave >= 4) {
    return;
  }
  const int ba_row = blockIdx.x * 4 + wave;
  if (ba_row >= kBaN) {
    return;
  }

  float ba_sum = 0.0f;
#pragma unroll
  for (int k1 = 0; k1 < kK;
       k1 += kWave * kBaChunk * kBaUnroll) {
#pragma unroll
    for (int k2 = 0; k2 < kBaUnroll; ++k2) {
      const int k = k1 + k2 * kWave * kBaChunk + lane * kBaChunk;
      const float4x activation =
          *reinterpret_cast<const float4x*>(&shared_bf16[k]);
      const float4x weight = load_nt(reinterpret_cast<const float4x*>(
          &ba_weight[ba_row * kK + k]));
#pragma unroll
      for (int packed = 0; packed < kBaChunk / 2; ++packed) {
        ba_sum += bf16_dot2(activation[packed], weight[packed]);
      }
    }
  }
  ba_sum = reduce_wave32(ba_sum);
  if (lane == kWave - 1) {
    ba_output[ba_row] = __float2bfloat16(ba_sum);
  }
}

void check_tensor(const torch::Tensor& tensor, at::ScalarType dtype,
                  at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be on a ROCm device");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.sizes() == shape, name, " has the wrong shape");
}

void fused_qkvz_fp8_ba_bf16(
    const torch::Tensor& q_weight, const torch::Tensor& q_activation,
    const torch::Tensor& q_activation_scale,
    const torch::Tensor& q_weight_scale, const torch::Tensor& hidden,
    const torch::Tensor& ba_weight, torch::Tensor& q_output,
    torch::Tensor& ba_output) {
  const at::cuda::OptionalCUDAGuard guard(q_weight.device());
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(properties->gcnArchName).find("gfx1201") == 0,
              "prototype requires gfx1201");

  check_tensor(q_weight, at::ScalarType::Float8_e4m3fn, {kQkvzN, kK},
               "q_weight");
  check_tensor(q_activation, at::ScalarType::Float8_e4m3fn, {1, kK},
               "q_activation");
  check_tensor(q_activation_scale, at::kFloat, {1, kK / kBlockK},
               "q_activation_scale");
  check_tensor(q_weight_scale, at::kFloat,
               {kQkvzN / kBlockK, kK / kBlockK}, "q_weight_scale");
  check_tensor(hidden, at::kBFloat16, {1, kK}, "hidden");
  check_tensor(ba_weight, at::kBFloat16, {kBaN, kK}, "ba_weight");
  check_tensor(q_output, at::kBFloat16, {1, kQkvzN}, "q_output");
  check_tensor(ba_output, at::kBFloat16, {1, kBaN}, "ba_output");
  TORCH_CHECK(q_weight.device() == q_activation.device() &&
                  q_weight.device() == q_activation_scale.device() &&
                  q_weight.device() == q_weight_scale.device() &&
                  q_weight.device() == hidden.device() &&
                  q_weight.device() == ba_weight.device() &&
                  q_weight.device() == q_output.device() &&
                  q_weight.device() == ba_output.device(),
              "all tensors must be on the same device");

  const auto stream = at::cuda::getCurrentCUDAStream();
  fused_qkvz_fp8_ba_bf16_kernel<<<
      dim3(kGrid), dim3(kWave, kWavesPerBlock), 0, stream>>>(
      reinterpret_cast<const uint8_t*>(q_weight.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_activation.data_ptr()),
      q_activation_scale.data_ptr<float>(), q_weight_scale.data_ptr<float>(),
      reinterpret_cast<const __hip_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(ba_weight.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(q_output.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(ba_output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("fused_qkvz_fp8_ba_bf16", &fused_qkvz_fp8_ba_bf16,
             "Fixed-shape gfx1201 GDN projection prototype");
}
