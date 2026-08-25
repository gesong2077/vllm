#include <torch/all.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <stdexcept>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "../cuda_compat.h"
#include "dispatch_utils.h"
#include "quantization/w8a8/fp8/common.cuh"
#include "core/batch_invariant.hpp"

// TODO(rasmith): The kernels in this file are susceptible to integer overflow
// issues, do not take strides, and are unable to handle PyTorch tensors that
// return is_contiguous() as False (the tensors may actually be contiguous
// in memory).
//
// However, it may be possible to fix these kernels to handle both issues.

#if defined(__HIPCC__) && \
    (defined(__gfx90a__) || defined(__gfx942__) || defined(__gfx950__))
  #define __HIP__GFX9__
#endif

// Combined RDNA macro (gfx11 + gfx12) - both use 32-wide wavefronts
#if defined(__GFX11__) || defined(__GFX12__)
  #define __HIP__GFX1X__
#endif

#if defined(__HIPCC__) && (defined(__gfx942__) || defined(__gfx950__))
  #define __HIP__MI3XX__
#endif

#if defined(__gfx950__)
  #define LDS_SIZE 160 * 1024
#else
  #define LDS_SIZE 64 * 1024
#endif

int get_lds_size() {
  static const int result = [] {
    const auto* dprops = at::cuda::getCurrentDeviceProperties();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx95") == std::string::npos ? 64 * 1024
                                                          : 160 * 1024;
  }();
  return result;
}

bool on_gfx1x() {
  static const bool result = [] {
    const auto* dprops = at::cuda::getCurrentDeviceProperties();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx11") != std::string::npos ||
           device_arch.find("gfx12") != std::string::npos;
  }();
  return result;
}

bool on_gfx12() {
  static const bool result = [] {
    const auto* dprops = at::cuda::getCurrentDeviceProperties();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx12") != std::string::npos;
  }();
  return result;
}

bool on_gfx1151() {
  static const bool result = [] {
    const auto* dprops = at::cuda::getCurrentDeviceProperties();
    const std::string device_arch = dprops->gcnArchName;
    return device_arch.find("gfx1151") != std::string::npos;
  }();
  return result;
}

// Debug-only selector for tuning the gfx1201 batch-one block-FP8 kernel.
// Every value keeps the production implementation available in the same
// binary, which makes shape sweeps reproducible without rebuilding vLLM.
// Unknown values deliberately fall back to the production configuration.
enum class Gfx12BlockFp8SkinnyConfig {
  P16_Y2_U2,
  P16_Y1_U2,
  P16_Y4_U2,
  P16_Y2_U1,
  P16_Y2_U4,
  P8_Y2_U2,
  P8_Y4_U2,
  P16_Y2_C32_U1,
};

enum class Gfx12BlockFp8SkinnyMtpConfig {
  PRODUCTION,
  P16_Y2_U2,
  P16_Y4_U1,
  P8_Y2_U1,
  P8_Y2_U2,
};

enum class Gfx12PreshuffledPtpcSkinnyConfig {
  AUTO,
  P16_Y2_U2,
  P16_Y4_U2,
  P16_Y4_U1,
  P16_Y2_U4,
  P8_Y4_U2,
  P16_Y8_U1,
  P8_Y8_U1,
  P8_Y8_U2,
  P4_Y8_U2,
  PHYSICAL16_W8,
  PHYSICAL16_W16,
};

// Debug selector for the TP-sharded BF16 vocabulary projection. The default
// preserves the upstream gfx1x kernel; alternatives are compiled into the
// same binary so gfx1201 can be tuned without rebuilding between samples.
enum class Gfx12Bf16LmHeadConfig {
  P16_Y2_U2,
  P16_Y4_U1,
  P16_Y4_U2,
  P16_Y2_U4,
  P16_Y1_U4,
};

Gfx12BlockFp8SkinnyConfig gfx12_block_fp8_skinny_config() {
  static const auto result = [] {
    const char* value = std::getenv("VLLM_ROCM_GFX1201_FP8_SKINNY_CONFIG");
    if (value == nullptr) return Gfx12BlockFp8SkinnyConfig::P16_Y2_U2;
    const std::string config(value);
    if (config == "p16_y1_u2") return Gfx12BlockFp8SkinnyConfig::P16_Y1_U2;
    if (config == "p16_y4_u2") return Gfx12BlockFp8SkinnyConfig::P16_Y4_U2;
    if (config == "p16_y2_u1") return Gfx12BlockFp8SkinnyConfig::P16_Y2_U1;
    if (config == "p16_y2_u4") return Gfx12BlockFp8SkinnyConfig::P16_Y2_U4;
    if (config == "p8_y2_u2") return Gfx12BlockFp8SkinnyConfig::P8_Y2_U2;
    if (config == "p8_y4_u2") return Gfx12BlockFp8SkinnyConfig::P8_Y4_U2;
    if (config == "p16_y2_c32_u1")
      return Gfx12BlockFp8SkinnyConfig::P16_Y2_C32_U1;
    return Gfx12BlockFp8SkinnyConfig::P16_Y2_U2;
  }();
  return result;
}

Gfx12BlockFp8SkinnyMtpConfig gfx12_block_fp8_skinny_mtp_config() {
  static const auto result = [] {
    const char* value =
        std::getenv("VLLM_ROCM_GFX1201_FP8_SKINNY_MTP_CONFIG");
    if (value == nullptr) return Gfx12BlockFp8SkinnyMtpConfig::PRODUCTION;
    const std::string config(value);
    if (config == "p16_y2_u2")
      return Gfx12BlockFp8SkinnyMtpConfig::P16_Y2_U2;
    if (config == "p16_y4_u1")
      return Gfx12BlockFp8SkinnyMtpConfig::P16_Y4_U1;
    if (config == "p8_y2_u1")
      return Gfx12BlockFp8SkinnyMtpConfig::P8_Y2_U1;
    if (config == "p8_y2_u2")
      return Gfx12BlockFp8SkinnyMtpConfig::P8_Y2_U2;
    return Gfx12BlockFp8SkinnyMtpConfig::PRODUCTION;
  }();
  return result;
}

Gfx12PreshuffledPtpcSkinnyConfig
gfx12_preshuffled_ptpc_skinny_config() {
  static const auto result = [] {
    const char* value = std::getenv(
        "VLLM_ROCM_GFX1201_PRESHUFFLED_FP8_SKINNY_CONFIG");
    if (value == nullptr)
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y4_U2;
    const std::string config(value);
    if (config == "auto") return Gfx12PreshuffledPtpcSkinnyConfig::AUTO;
    if (config == "p16_y2_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U2;
    if (config == "p16_y4_u1")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y4_U1;
    if (config == "p16_y2_u4")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U4;
    if (config == "p8_y4_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y4_U2;
    if (config == "p16_y8_u1")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y8_U1;
    if (config == "p8_y8_u1")
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U1;
    if (config == "p8_y8_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U2;
    if (config == "p4_y8_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P4_Y8_U2;
    if (config == "physical16_w8")
      return Gfx12PreshuffledPtpcSkinnyConfig::PHYSICAL16_W8;
    if (config == "physical16_w16")
      return Gfx12PreshuffledPtpcSkinnyConfig::PHYSICAL16_W16;
    return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y4_U2;
  }();
  return result;
}

Gfx12PreshuffledPtpcSkinnyConfig gfx12_row_major_ptpc_skinny_config() {
  static const auto result = [] {
    const char* value =
        std::getenv("VLLM_ROCM_GFX1201_ROW_MAJOR_FP8_SKINNY_CONFIG");
    if (value == nullptr)
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U2;
    const std::string config(value);
    if (config == "p16_y4_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y4_U2;
    if (config == "p16_y4_u1")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y4_U1;
    if (config == "p16_y2_u4")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U4;
    if (config == "p8_y4_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y4_U2;
    if (config == "p16_y8_u1")
      return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y8_U1;
    if (config == "p8_y8_u1")
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U1;
    if (config == "p8_y8_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U2;
    if (config == "p4_y8_u2")
      return Gfx12PreshuffledPtpcSkinnyConfig::P4_Y8_U2;
    // physical16 values are deliberately not accepted: those kernels require
    // AITER's offline-preshuffled allocation and would misinterpret an
    // ordinary contiguous [N,K] checkpoint.
    return Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U2;
  }();
  return result;
}

bool gfx12_block_fp8_skinny_scale_dedup() {
  static const bool result = [] {
    const char* value =
        std::getenv("VLLM_ROCM_GFX1201_FP8_SKINNY_SCALE_DEDUP");
    if (value == nullptr) return false;
    const std::string enabled(value);
    return enabled == "1" || enabled == "true" || enabled == "True";
  }();
  return result;
}

Gfx12Bf16LmHeadConfig gfx12_bf16_lm_head_config() {
  static const auto result = [] {
    const char* value = std::getenv("VLLM_ROCM_GFX1201_BF16_LM_HEAD_CONFIG");
    if (value == nullptr) return Gfx12Bf16LmHeadConfig::P16_Y2_U2;
    const std::string config(value);
    if (config == "p16_y4_u1") return Gfx12Bf16LmHeadConfig::P16_Y4_U1;
    if (config == "p16_y4_u2") return Gfx12Bf16LmHeadConfig::P16_Y4_U2;
    if (config == "p16_y2_u4") return Gfx12Bf16LmHeadConfig::P16_Y2_U4;
    if (config == "p16_y1_u4") return Gfx12Bf16LmHeadConfig::P16_Y1_U4;
    return Gfx12Bf16LmHeadConfig::P16_Y2_U2;
  }();
  return result;
}

#if defined(NDEBUG)
  #undef NDEBUG
  #include <assert.h>
  #define UNREACHABLE_CODE assert(false);
  #define NDEBUG
#else
  #define UNREACHABLE_CODE assert(false);
#endif

template <typename T>
struct scalar {};

template <typename T>
struct scalar2 {};

template <typename T>
__device__ __forceinline__ float2 __s22float2(T v);

template <typename T>
__device__ __forceinline__ T __float2s(float v);

template <typename T>
__device__ __forceinline__ T __float22s2_rn(float2 v);

// Definitions and cvt functions for fp16
template <>
struct scalar<c10::Half> {
  using type = half;
};

template <>
struct scalar2<c10::Half> {
  using type = __half2;
};

template <>
__device__ __forceinline__ half __float2s(float v) {
  return __float2half(v);
}

template <>
__device__ __forceinline__ float2 __s22float2(__half2 v) {
  return __half22float2(v);
}

template <>
__device__ __forceinline__ __half2 __float22s2_rn(float2 v) {
  return __float22half2_rn(v);
}

// Definitions and cvt functions for bf16
template <>
struct scalar<c10::BFloat16> {
  using type = __hip_bfloat16;
};

template <>
struct scalar2<c10::BFloat16> {
  using type = __hip_bfloat162;
};

template <>
__device__ __forceinline__ __hip_bfloat16 __float2s(float v) {
  return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ float2 __s22float2(__hip_bfloat162 v) {
  return __bfloat1622float2(v);
}

template <>
__device__ __forceinline__ __hip_bfloat162 __float22s2_rn(float2 v) {
  return __float22bfloat162_rn(v);
}

template <typename T>
__device__ __forceinline__ T loadnt(const T* addr) {
  return __builtin_nontemporal_load(addr);
}

__device__ __forceinline__ float4 load_ntmprl(const float4* addr) {
  auto addr_alias = reinterpret_cast<const float*>(addr);
  auto dat0 = loadnt(addr_alias);
  auto dat1 = loadnt(addr_alias + 1);
  auto dat2 = loadnt(addr_alias + 2);
  auto dat3 = loadnt(addr_alias + 3);
  return make_float4(dat0, dat1, dat2, dat3);
}

// TBlock fetches entire rows of A, and entire col of B (K dimension); assume
// N=1 for time being grid is M/A_NUM_ROWS blocks
template <typename scalar_t, int NUM_A_ROWS_PER_BLOCK>
__global__ void LLGemm1_kernel(const scalar_t* in_a, const scalar_t* in_b,
                               scalar_t* out_c, const int K) {
  using scalar2_t = typename scalar2<scalar_t>::type;
  auto af4 = reinterpret_cast<const float4*>(in_a);
  auto bf4 = reinterpret_cast<const scalar2_t*>(in_b);
  auto c = reinterpret_cast<scalar2_t*>(out_c);
  __shared__ float red_smem[NUM_A_ROWS_PER_BLOCK][WARP_SIZE];
  const int row_addr = blockIdx.x * NUM_A_ROWS_PER_BLOCK * K / 8;
  const int threadid = threadIdx.x;
  const int warp = threadIdx.x / WARP_SIZE;
  const int lane = threadIdx.x % WARP_SIZE;
  const int num_warps = blockDim.x / WARP_SIZE;
  const int qwarpid = threadid / 16;
  const int qthreadid = threadid % 16;
  float4 rowA_elem4[NUM_A_ROWS_PER_BLOCK];
  scalar2_t colB_elem4x, colB_elem4y, colB_elem4z, colB_elem4w;
  float acc[NUM_A_ROWS_PER_BLOCK];
  scalar2_t acch2;
  scalar2_t oval;

  // As we later use warp shuffle operations, we may have more threads in the
  // block than the actual available data, hence the if guard here.
  if (threadid * 8 < K) {
#pragma unroll
    for (int i = 0; i < NUM_A_ROWS_PER_BLOCK; i++) {
      // rowA_elem4[i] holds 8 * half numbers seen as a single float4.
      rowA_elem4[i] = load_ntmprl(&af4[row_addr + threadid + K / 8 * i]);
    }
    colB_elem4x = bf4[threadid * 4 + 0];
    colB_elem4y = bf4[threadid * 4 + 1];
    colB_elem4z = bf4[threadid * 4 + 2];
    colB_elem4w = bf4[threadid * 4 + 3];
  }

  scalar2_t Af2;
  float2 S;

  auto Ah2ptr = reinterpret_cast<scalar2_t*>(&rowA_elem4);
  scalar2_t* ah2lptr;

#pragma unroll
  for (int i = 0; i < NUM_A_ROWS_PER_BLOCK; i++) {
    // Multiply-add on 8 scalar_t.
    ah2lptr = Ah2ptr + i * 4;
    Af2 = *(ah2lptr);
    acch2 = __hmul2(Af2, colB_elem4x);
    Af2 = *(ah2lptr + 1);
    acch2 = __hfma2(Af2, colB_elem4y, acch2);
    Af2 = *(ah2lptr + 2);
    acch2 = __hfma2(Af2, colB_elem4z, acch2);
    Af2 = *(ah2lptr + 3);
    acch2 = __hfma2(Af2, colB_elem4w, acch2);
    S = __s22float2(acch2);

    // See comment above concerning the if guard.
    acc[i] = (threadid * 8 < K ? S.x + S.y : 0.f);
  }

// all reduce across warp.
#pragma unroll
  for (int mask = WARP_SIZE / 2; mask >= 1; mask /= 2) {
#pragma unroll
    for (int i = 0; i < NUM_A_ROWS_PER_BLOCK; i++) {
      acc[i] += __shfl_xor(acc[i], mask);
    }
  }

  // Warp leaders store the data to shared memory.
  if (lane < NUM_A_ROWS_PER_BLOCK) {
    red_smem[lane][warp] = acc[lane];
  }

  // Make sure the data is in shared memory.
  __syncthreads();

  if (qwarpid < NUM_A_ROWS_PER_BLOCK) {
    acc[qwarpid] = qthreadid < num_warps ? red_smem[qwarpid][qthreadid] : 0.f;
#pragma unroll
    for (int mask = 16 / 2; mask >= 1; mask /= 2) {
      acc[qwarpid] += __shfl_xor(acc[qwarpid], mask);
    }
    float oval2 = __shfl_xor(acc[qwarpid], 16);

    if (lane % 32 == 0) {
      oval = __float22s2_rn<scalar2_t>(make_float2(acc[qwarpid], oval2));
      c[blockIdx.x * NUM_A_ROWS_PER_BLOCK / 2 + qwarpid / 2] = oval;
    }
  }
}

torch::Tensor LLMM1(at::Tensor& in_a, at::Tensor& in_b,
                    const int64_t rows_per_block) {
  auto M = in_a.size(0);
  auto K = in_a.size(1);
  auto N = in_b.size(0);

  TORCH_CHECK(N == 1, "Row number of activation tensor must be 1.");
  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(in_b.dtype() == torch::kFloat16 ||
              in_b.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N, M}, torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  // NUM_TREADS need to be a multiple of WARP_SIZE, as we are using warp shuffle
  // operations.
  const int NUM_THREADS =
      max(rows_per_block * 16,
          K * 2 / 16 % WARP_SIZE == 0
              ? K * 2 / 16
              : K * 2 / 16 + (WARP_SIZE - K * 2 / 16 % WARP_SIZE));

  int NUM_BLOCKS = M / rows_per_block;

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_b));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  // call the kernel function...
  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "LLGemm1", [&] {
    auto a_ptr = in_a.data_ptr<scalar_t>();
    auto b_ptr = in_b.data_ptr<scalar_t>();
    auto c_ptr = out_c.data_ptr<scalar_t>();
    if (rows_per_block == 2) {
      LLGemm1_kernel<scalar_t, 2>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 4) {
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 8) {
      LLGemm1_kernel<scalar_t, 8>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else if (rows_per_block == 16) {
      LLGemm1_kernel<scalar_t, 16>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    } else {
      NUM_BLOCKS = M / 4;
      LLGemm1_kernel<scalar_t, 4>
          <<<NUM_BLOCKS, NUM_THREADS, 0, stream>>>(a_ptr, b_ptr, c_ptr, K);
    }
  });

  return out_c;
}

#if defined(__HIP__GFX9__) && !defined(__HIP__GFX1X__)
  #define DOT2C(V0, V2, V3)                                          \
    if constexpr (std::is_same_v<scalar_t, half>) {                  \
      asm("v_dot2c_f32_f16 %0, %2, %3"                               \
          : "=v"(V0)                                                 \
          : "0"(V0), "v"(V2), "v"(V3));                              \
    } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) { \
      float2 s = __bfloat1622float2(*((__hip_bfloat162*)(&(V2)))) *  \
                 __bfloat1622float2(*((__hip_bfloat162*)(&(V3))));   \
      V0 += (s.x + s.y);                                             \
    }
#elif defined(__HIP__GFX1X__)
  // gfx1x: v_dot2_f32_f16 (VOP3-P, dot10-insts, available on gfx11+gfx12)
  #define DOT2C(V0, V2, V3)                                               \
    if constexpr (std::is_same_v<scalar_t, half>) {                       \
      asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(V0) : "v"(V2), "v"(V3)); \
    } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {      \
      float2 s = __bfloat1622float2(*((__hip_bfloat162*)(&(V2)))) *       \
                 __bfloat1622float2(*((__hip_bfloat162*)(&(V3))));        \
      V0 += (s.x + s.y);                                                  \
    }
#endif

// To avoid LLVM silently upcasting to double
__device__ inline unsigned int min__(uint32_t a, uint32_t b) {
  return min(a, b);
}

#if defined(__HIP__GFX9__) || defined(__HIP__GFX1X__)
// This version targets cases where A[] fits LDS capacity
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_hf_sml_(const int K, const int Kbp, const int Kap, const int M,
                     const int Bx, const int By, const scalar_t* B,
                     const scalar_t* __restrict__ A,
                     const scalar_t* __restrict__ BIAS, scalar_t* C,
                     const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE / 2;
  #if defined(__HIP__MI3XX__)
  constexpr bool use_mfma = (std::is_same_v<scalar_t, __hip_bfloat16>);
  #else
  constexpr bool use_mfma = false;
  #endif
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(__bf16)))) __bf16;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };

  //----------------------------------------------------
  // Reserving 64/160 KB of LDS to have 1 WG / CU
  // Goal is to bring the activation matrix A to the LDS
  // and use it across the lifetime of the work group
  // TODO: When activation matrix is larger than 64 KB
  //	     then this is not going to work!
  //----------------------------------------------------
  __shared__ scalar_t s[max_lds_len];

  //----------------------------------------------------
  // Fetch the activation matrix to LDS
  // Loop iteration:
  // - Each thread (lane) is fetching 8 elements (A_Chunk)
  // - Each wave will fetch 64*8=> 512 elements
  // - Each WG will fetch 512 * 16 => 8K elements
  // - Then the WG will move to another 8 K elements
  // TODO: Logic below will only work when K is multiple of 8
  //----------------------------------------------------
  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }
  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  //----------------------------------------------------
  // Each wave works on a single column of weight matrix.
  // There are 16 waves per WG, and hence, each WG is
  // working on 16 columns of weight matrix. Moreover,
  // we tile in column direction by YTILE, so when YTILE=1
  // the above math is right, however, when YTILE=2 then
  // each wave  will be working on 2 columns and WG will
  // be working on 32 columns.
  //
  // Top level loop that makes WGs persistent!
  // - WGs iterates across columns of weight matrix
  // - Each wave within WG works on a given column(s)
  // - After completing first set of columns, WGs start
  //   working on the next set of available columns
  //----------------------------------------------------
  while (m < M) {
    //----------------------------------------------------
    // 'sum' accumulates the matrix A x B computation
    // split across 64 lanes.
    //
    // YTILE represents how many column of weight matrix
    // are being worked on by each wave.
    //----------------------------------------------------
    float sum[N][YTILE] = {};
    scalar8 sum4[N][YTILE] = {};

    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];
      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; y++)
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
      }

      // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
        }
      }

      // Do the matrix multiplication in interleaved manner
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        for (uint32_t n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (!use_mfma)
              for (uint32_t b = 0; b < A_CHUNK / 2; b++) {
                DOT2C(sum[n][y], bigA[n][k2].f[b], bigB[y][k2].f[b])
              }
            else
              for (uint32_t b = 0; b < A_CHUNK / 4; b++)
                sum4[n][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                    bigA[n][k2].h4[b], bigB[y][k2].h4[b], sum4[n][y], 0, 0, 0);
          }
        }
      }
    }
    __builtin_amdgcn_sched_barrier(0);
    //----------------------------------------------------
    // Final reduction step using shuffle
    //----------------------------------------------------
    if constexpr (!use_mfma) {
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x118, 0xf, 0xf,
                                                1);  // row_shr8
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x114, 0xf, 0xf,
                                                1);  // row_shr4
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x112, 0xf, 0xf,
                                                1);  // row_shr2
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x111, 0xf, 0xf,
                                                1);  // row_shr1
  #if defined(__HIP__GFX9__)
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x142, 0xf, 0xf,
                                                1);  // ROW_BCAST15
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x143, 0xf, 0xf,
                                                1);  // ROW_BCAST31
  #else
          sum[n][y] += __shfl_xor(sum[n][y], 16);
  #endif
        }
      }

      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (std::is_same_v<scalar_t, half>) {
              sum[n][y] += __half2float(biases[n][y]);
            } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
              sum[n][y] += __bfloat162float(biases[n][y]);
            }
            C[m + y + n * M] = __float2s<scalar_t>(sum[n][y]);
          }
        }
      }
    } else {
  #ifdef __HIP__GFX9__
    #pragma unroll
      for (int n = 0; n < N; n++) {
    #pragma unroll
        for (int y = 0; y < YTILE; y++) {
          /*float accm1 = 0;
           for (int i=0; i<64; i++)
              accm1 += __shfl(sum4[n][y][i%4], i);
          sum4[n][y][0] = accm1;*/
          float accm = sum4[n][y][0];
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][1], 0x101, 0xf, 0xf,
                                           1);  // row_shl1
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][2], 0x102, 0xf, 0xf,
                                           1);  // row_shl2
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][3], 0x103, 0xf, 0xf,
                                           1);  // row_shl3
          accm += __builtin_amdgcn_mov_dpp(accm, 0x104, 0xf, 0xf,
                                           1);  // row_shl4
          accm += __builtin_amdgcn_mov_dpp(accm, 0x108, 0xf, 0xf,
                                           1);  // row_shl8
          accm = __builtin_amdgcn_mov_dpp(accm, 0x11f, 0xf, 0xf,
                                          1);  // row_shr15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x142, 0xf, 0xf,
                                           1);  // ROW_BCAST15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x143, 0xf, 0xf,
                                           1);  // ROW_BCAST31

          sum4[n][y][0] = accm;
        }
      }
      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            sum4[n][y][0] += __bfloat162float(biases[n][y]);
            C[m + y + n * M] = __float2bfloat16(sum4[n][y][0]);
          }
        }
      }
  #endif  // __HIP__GFX9__ (MFMA path)
    }
    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void wvSplitK_hf_sml_(const int K, const int Kbp, const int Kap,
                                 const int M, const int Bx, const int By,
                                 const scalar_t* B,
                                 const scalar_t* __restrict__ A,
                                 const scalar_t* __restrict__ BIAS, scalar_t* C,
                                 const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE
}
#endif

#if defined(__HIP__GFX9__) || defined(__HIP__GFX1X__)
// This version targets cases where A[] marginally exceeds LDS capacity
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_hf_(const int K, const int Kbp, const int Kap, const int M,
                 const int Bx, const int By, const scalar_t* B,
                 const scalar_t* __restrict__ A,
                 const scalar_t* __restrict__ BIAS, scalar_t* C,
                 const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE / 2;
  #if defined(__HIP__MI3XX__)
  constexpr bool use_mfma = (std::is_same_v<scalar_t, __hip_bfloat16>);
  #else
  constexpr bool use_mfma = false;
  #endif

  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(__bf16)))) __bf16;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };

  __shared__ scalar_t s[max_lds_len];

  //----------------------------------------------------
  // Computation of columns that need to be committed to memory!
  //----------------------------------------------------
  uint32_t commitColumn[YTILE];
  for (uint32_t i = 0; i < YTILE; i++) {
    commitColumn[i] = 1;
  }

  uint32_t m = (blockIdx.x * _WvPrGrp + threadIdx.y) * YTILE;

  // Check whether there will be fragmentation!
  // This will happen only for the last wave!
  if (m < M && (m + YTILE) >= M) {
    uint32_t startColumn = M - YTILE;
    for (uint32_t i = 0; i < (m - startColumn); i++) {
      commitColumn[i] = 0;
    }
    m = startColumn;
  }

  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }

  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  while (m < M) {
    float sum[N][YTILE] = {};
    scalar8 sum4[N][YTILE] = {};

    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];
      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; y++)
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
      }

      // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          if (k_ + Kap * n < max_lds_len)
            bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
          else
            bigA[n][k2] = *((const bigType*)(&(A[k_ + Kap * n])));
        }
      }

      // Do the matrix multiplication in interleaved manner
      for (uint32_t n = 0; n < N; n++) {
        for (uint32_t k2 = 0; k2 < UNRL; k2++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (!use_mfma)
              for (uint32_t b = 0; b < A_CHUNK / 2; b++) {
                DOT2C(sum[n][y], bigA[n][k2].f[b], bigB[y][k2].f[b])
              }
            else
              for (uint32_t b = 0; b < A_CHUNK / 4; b++)
                sum4[n][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                    bigA[n][k2].h4[b], bigB[y][k2].h4[b], sum4[n][y], 0, 0, 0);
          }
        }
      }
    }

    //----------------------------------------------------
    // Final reduction step using shuffle
    //----------------------------------------------------
    if constexpr (!use_mfma) {
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x118, 0xf, 0xf,
                                                1);  // row_shr8
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x114, 0xf, 0xf,
                                                1);  // row_shr4
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x112, 0xf, 0xf,
                                                1);  // row_shr2
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x111, 0xf, 0xf,
                                                1);  // row_shr1
  #if defined(__HIP__GFX9__)
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x142, 0xf, 0xf,
                                                1);  // ROW_BCAST15
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x143, 0xf, 0xf,
                                                1);  // ROW_BCAST31
  #else
          sum[n][y] += __shfl_xor(sum[n][y], 16);
  #endif
        }
      }

      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              if constexpr (std::is_same_v<scalar_t, half>) {
                sum[n][y] += __half2float(biases[n][y]);
              } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
                sum[n][y] += __bfloat162float(biases[n][y]);
              }
              C[m + y + n * M] = __float2s<scalar_t>(sum[n][y]);
            }
          }
        }
      }
    } else {
  #ifdef __HIP__GFX9__
    #pragma unroll
      for (int n = 0; n < N; n++) {
    #pragma unroll
        for (int y = 0; y < YTILE; y++) {
          // float accm1 = 0;
          // for (int i=0; i<64; i++)
          //    accm1 += __shfl(sum4[n][y][i%4], i);
          float accm = sum4[n][y][0];
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][1], 0x101, 0xf, 0xf,
                                           1);  // row_shl1
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][2], 0x102, 0xf, 0xf,
                                           1);  // row_shl2
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][3], 0x103, 0xf, 0xf,
                                           1);  // row_shl3
          accm += __builtin_amdgcn_mov_dpp(accm, 0x104, 0xf, 0xf,
                                           1);  // row_shl4
          accm += __builtin_amdgcn_mov_dpp(accm, 0x108, 0xf, 0xf,
                                           1);  // row_shl8
          accm = __builtin_amdgcn_mov_dpp(accm, 0x11f, 0xf, 0xf,
                                          1);  // row_shr15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x142, 0xf, 0xf,
                                           1);  // ROW_BCAST15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x143, 0xf, 0xf,
                                           1);  // ROW_BCAST31
          sum4[n][y][0] = accm;
        }
      }
      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              sum4[n][y][0] += __bfloat162float(biases[n][y]);
              C[m + y + n * M] = __float2bfloat16(sum4[n][y][0]);
            }
          }
        }
      }
  #endif  // __HIP__GFX9__ (MFMA path)
    }

    m += CuCount * _WvPrGrp * YTILE;

    // Check whether there will be fragmentation!
    // This will happen only for the last wave!
    if (m < M && (m + YTILE) >= M) {
      uint32_t startColumn = M - YTILE;
      for (uint32_t i = 0; i < (m - startColumn); i++) {
        commitColumn[i] = 0;
      }
      m = startColumn;
    }
  }
}

#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void wvSplitK_hf_(const int K, const int Kbp, const int Kap,
                             const int M, const int Bx, const int By,
                             const scalar_t* B, const scalar_t* __restrict__ A,
                             const scalar_t* __restrict__ BIAS, scalar_t* C,
                             const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE
}
#endif

#if defined(__HIP__GFX9__) || defined(__HIP__GFX1X__)
// This version targets big A[] cases, where it is much larger than LDS capacity
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitK_hf_big_(const int K, const int Kbp, const int Kap, const int M,
                     const int Bx, const int By, const scalar_t* B,
                     const scalar_t* __restrict__ A,
                     const scalar_t* __restrict__ BIAS, scalar_t* C,
                     const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE / 2;
  #if defined(__HIP__MI3XX__)
  constexpr bool use_mfma = (std::is_same_v<scalar_t, __hip_bfloat16>);
  #else
  constexpr bool use_mfma = false;
  #endif

  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(__bf16)))) __bf16;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };

  //----------------------------------------------------
  // Reserving 64/160 KB of LDS to have 1 WG / CU
  // Goal is to bring the activation matrix A to the LDS
  // and use it across the lifetime of the work group
  // TODO: When activation matrix is larger than 64 KB
  //	     then this is not going to work!
  //----------------------------------------------------
  __shared__ scalar_t s[max_lds_len];

  //----------------------------------------------------
  // Computation of columns that need to be committed to memory!
  //----------------------------------------------------
  uint32_t commitColumn[YTILE];
  for (uint32_t i = 0; i < YTILE; i++) {
    commitColumn[i] = 1;
  }

  // int _WvPrGrp = mindiv(N, CuCount * YTILE, WvPrGrp);
  if (threadIdx.y >= _WvPrGrp) return;

  //----------------------------------------------------
  // Indexing function into the column of weight matrix B
  // Algorithm does 64 lane k-splitting / wave and uses
  // WG ID and Thread ID to find the index.
  //----------------------------------------------------
  uint32_t m = (blockIdx.x * _WvPrGrp + threadIdx.y) * YTILE;

  // Check whether there will be fragmentation!
  // This will happen only for the last wave!
  if (m < M && (m + YTILE) >= M) {
    uint32_t startColumn = M - YTILE;
    for (uint32_t i = 0; i < (m - startColumn); i++) {
      commitColumn[i] = 0;
    }
    m = startColumn;
  }

  //----------------------------------------------------
  // Fetch the activation matrix to LDS
  // Loop iteration:
  // - Each thread (lane) is fetching 8 elements (A_Chunk)
  // - Each wave will fetch 64*8=> 512 elements
  // - Each WG will fetch 512 * 16 => 8K elements
  // - Then the WG will move to another 8 K elements
  // TODO: Logic below will only work when K is multiple of 8
  //----------------------------------------------------
  #define PCML
  #ifndef PCML
  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
    #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
    #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
    #endif
  }
  __syncthreads();
  #endif

  #define TUC (THRDS * UNRL * A_CHUNK)
  uint32_t kBase = 0;
  // find biggest k size that fits in LDS
  uint32_t kFit = (max_lds_len) / N;
  // kFit = (kFit%TWC==0) ? kFit : (kFit-kFit%TWC+TWC); //round up to multiple
  // of TUC
  kFit = (kFit % TUC == 0)
             ? kFit
             : (kFit - kFit % TUC);  // round up to multiple of TUC
  // if (kFit == 0) kFit = TUC;
  kFit = min__(kFit, Kap);

  //----------------------------------------------------
  // Each wave works on a single column of weight matrix.
  // There are 16 waves per WG, and hence, each WG is
  // working on 16 columns of weight matrix. Moreover,
  // we tile in column direction by YTILE, so when YTILE=1
  // the above math is right, however, when YTILE=2 then
  // each wave  will be working on 2 columns and WG will
  // be working on 32 columns.
  //
  // Top level loop that makes WGs persistent!
  // - WGs iterates across columns of weight matrix
  // - Each wave within WG works on a given column(s)
  // - After completing first set of columns, WGs start
  //   working on the next set of available columns
  //----------------------------------------------------
  #ifdef PCML
  int YW = (YTILE * _WvPrGrp);
  uint32_t Mrndp = (M % YW == 0) ? M : (M - M % YW + YW);
  while (m < Mrndp) {
  #else
  while (m < M) {
  #endif
    //----------------------------------------------------
    // 'sum' accumulates the matrix A x B computation
    // split across 64 lanes.
    //
    // YTILE represents how many column of weight matrix
    // are being worked on by each wave.
    //----------------------------------------------------
    float sum[N][YTILE] = {};
    scalar8 sum4[N][YTILE] = {};

    //----------------------------------------------------
    // Fetch weight matrix B in interleaved K-split!
    // - Each thread (lane) is fetching 8 elements (A_Chunk)
    // - Each wave will fetch 64*8=> 512 elements (1024B)
    // - YTILE represents the number of column being serviced
    //   by wave
    // - Loop for fetching weight matrix (B) are unrolled
    //
    // Fetch activation matrix A from LDS
    // - Loop for fetching activation matrix (A) are unrolled
    //
    // Finally, do the matrix multiplication in an unrolled
    // fashion. This provides lot of food for compiler
    // scheduling.
    //
    // TODO: Logic below will only work when K is multiple of 8
    //----------------------------------------------------
    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];

  #ifdef PCML
      if ((k1 == 0) || (k1 == kBase + kFit)) {  // load next chunk of A[] to LDS
        if (k1 != 0) kBase += kFit;
        __syncthreads();
        for (uint32_t k = 0; k < kFit; k += THRDS * _WvPrGrp * A_CHUNK) {
          uint32_t kOff = k + ((threadIdx.y * THRDS + threadIdx.x) * A_CHUNK);
          if (kBase + kOff >= Kap) break;
          if (kOff >= kFit) break;
          for (uint32_t n = 0; n < N; n++) {
            uint32_t k_in = kBase + n * Kap + kOff;
            uint32_t k_ot = n * kFit + kOff;
    #if defined(__gfx950__)
            __builtin_amdgcn_global_load_lds((int*)(&A[k_in]), (int*)(&s[k_ot]),
                                             16, 0, 0);
    #else
            *((bigType*)(&s[k_ot])) = *((bigType*)(&A[k_in]));
    #endif
          }
        }
        __syncthreads();
      }
      if (m >= M) continue;
  #endif

      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
        for (int y = 0; y < YTILE; y++)
          bigB[y][k2].h8 = (loadnt((scalar8*)(&B_[min__(y + m, M - 1) * Kbp])));
      }

      // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
  #ifdef PCML
          bigA[n][k2] = *((const bigType*)(&(s[k_ - kBase + kFit * n])));
  #else
          if (k_ + Kap * n < max_lds_len)
            bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
          else
            bigA[n][k2] = *((const bigType*)(&(A[k_ + Kap * n])));
  #endif
        }
      }

      // Do the matrix multiplication in interleaved manner
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        for (uint32_t n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if constexpr (!use_mfma)
              for (uint32_t b = 0; b < A_CHUNK / 2; b++) {
                DOT2C(sum[n][y], bigA[n][k2].f[b], bigB[y][k2].f[b])
              }
            else
              for (uint32_t b = 0; b < A_CHUNK / 4; b++)
                sum4[n][y] = __builtin_amdgcn_mfma_f32_4x4x4bf16_1k(
                    bigA[n][k2].h4[b], bigB[y][k2].h4[b], sum4[n][y], 0, 0, 0);
          }
        }
      }
    }

  #ifdef PCML
    if (m >= M) {
      m += CuCount * _WvPrGrp * YTILE;
      kBase = 0;
      continue;
    }
  #endif

    //----------------------------------------------------
    // Final reduction step using shuffle
    //----------------------------------------------------
    if constexpr (!use_mfma) {
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x118, 0xf, 0xf,
                                                1);  // row_shr8
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x114, 0xf, 0xf,
                                                1);  // row_shr4
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x112, 0xf, 0xf,
                                                1);  // row_shr2
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x111, 0xf, 0xf,
                                                1);  // row_shr1
  #if defined(__HIP__GFX9__)
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x142, 0xf, 0xf,
                                                1);  // ROW_BCAST15
          sum[n][y] += __builtin_amdgcn_mov_dpp(sum[n][y], 0x143, 0xf, 0xf,
                                                1);  // ROW_BCAST31
  #else
          sum[n][y] += __shfl_xor(sum[n][y], 16);
  #endif
        }
      }

      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              if constexpr (std::is_same_v<scalar_t, half>) {
                sum[n][y] += __half2float(biases[n][y]);
              } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
                sum[n][y] += __bfloat162float(biases[n][y]);
              }
              C[m + y + n * M] = __float2s<scalar_t>(sum[n][y]);
            }
          }
        }
      }
    } else {
  #ifdef __HIP__GFX9__
    #pragma unroll
      for (int n = 0; n < N; n++) {
    #pragma unroll
        for (int y = 0; y < YTILE; y++) {
          float accm = sum4[n][y][0];
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][1], 0x101, 0xf, 0xf,
                                           1);  // row_shl1
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][2], 0x102, 0xf, 0xf,
                                           1);  // row_shl2
          accm += __builtin_amdgcn_mov_dpp(sum4[n][y][3], 0x103, 0xf, 0xf,
                                           1);  // row_shl3
          accm += __builtin_amdgcn_mov_dpp(accm, 0x104, 0xf, 0xf,
                                           1);  // row_shl4
          accm += __builtin_amdgcn_mov_dpp(accm, 0x108, 0xf, 0xf,
                                           1);  // row_shl8
          accm = __builtin_amdgcn_mov_dpp(accm, 0x11f, 0xf, 0xf,
                                          1);  // row_shr15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x142, 0xf, 0xf,
                                           1);  // ROW_BCAST15
          accm += __builtin_amdgcn_mov_dpp(accm, 0x143, 0xf, 0xf,
                                           1);  // ROW_BCAST31
          sum4[n][y][0] = accm;
        }
      }
      if (threadIdx.x == (THRDS - 1)) {
        scalar_t biases[N][YTILE] = {};
        if (BIAS)
          for (int n = 0; n < N; n++) {
            for (int y = 0; y < YTILE; y++) {
              biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
            }
          }
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            if (commitColumn[y]) {
              sum4[n][y][0] += __bfloat162float(biases[n][y]);
              C[m + y + n * M] = __float2bfloat16(sum4[n][y][0]);
            }
          }
        }
      }
  #endif  // __HIP__GFX9__ (MFMA path)
    }

    m += CuCount * _WvPrGrp * YTILE;
    kBase = 0;

    // Check whether there will be fragmentation!
    // This will happen only for the last wave!
    if (m < M && (m + YTILE) >= M) {
      uint32_t startColumn = M - YTILE;
      for (uint32_t i = 0; i < (m - startColumn); i++) {
        commitColumn[i] = 0;
      }
      m = startColumn;
    }
  }
}
#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N>
__global__ void wvSplitK_hf_big_(const int K, const int Kbp, const int Kap,
                                 const int M, const int Bx, const int By,
                                 const scalar_t* B,
                                 const scalar_t* __restrict__ A,
                                 const scalar_t* __restrict__ BIAS, scalar_t* C,
                                 const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE
}
#endif

// Find the min val of div2 that doesn't increase N/(div1*div2)
int mindiv(int N, int div1, int div2) {
  int nPrRnd = div1 * div2;
  int rnds[13];
  for (int i = 0; i < 13; i++) {
    rnds[i] = (N + nPrRnd - 1) / nPrRnd;
    nPrRnd -= div1;
  }
  for (int i = 12; i >= 0; i--)
    if (rnds[0] == rnds[i]) return (div2 - i);
  return 0;
}

torch::Tensor wvSplitK(const at::Tensor& in_a, const at::Tensor& in_b,
                       const std::optional<at::Tensor>& in_bias,
                       const int64_t CuCount) {
  auto M_in = in_a.size(0);
  auto K_in = in_a.size(1);
  auto N_in = in_b.size(0);
  auto Kap_in = in_a.stride(0);
  auto Kbp_in = in_b.stride(0);
  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(K_in % 8 == 0, "k % 8 == 0");
  TORCH_CHECK(in_a.dtype() == torch::kFloat16 ||
              in_a.dtype() == torch::kBFloat16);

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_b.dtype()).device(in_b.device()));

  dim3 grid(CuCount);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size() / 2;

#define WVSPLITK_CFG(_THRDS, _WVPRGRP, _YTILE, _UNRL, _N)                     \
  {                                                                           \
    dim3 block(_THRDS, _WVPRGRP);                                             \
    int __wvPrGrp = mindiv(M_in, CuCount * _YTILE, _WVPRGRP);                 \
    if ((Kbp_in * N_in <= max_lds_len) && (M_in % _YTILE == 0))               \
      wvSplitK_hf_sml_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, _N>        \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else if (Kbp_in * N_in <= max_lds_len * 1.2)                              \
      wvSplitK_hf_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, _N>            \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
    else                                                                      \
      wvSplitK_hf_big_<fptype, _THRDS, _YTILE, _WVPRGRP, 8, _UNRL, _N>        \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,     \
                                       By_in, af4, bf4, biasf4, c, __wvPrGrp, \
                                       CuCount);                              \
  }

#define WVSPLIT_TILE_CFG(_THRDS, _WVPRGRP, _sYT, __N)     \
  {                                                       \
    bool fit_lds = (Kbp_in * N_in <= max_lds_len);        \
    if (_sYT <= 1)                                        \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 1, 4, __N)           \
    else if ((__N == 1) || (!fit_lds) || (_sYT <= 4 * 2)) \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 2, 2, __N)           \
    else if (_sYT <= 4 * 3)                               \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 3, 2, __N)           \
    else if (__N == 4)                                    \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 1, __N)           \
    else                                                  \
      WVSPLITK_CFG(_THRDS, _WVPRGRP, 4, 2, __N)           \
  }

// WVSPLITK_CFG arguments are: (THRDS, WVPRGRP, YTILE, UNRL, N).
//   THRDS  = wavefront width (32 on GFX11/GFX12, 64 on GFX9)
//   WVPRGRP= waves per group (always 16)
//   YTILE  = output rows per thread tile
//   UNRL   = K-loop unroll factor
//   N      = batch size (passed through from the switch in wvSplitK)
#define WVSPLIT_TILE(_sYT, __N)                                             \
  {                                                                         \
    if (on_gfx1151()) {                                                     \
      bool fit_lds = (Kbp_in * N_in <= max_lds_len);                        \
      if (_sYT <= 1)                                                        \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/1, /*UNRL=*/4, \
                     __N)                                                   \
      else if ((K_in % 1024 == 512) && K_in >= 1536 &&                      \
               (_sYT >= 40 || K_in >= 4096))                                \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/4, /*UNRL=*/1, \
                     __N)                                                   \
      else if (K_in < 1024)                                                 \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/2, /*UNRL=*/4, \
                     __N)                                                   \
      else if (K_in <= 2048 && (__N >= 2 || _sYT <= 26))                    \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/1, /*UNRL=*/4, \
                     __N)                                                   \
      else if (__N >= 2 && !fit_lds)                                        \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/1, /*UNRL=*/4, \
                     __N)                                                   \
      else if (__N == 1)                                                    \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/1, /*UNRL=*/2, \
                     __N)                                                   \
      else                                                                  \
        WVSPLITK_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, /*YTILE=*/1, /*UNRL=*/1, \
                     __N)                                                   \
    } else if (on_gfx12() && __N == 1 && M_in >= 32768) {                  \
      switch (gfx12_bf16_lm_head_config()) {                               \
        case Gfx12Bf16LmHeadConfig::P16_Y4_U1:                             \
          WVSPLITK_CFG(32, 16, 4, 1, __N)                                  \
          break;                                                           \
        case Gfx12Bf16LmHeadConfig::P16_Y4_U2:                             \
          WVSPLITK_CFG(32, 16, 4, 2, __N)                                  \
          break;                                                           \
        case Gfx12Bf16LmHeadConfig::P16_Y2_U4:                             \
          WVSPLITK_CFG(32, 16, 2, 4, __N)                                  \
          break;                                                           \
        case Gfx12Bf16LmHeadConfig::P16_Y1_U4:                             \
          WVSPLITK_CFG(32, 16, 1, 4, __N)                                  \
          break;                                                           \
        case Gfx12Bf16LmHeadConfig::P16_Y2_U2:                             \
        default:                                                           \
          WVSPLITK_CFG(32, 16, 2, 2, __N)                                  \
          break;                                                           \
      }                                                                    \
    } else if (on_gfx1x()) { /* gfx1100/gfx1150/GFX12, wave32 */            \
      WVSPLIT_TILE_CFG(/*THRDS=*/32, /*WVPRGRP=*/16, _sYT, __N)             \
    } else { /* GFX9, wave64 */                                             \
      WVSPLIT_TILE_CFG(/*THRDS=*/64, /*WVPRGRP=*/16, _sYT, __N)             \
    }                                                                       \
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_b.scalar_type(), "wvSplitK", [&] {
    using fptype = typename scalar<scalar_t>::type;
    fptype* af4 = reinterpret_cast<fptype*>(in_a.data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

    // first shoot for biggest tile-size that keeps all simd busy,
    // then cut the active waves to balance their distribution...
    int sYT = (M_in + CuCount * 4 - 1) / (CuCount * 4);

    switch (N_in) {
      case 1:
        WVSPLIT_TILE(sYT, 1)
        break;
      case 2:
        WVSPLIT_TILE(sYT, 2)
        break;
      case 3:
        WVSPLIT_TILE(sYT, 3)
        break;
      case 4:
        WVSPLIT_TILE(sYT, 4)
        break;
      case 5:
        WVSPLIT_TILE(sYT, 5)
        break;
      case 6:
        WVSPLIT_TILE(sYT, 6)
        break;
      case 7:
        WVSPLIT_TILE(sYT, 7)
        break;
      case 8:
        WVSPLIT_TILE(sYT, 8)
        break;
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  return out_c;
}

// This version targets cases skinny where CUs are not filled
// Wave-SplitK is used with reduction done via atomics.
#if defined(__gfx950__)
  #define WVSPLITKRC_1KPASS
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N, int GrpsShrB, int CHUNKK, int DTRMNSTC>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    __attribute__((amdgpu_waves_per_eu(1, 1)))
    wvSplitKrc_(const int actlN, const int K, const int Kap, const int M,
                const int Bx, const int By, const scalar_t* __restrict__ A,
                const scalar_t* __restrict__ B,
                const scalar_t* __restrict__ BIAS, float* glbl, int* cntr,
                scalar_t* C, const int CuCount) {
  constexpr int NTILE = 16;
  constexpr int APAD = 1;
  constexpr int ASTRD = 64;
  constexpr int BPAD = 1;
  constexpr int WVLDS_ = THRDS * A_CHUNK / CHUNKK;
  constexpr int WVLDS = ((WVLDS_ + A_CHUNK * BPAD)) * YTILE;

  constexpr int max_lds_len = LDS_SIZE / 2;

  using scalar16 =
      __attribute__((__vector_size__((A_CHUNK * 2) * sizeof(float)))) float;
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(float)))) float;
  using half4 =
      __attribute__((__vector_size__((A_CHUNK / 2) * sizeof(__bf16)))) __bf16;
  union bigType {
    scalar_t h[A_CHUNK];
    float f[A_CHUNK / 2];
    unsigned int i[A_CHUNK / 2];
    float2 f2[A_CHUNK / 4];
    unsigned long l[A_CHUNK / 4];
    double d[A_CHUNK / 4];
    half4 h4[A_CHUNK / 4];
    scalar8 h8;
  };
  using big4 = __attribute__((__vector_size__(4 * sizeof(bigType)))) __bf16;

  __shared__ scalar_t stg[WvPrGrp * WVLDS / GrpsShrB];
  unsigned int* myStg = (unsigned int*)(&stg[WVLDS * (threadIdx.y / GrpsShrB)]);
  __shared__ scalar_t s[max_lds_len - WvPrGrp * WVLDS / GrpsShrB];

  #ifndef WVSPLITKRC_1KPASS
  constexpr int TUC_ = (THRDS * UNRL * A_CHUNK);
  // find biggest k size that fits padded into LDS
  constexpr uint32_t kFit__ = (max_lds_len - WvPrGrp * WVLDS / GrpsShrB) / N;
  constexpr uint32_t kFit_ = (kFit__ * ASTRD) / (APAD + ASTRD);
  uint32_t kFit = kFit_ - (kFit_ % TUC_);
  uint32_t kfitsPerRdc = (K + kFit - 1) / kFit;

  // find best k split to fill the CUs
  if (((K + kfitsPerRdc * kFit - 1) / (kfitsPerRdc * kFit)) * numCuWithFullK <=
      CuCount)
    while (true) {
      while (kFit > TUC_) {
        uint32_t kFit_ = kFit - TUC_;
        if (((K + (kfitsPerRdc * kFit_ - 1)) / (kfitsPerRdc * kFit_)) *
                numCuWithFullK >
            CuCount)
          break;
        kFit = kFit_;
      }
      if (((K + ((kfitsPerRdc - 1) * kFit - 1)) / ((kfitsPerRdc - 1) * kFit)) *
              numCuWithFullK <=
          CuCount)
        kfitsPerRdc--;
      else
        break;
    }
  #else
  int constexpr kFit = 512 / CHUNKK;
  int constexpr kfitsPerRdc = 1;
  #endif

  bool doRdc = true;  // Assuming (kfitsPerRdc * kFit < K) is always true
  uint32_t numCuWithFullK =
      ((M + (WvPrGrp * YTILE / GrpsShrB) - 1) / (WvPrGrp * YTILE / GrpsShrB));
  uint32_t Mmod = numCuWithFullK * (WvPrGrp * YTILE / GrpsShrB);

  // given above k-split, find this wave's position
  uint32_t kFitPdd = kFit * CHUNKK + ((kFit * CHUNKK) / ASTRD) * APAD;
  uint32_t m0 = (blockIdx.x * WvPrGrp / GrpsShrB) * YTILE;
  uint32_t m1 = ((threadIdx.y % WvPrGrp) / GrpsShrB) * YTILE;
  uint32_t m = (m0 + m1) % Mmod;
  const uint32_t k_str = (m0 / Mmod) * kFit * kfitsPerRdc;
  uint32_t k_end = (m0 / Mmod + 1) * kFit * kfitsPerRdc;
  const uint32_t k_rnd = (K + kFit * kfitsPerRdc - 1) / (kFit * kfitsPerRdc);

  scalar8 sum4[N / NTILE / GrpsShrB][1] = {0};
  bigType bigB_[YTILE / GrpsShrB / CHUNKK][UNRL];
  const uint32_t bLoader = (threadIdx.y % GrpsShrB);
  uint32_t kBase = 0;
  if (k_str >= K) return;
  if (m >= Mmod) return;

  bool noreloada = false;
  constexpr bool FAST_UNSAFE_RDC_INIT = false;

  #ifdef WVSPLITKRC_1KPASS
  // Early glbl init, B[] loading, if 1KPASS
  if constexpr (FAST_UNSAFE_RDC_INIT) {
    if (m + (threadIdx.x % 16) < M)
      if (doRdc)
        if (k_str == 0) {
          int mindx = m + (threadIdx.x % 16);
          int nindx_ = (0 + (threadIdx.x / 16) * 4) + 0 * NTILE +
                       (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
          int adr_ = mindx + M * nindx_ / 4;
          __hip_atomic_store(&cntr[adr_], 0, __ATOMIC_RELAXED,
                             __HIP_MEMORY_SCOPE_AGENT);
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            for (uint32_t j = 0; j < 4; j++) {
              int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                          (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
              int adr = mindx + M * nindx;
              __hip_atomic_store(&glbl[adr], 0, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT);
            }
          }
        }
  }

    // Load first B[] chunk
    #pragma unroll
  for (uint32_t k2 = 0; k2 < UNRL; k2++) {
    uint32_t k = k_str + k2 * THRDS * A_CHUNK;
    uint32_t k_ = k + (threadIdx.x % (THRDS / CHUNKK)) * A_CHUNK;
    const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
    #pragma unroll
    for (uint32_t y = 0; y < YTILE / GrpsShrB; y += CHUNKK)
      bigB_[y / CHUNKK][k2].h8 = (loadnt(
          (scalar8*)(&B_[min__((y + threadIdx.x / (THRDS / CHUNKK)) * GrpsShrB +
                                   bLoader + m,
                               M - 1) *
                         K])));
  }
  {
  #else
  while (m < Mmod) {
  #endif

  #ifndef WVSPLITKRC_1KPASS
    if constexpr (FAST_UNSAFE_RDC_INIT) {
      if (m + (threadIdx.x % 16) < M)
        if (doRdc)
          if (k_str == 0) {
            int mindx = m + (threadIdx.x % 16);
            int nindx_ = (0 + (threadIdx.x / 16) * 4) + 0 * NTILE +
                         (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
            int adr_ = mindx + M * nindx_ / 4;
            __hip_atomic_store(&cntr[adr_], 0, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
            for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
              for (uint32_t j = 0; j < 4; j++) {
                int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                            (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
                int adr = mindx + M * nindx;
                __hip_atomic_store(&glbl[adr], 0, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
              }
            }
          }
    }

  #endif

  #ifndef WVSPLITKRC_1KPASS
    for (uint32_t k1 = k_str; k1 < k_end; k1 += THRDS * A_CHUNK * UNRL) {
  #else
    const uint32_t k1 = k_str;
    {
  #endif
  #ifndef WVSPLITKRC_1KPASS
      const bool reloada = (!noreloada) &&
                           ((k1 == k_str) || (k1 == k_str + kBase + kFit)) &&
                           (k1 < k_end);
      // load next chunk of A[] to LDS
      if (reloada) {
        if (k1 != k_str) kBase += kFit;
        __syncthreads();
  #else
      const bool reloada = (!noreloada) &&
                           ((k1 == k_str) || (k1 == k_str + kBase + kFit)) &&
                           (k1 < k_end);
      if (reloada) {
  #endif
        constexpr int sprdN = 4;
        const uint32_t thrd = threadIdx.x % (THRDS / CHUNKK);

  #ifndef WVSPLITKRC_1KPASS
    #pragma unroll
        for (int k = 0; k < kFit;
             k += (THRDS * (WvPrGrp / sprdN) * A_CHUNK) / CHUNKK) {
  #else
        const unsigned int k = 0;
        {
  #endif
          unsigned int kOff = k + (thrd * A_CHUNK);
          unsigned int kOffcp = min__(K - A_CHUNK, k_str + kOff);
          for (unsigned int n = 0; n < N; n += CHUNKK * sprdN) {
            __builtin_amdgcn_global_load_lds(
                (int*)(&A[min__(Kap * actlN - A_CHUNK,
                                kOffcp + Kap * (n / CHUNKK +
                                                (N / CHUNKK) * (threadIdx.x /
                                                                (64 / CHUNKK)) +
                                                (threadIdx.y % sprdN)))]),
                (int*)(&s[(k +
                           kFitPdd * ((n / CHUNKK) + (threadIdx.y % sprdN)))]),
                16, 0, 0);
          }

          // Stage loaded B[] to LDS for MFMA swizzling...
          for (uint32_t k2 = 0; k2 < UNRL; k2++) {
            uint32_t k = k1 + k2 * THRDS * A_CHUNK;
            uint32_t k_ = k + (threadIdx.x % (THRDS / CHUNKK)) * A_CHUNK;
            const bool oob_k = (k_ >= K);
            for (uint32_t y = 0; y < YTILE / GrpsShrB; y += CHUNKK) {
              uint32_t idx =
                  (threadIdx.x % (THRDS / CHUNKK)) * 4 +
                  ((y + threadIdx.x / (THRDS / CHUNKK)) * GrpsShrB + bLoader) *
                      ((THRDS / CHUNKK + BPAD) * 4);
              // zero out if oob
              *((scalar8*)&myStg[idx]) =
                  (oob_k)  // TODO: ever necessary (y*GrpsShrB+bLoader+m>=M) ?
                      ? 0
                      : bigB_[y / CHUNKK][k2].h8;
            }
          }
        }
      }
    }
  #ifndef WVSPLITKRC_1KPASS
    // Fire load of next B[] chunk...
    if ((k1 + THRDS * A_CHUNK * UNRL < k_end) &&
        (k1 + THRDS * A_CHUNK * UNRL < K))
    #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + THRDS * A_CHUNK * UNRL + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const scalar_t* B_ = &B[min__(k_, K - A_CHUNK)];
    #pragma unroll
        for (uint32_t y = 0; y < YTILE / GrpsShrB; y += CHUNKK)
          bigB_[y / CHUNKK][k2].h8 = (loadnt(
              (scalar8*)(&B_[min__((y + threadIdx.x / (THRDS / CHUNKK)) *
                                           GrpsShrB +
                                       bLoader + m,
                                   M - 1) *
                             K])));
      }
  #endif

    // B[] staging is cooperative across GrpsShrB, so sync here before reading
    // back. This wait is currently inserted by compiler, but not guaranteed.
    asm volatile("s_waitcnt 0");
    __syncthreads();

    // read back B[] swizzled for MFMA...
    bigType bigB[YTILE / CHUNKK][UNRL];
    for (uint32_t k2 = 0; k2 < UNRL; k2++) {
      for (uint32_t y = 0; y < YTILE / CHUNKK; y++) {
        unsigned int idx =
            (threadIdx.x % YTILE) * ((THRDS / CHUNKK + BPAD) * 4) +
            (threadIdx.x / YTILE) * 4 + y * 16;
        bigB[y][k2].h8 = *((scalar8*)&myStg[idx]);
      }
    }

    // rReadback A[] swizzled for MFMA...
    bigType bigA[N / GrpsShrB / CHUNKK][UNRL];
  #pragma unroll
    for (uint32_t k2 = 0; k2 < UNRL; k2++) {
      uint32_t k = k1 + k2 * THRDS * A_CHUNK - kBase - k_str;
  #pragma unroll
      for (uint32_t nt = 0; nt < N / GrpsShrB; nt += NTILE)
  #pragma unroll
        for (uint32_t n = 0; n < NTILE / CHUNKK; n++) {
          uint32_t idxa =
              ((nt + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) % (N / CHUNKK) +
               (threadIdx.x % NTILE)) *
                  kFitPdd +
              ((nt + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) /
               (N / CHUNKK)) *
                  A_CHUNK * (64 / CHUNKK) +
              A_CHUNK * ((threadIdx.x / NTILE) + n * 4) + k;
          bigA[nt / CHUNKK + n][k2] = *((const bigType*)(&(s[idxa])));
        }
    }

    // Do the MFMAs
  #pragma unroll
    for (uint32_t k2 = 0; k2 < UNRL; k2++) {
  #pragma unroll
      for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
  #pragma unroll
        for (uint32_t j = 0; j < YTILE / CHUNKK; j++) {
          if constexpr (std::is_same_v<scalar_t, half>) {
            sum4[nt][0] = __builtin_amdgcn_mfma_f32_16x16x32_f16(
                bigA[nt * (YTILE / CHUNKK) + j][k2].h8, bigB[j][k2].h8,
                sum4[nt][0], 0, 0, 0);
          } else {  // bf16
            sum4[nt][0] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                bigA[nt * (YTILE / CHUNKK) + j][k2].h8, bigB[j][k2].h8,
                sum4[nt][0], 0, 0, 0);
          }
        }
      }
    }
  }

  union flt4 {
    scalar8 s8;
    float2 f2[2];
    float4 f4;
  };
  if (m + (threadIdx.x % 16) < M) {
    int my_cntr;
    int mindx = m + (threadIdx.x % 16);
    int g_mindx = m * 4 + (threadIdx.x % 64);  // coalesced atomic reduction
    scalar_t biases[N / NTILE / GrpsShrB][4] = {};
    // Atomic add the output, read biases
    for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
      int g_nindx =
          (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
      int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
      if (DTRMNSTC) {
        flt4 flt4_ = {.s8 = sum4[nt][0]};
        __hip_atomic_store((float2*)&glbl[g_adr + M * N * (m0 / Mmod)],
                           flt4_.f2[0], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store((float2*)&glbl[g_adr + 2 + M * N * (m0 / Mmod)],
                           flt4_.f2[1], __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
      } else {
        for (uint32_t j = 0; j < 4; j++)
          atomicAdd((&glbl[g_adr + j]), sum4[nt][0][j]);
      }
    }

    __atomic_signal_fence(__ATOMIC_SEQ_CST);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __atomic_signal_fence(__ATOMIC_SEQ_CST);

    int nindx_ = (0 + (threadIdx.x / 16) * 4) + 0 * NTILE +
                 (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
    int adr_ = mindx + M * nindx_ / 4;
    my_cntr = atomicAdd(&cntr[adr_], 1);

    // make sure LDS is free for write out staging
    if (DTRMNSTC) __syncthreads();

    // Update the complete counter
    flt4 vals[N / NTILE / GrpsShrB] = {};
    // If we're the last k-shard, read back the value and convert...
    if (my_cntr + 1 == k_rnd) {
      cntr[adr_] = 0;  // clear for next round
      if constexpr (DTRMNSTC) {
  #pragma unroll
        for (int ks = 0; ks < k_rnd; ks++) {
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            int g_nindx =
                (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
            int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
            __builtin_amdgcn_global_load_lds(
                (float4*)(&glbl[g_adr + M * N * ks]),
                &(((float4*)s)[(threadIdx.y * THRDS) + ks * THRDS * 4 +
                               nt * THRDS * 4 * k_rnd]),
                16, 0, 0);
          }
        }
        if (BIAS)
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            for (uint32_t j = 0; j < 4; j++) {
              int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                          (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
              biases[nt][j] = BIAS[(mindx % Bx) + (nindx % By) * Bx];
            }
          }
        asm volatile("s_waitcnt 0");
        for (int ks = 0; ks < k_rnd; ks++) {
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            float4 eval = ((float4*)s)[(threadIdx.x + threadIdx.y * THRDS) +
                                       ks * THRDS * 4 + nt * THRDS * 4 * k_rnd];
            vals[nt].f4 += eval;
          }
        }
      } else {
        for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
          int g_nindx =
              (nt * NTILE + (N / GrpsShrB) * (threadIdx.y % GrpsShrB)) / 4;
          int g_adr = g_mindx * 4 + 0 + M * g_nindx * 4;
          vals[nt].f4 = *(float4*)(&glbl[g_adr]);
          *(float4*)(&glbl[g_adr]) = {};  // clear out for next round
        }
        if (BIAS)
          for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
            for (uint32_t j = 0; j < 4; j++) {
              int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                          (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
              biases[nt][j] = BIAS[(mindx % Bx) + (nindx % By) * Bx];
            }
          }
      }
      __builtin_amdgcn_sched_barrier(0);
      for (uint32_t nt = 0; nt < N / NTILE / GrpsShrB; nt++) {
        for (uint32_t j = 0; j < 4; j++) {
          int nindx = (j + (threadIdx.x / 16) * 4) + nt * NTILE +
                      (N / GrpsShrB) * (threadIdx.y % GrpsShrB);
          if (nindx < actlN) {
            int adr = mindx + M * nindx;
            if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
              vals[nt].s8[j] += __bfloat162float(biases[nt][j]);
              C[adr] = __float2bfloat16(vals[nt].s8[j]);
            } else {
              vals[nt].s8[j] += __half2float(biases[nt][j]);
              C[adr] = __float2half(vals[nt].s8[j]);
            }
          }
        }
      }
    }

  #ifndef WVSPLITKRC_1KPASS
    m0 += CuCount * WvPrGrp * YTILE / GrpsShrB;
    m = (m0 + m1) % Mmod;
    k_str = (m0 / Mmod) * kFit * kfitsPerRdc;
    k_end = (m0 / Mmod + 1) * kFit * kfitsPerRdc;
    if (k_str >= K) break;
    kBase = 0;
  #endif
  }
}
#else
template <typename scalar_t, int THRDS, int YTILE, int WvPrGrp, int A_CHUNK,
          int UNRL, int N, int GrpsShrB, int CHUNKK, int DTRMNSTC>
__global__ void wvSplitKrc_(const int actlN, const int K, const int Kap,
                            const int M, const int Bx, const int By,
                            const scalar_t* B, const scalar_t* __restrict__ A,
                            const scalar_t* __restrict__ BIAS, float* glbl,
                            int* cntr, scalar_t* C,
                            const int CuCount){UNREACHABLE_CODE}
#endif  // defined(__HIP__GFX9__) TODO: Add NAVI support

torch::Tensor wvSplitKrc(const at::Tensor& in_a, const at::Tensor& in_b,
                         const std::optional<at::Tensor>& in_bias,
                         const int64_t CuCount) {
  int _DTRMNSTC = 1;  // vllm::vllm_is_batch_invariant();

  auto M_in = in_b.size(0);
  auto N_in = in_a.size(0);
  auto K_in = in_b.size(1);
  auto Kap_in = in_a.stride(0);

  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(in_a.dtype() == in_b.dtype());
  TORCH_CHECK(K_in % 8 == 0, "k % 8 == 0");
  TORCH_CHECK(in_a.dtype() == torch::kFloat16 ||
              in_a.dtype() == torch::kBFloat16);

  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));

  auto out_c = torch::empty(
      {N_in, M_in},
      torch::TensorOptions().dtype(in_a.dtype()).device(in_a.device()));

  auto N_p2 = 1U << (32 - __builtin_clz(N_in - 1));

  dim3 grid(CuCount);

  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // const int max_lds_len = get_lds_size() / 2;

  // With 64 Ms per CU (each of 4 SIMDs working on a 16x16 tile),
  // and each working on a 512-shard of K, how many CUs would we need?
  int rndup_cus = ((M_in + 64 - 1) / 64) * ((K_in + 512 - 1) / 512);

  // How many of 4 waves in a group can work on same 16 Ms at same time? First
  // try to maximize this. This reduces the Ms each group works on, i.e.
  // increasing the number of CUs needed.
  int GrpsShrB = min(N_p2 / 16, 4);

  // Given the above, how many CUs would we need?
  int CuNeeded = rndup_cus * GrpsShrB;

  if (CuNeeded > CuCount) throw std::runtime_error("Invalid wvSplitKrc size");

  // Can we increase SplitK by shrinking the K-shared to 256?
  int chunkk = (CuNeeded * 2 <= CuCount) ? 2 : 1;

  static torch::Tensor axl_glbl =
      torch::zeros(
          128 * 1024 * (_DTRMNSTC ? 12 : 1),
          torch::TensorOptions().dtype(torch::kFloat32).device(in_a.device()))
          .detach();
  static torch::Tensor axl_cntr =
      torch::zeros(
          128 * 1024 * (_DTRMNSTC ? 12 : 1) / 4,
          torch::TensorOptions().dtype(torch::kInt).device(in_a.device()))
          .detach();
  auto glbl = axl_glbl.data_ptr<float>();
  auto cntr = axl_cntr.data_ptr<int>();

#define WVSPLITKrc(_N, _GrpsShrB, _CHUNKK)                                     \
  {                                                                            \
    dim3 block(64, 4);                                                         \
    if (_DTRMNSTC)                                                             \
      wvSplitKrc_<fptype, 64, 16, 4, 8, 1, _N, _GrpsShrB, _CHUNKK, 1>          \
          <<<grid, block, 0, stream>>>(N_in, K_in, Kap_in, M_in, Bx_in, By_in, \
                                       af4, bf4, biasf4, glbl, cntr, c,        \
                                       CuCount);                               \
    else                                                                       \
      wvSplitKrc_<fptype, 64, 16, 4, 8, 1, _N, _GrpsShrB, _CHUNKK, 0>          \
          <<<grid, block, 0, stream>>>(N_in, K_in, Kap_in, M_in, Bx_in, By_in, \
                                       af4, bf4, biasf4, glbl, cntr, c,        \
                                       CuCount);                               \
  }

  AT_DISPATCH_REDUCED_FLOATING_TYPES(in_a.scalar_type(), "wvSplitKrc", [&] {
    using fptype = typename scalar<scalar_t>::type;
    const fptype* af4 = reinterpret_cast<const fptype*>(in_a.data_ptr());
    const fptype* bf4 = reinterpret_cast<const fptype*>(in_b.data_ptr());
    const fptype* biasf4 =
        (in_bias.has_value() && in_bias->numel() > 0)
            ? reinterpret_cast<const fptype*>(in_bias->data_ptr())
            : nullptr;
    fptype* c = reinterpret_cast<fptype*>(out_c.data_ptr());

    switch (N_p2) {
      case 16:
        WVSPLITKrc(16, 1, 1) break;
      case 32:
        if (chunkk == 2) WVSPLITKrc(32, 2, 2) else WVSPLITKrc(32, 2, 1) break;
      case 64:
        if (chunkk == 2) WVSPLITKrc(64, 4, 2) else WVSPLITKrc(64, 4, 1) break;
      case 128:
        if (chunkk == 2) WVSPLITKrc(128, 4, 2) else WVSPLITKrc(128, 4, 1) break;
      default:
        throw std::runtime_error(
            "Unsupported N value: " + std::to_string(M_in) + "," +
            std::to_string(K_in) + "," + std::to_string(N_in));
    }
  });
  return out_c;
}

#if defined(__HIP__MI3XX__) || defined(__GFX12__)
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N, bool BLOCK_SCALE = false,
          bool DEDUP_BLOCK_SCALE = false, bool PRESHUFFLED_PTPC = false,
          bool ROW_MAJOR_PTPC = false>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitKQ_hf_sml_(const int K, const int Kap, const int Kbp, const int M,
                      const int Bx, const int By, const fp8_t* B,
                      const fp8_t* __restrict__ A,
                      const scalar_t* __restrict__ BIAS, scalar_t* C,
                      const float* __restrict__ s_A,
                      const float* __restrict__ s_B, const int _WvPrGrp,
                      const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE;
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 4) * sizeof(float)))) float;
  using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
  using intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
  union bigType {
    char f8[A_CHUNK];
    char2 c2[A_CHUNK / 2];
    scalar_t h[A_CHUNK / 2];
    float f[A_CHUNK / 4];
    int i[A_CHUNK / 4];
    long l[A_CHUNK / 8];
    intx4 l2[A_CHUNK / 16];
    scalar8 h8;
  };

  __shared__ fp8_t s[max_lds_len];

  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }
  asm volatile("s_waitcnt vmcnt(0)");
  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  constexpr bool PER_TOKEN_PER_CHANNEL = PRESHUFFLED_PTPC || ROW_MAJOR_PTPC;
  float sA = (BLOCK_SCALE || PER_TOKEN_PER_CHANNEL) ? 1.0f : *s_A;
  float sB = (BLOCK_SCALE || PER_TOKEN_PER_CHANNEL) ? 1.0f : *s_B;

  while (m < M) {
  #ifdef __GFX12__
    // gfx12: per-lane scalar accumulation via v_dot4_f32_fp8_fp8
    float sum[N][YTILE] = {};
  #else
    // gfx9: MFMA accumulation
    scalar8 sum[N][YTILE] = {};
  #endif
    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];

      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const uint32_t logical_k = min__(k_, K - A_CHUNK);
        const fp8_t* B_ = &B[logical_k];
#pragma unroll
        for (uint32_t y = 0; y < YTILE; ++y) {
          const uint32_t logical_m = min__(y + m, M - 1);
          const fp8_t* row;
          if constexpr (PRESHUFFLED_PTPC) {
            // AITER shuffle_weight(..., layout=(16,16)) stores each logical
            // row's 16 adjacent K values contiguously inside a 16x16 block.
            // k_ is A_CHUNK-aligned and this path instantiates A_CHUNK=16.
            const uint64_t shuffled_offset =
                static_cast<uint64_t>(logical_m / 16) * K * 16 +
                static_cast<uint64_t>(logical_k / 32) * 512 +
                static_cast<uint64_t>((logical_k % 32) / 16) * 256 +
                static_cast<uint64_t>(logical_m % 16) * 16;
            row = &B[shuffled_offset];
          } else {
            row = &B_[logical_m * Kbp];
          }
          if constexpr (A_CHUNK == 32) {
            // Clang lowers a 32-byte nontemporal vector load poorly on
            // gfx1201.  Keep the wider scale/dot grouping while issuing the
            // same pair of coalesced 16-byte transactions as the production
            // A_CHUNK=16 kernel.
            bigB[y][k2].l2[0] = loadnt((const intx4*)row);
            bigB[y][k2].l2[1] = loadnt((const intx4*)(row + 16));
          } else {
            bigB[y][k2].h8 = loadnt((const scalar8*)row);
          }
        }
      }

  // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
        }
      }

  // Do the matrix multiplication in interleaved manner
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        const uint32_t scale_k =
            (k1 + k2 * THRDS * A_CHUNK + threadIdx.x * A_CHUNK) / 128;
        const bool valid_scale = scale_k < (K / 128);
        if constexpr (BLOCK_SCALE && DEDUP_BLOCK_SCALE) {
  #ifdef __GFX12__
          // A_CHUNK=16 means every adjacent eight lanes consume the same
          // 128-element scale block.  Let the group leader issue the global
          // load and broadcast it within the wave instead of issuing eight
          // identical loads.  gfx12 launches this kernel with wave32.
          const int lane = threadIdx.x & 31;
          const int scale_leader = lane & ~7;
          const bool leader = (lane & 7) == 0;
          const int k_blocks = K / 128;
          float weight_scales[YTILE] = {};
          if (valid_scale && leader) {
            weight_scales[0] = s_B[(m / 128) * k_blocks + scale_k];
          }
          weight_scales[0] = __shfl(weight_scales[0], scale_leader);
          if constexpr (YTILE == 2) {
            // m is always YTILE-aligned and 128 is divisible by two, so both
            // output rows share one weight-scale row.  Reuse both the load and
            // the scale product below.
            weight_scales[1] = weight_scales[0];
          } else {
    #pragma unroll
            for (int y = 1; y < YTILE; ++y) {
              if (valid_scale && leader) {
                weight_scales[y] =
                    s_B[((m + y) / 128) * k_blocks + scale_k];
              }
              weight_scales[y] = __shfl(weight_scales[y], scale_leader);
            }
          }

    #pragma unroll
          for (uint32_t n = 0; n < N; n++) {
            float activation_scale = 0.0f;
            if (valid_scale && leader) {
              activation_scale = s_A[n * k_blocks + scale_k];
            }
            activation_scale = __shfl(activation_scale, scale_leader);
            float scale_products[YTILE];
            if constexpr (YTILE == 2) {
              scale_products[0] = activation_scale * weight_scales[0];
              scale_products[1] = scale_products[0];
            } else {
    #pragma unroll
              for (int y = 0; y < YTILE; ++y) {
                scale_products[y] = activation_scale * weight_scales[y];
              }
            }
    #pragma unroll
            for (int y = 0; y < YTILE; ++y) {
              if (valid_scale) {
      #pragma unroll
                for (int i = 0; i < A_CHUNK / 4; i++) {
                  const float dot = __builtin_amdgcn_dot4_f32_fp8_fp8(
                      bigA[n][k2].i[i], bigB[y][k2].i[i], 0.0f);
                  sum[n][y] += dot * scale_products[y];
                }
              }
            }
          }
  #endif
        } else {
          for (uint32_t n = 0; n < N; n++) {
  #ifdef __GFX12__
          // gfx12: 4 x dot4 per A_CHUNK=16 bytes (4 FP8 per dot4)
          for (int y = 0; y < YTILE; ++y) {
            if constexpr (BLOCK_SCALE) {
              if (valid_scale) {
                const int k_blocks = K / 128;
                // For YTILE=2, m is even and the two adjacent output rows can
                // never cross a 128-row scale-block boundary.  Spell out the
                // shared row so LLVM can CSE the weight-scale load and scale
                // product across y=0/1 without adding wave shuffles.
                const uint32_t scale_m = YTILE == 2 ? m : m + y;
                const float scale = s_A[n * k_blocks + scale_k] *
                                    s_B[(scale_m / 128) * k_blocks + scale_k];
    #pragma unroll
                for (int i = 0; i < A_CHUNK / 4; i++) {
                  const float dot = __builtin_amdgcn_dot4_f32_fp8_fp8(
                      bigA[n][k2].i[i], bigB[y][k2].i[i], 0.0f);
                  sum[n][y] += dot * scale;
                }
              }
            } else {
    #pragma unroll
              for (int i = 0; i < A_CHUNK / 4; i++) {
                sum[n][y] = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    bigA[n][k2].i[i], bigB[y][k2].i[i], sum[n][y]);
              }
            }
          }
  #else
          // gfx9: MFMA path
          for (int i = 0; i < A_CHUNK; i += 8) {
            for (int y = 0; y < YTILE; ++y) {
              sum[n][y] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                  bigA[n][k2].l[i / 8], bigB[y][k2].l[i / 8], sum[n][y], 0, 0,
                  0);
            }
          }
  #endif
          }
        }
      }
    }

    // Final reduction
  #ifdef __GFX12__
    // gfx12 wave32: DPP row_shr within 16-lane rows + cross-row shuffle
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:8 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:4 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:2 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:1 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        sum[n][y] += __shfl_xor(sum[n][y], 16);
      }
    }
  #else
    // gfx9 MFMA reduction
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        float accm0 = sum[n][y][0];
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][1], 0x101, 0xf, 0xf,
                                          1);  // row_shl1
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][2], 0x102, 0xf, 0xf,
                                          1);  // row_shl2
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][3], 0x103, 0xf, 0xf,
                                          1);  // row_shl3
        accm0 += __shfl_down(accm0, 20);
        accm0 += __shfl_down(accm0, 40);
        sum[n][y][0] = accm0;
      }
    }
  #endif

    const bool writeback_lane =
  #ifdef __GFX12__
        threadIdx.x == (THRDS - 1);
  #else
        threadIdx.x == 0;
  #endif
    if (writeback_lane) {
      scalar_t biases[N][YTILE] = {};
      if (BIAS)
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
          }
        }
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          if (y + m >= M) break;  // To avoid mem access fault.
  #ifdef __GFX12__
          float result = sum[n][y] * sA * sB;
#else
          float result = sum[n][y][0] * sA * sB;
#endif
          if constexpr (PER_TOKEN_PER_CHANNEL) {
            result *= s_A[n] * s_B[m + y];
          }
          if constexpr (std::is_same_v<scalar_t, half>) {
            result += __half2float(biases[n][y]);
          } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
            result += __bfloat162float(biases[n][y]);
          }
          C[m + y + n * M] = __float2s<scalar_t>(result);
        }
      }
    }

    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else   // !defined(__HIP__MI3XX__) && !defined(__GFX12__)
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N, bool BLOCK_SCALE = false,
          bool DEDUP_BLOCK_SCALE = false, bool PRESHUFFLED_PTPC = false,
          bool ROW_MAJOR_PTPC = false>
__global__ void wvSplitKQ_hf_sml_(const int K, const int Kap, const int Kbp,
                                  const int M, const int Bx, const int By,
                                  const fp8_t* B, const fp8_t* __restrict__ A,
                                  const scalar_t* __restrict__ BIAS,
                                  scalar_t* C, const float* __restrict__ s_A,
                                  const float* __restrict__ s_B,
                                  const int _WvPrGrp, const int CuCount) {
  UNREACHABLE_CODE
}
#endif  // defined(__HIP__MI3XX__) || defined(__GFX12__)

#if defined(__HIP__MI3XX__) || defined(__GFX12__)
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N, bool BLOCK_SCALE = false,
          bool DEDUP_BLOCK_SCALE = false, bool PRESHUFFLED_PTPC = false,
          bool ROW_MAJOR_PTPC = false>
__global__ void __launch_bounds__(WvPrGrp* THRDS)
    wvSplitKQ_hf_(const int K, const int Kap, const int Kbp, const int M,
                  const int Bx, const int By, const fp8_t* B,
                  const fp8_t* __restrict__ A,
                  const scalar_t* __restrict__ BIAS, scalar_t* C,
                  const float* __restrict__ s_A, const float* __restrict__ s_B,
                  const int _WvPrGrp, const int CuCount) {
  constexpr int max_lds_len = LDS_SIZE;
  using scalar8 =
      __attribute__((__vector_size__((A_CHUNK / 4) * sizeof(float)))) float;
  using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;
  using intx4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
  union bigType {
    char f8[A_CHUNK];
    char2 c2[A_CHUNK / 2];
    scalar_t h[A_CHUNK / 2];
    float f[A_CHUNK / 4];
    int i[A_CHUNK / 4];
    long l[A_CHUNK / 8];
    intx4 l2[A_CHUNK / 16];
    scalar8 h8;
  };

  __shared__ fp8_t s[max_lds_len];

  for (uint32_t k = (threadIdx.y * THRDS + threadIdx.x) * A_CHUNK;
       k < min__(Kap * N, max_lds_len); k += THRDS * WvPrGrp * A_CHUNK) {
  #if defined(__gfx950__)
    __builtin_amdgcn_global_load_lds((int*)(&A[k]), (int*)(&s[k]), 16, 0, 0);
  #else
    *((bigType*)(&s[k])) = *((bigType*)(&A[k]));
  #endif
  }
  asm volatile("s_waitcnt vmcnt(0)");
  __syncthreads();

  if (threadIdx.y >= _WvPrGrp) return;

  uint32_t m = (blockIdx.x * _WvPrGrp + (threadIdx.y % _WvPrGrp)) * YTILE;

  constexpr bool PER_TOKEN_PER_CHANNEL = PRESHUFFLED_PTPC || ROW_MAJOR_PTPC;
  float sA = (BLOCK_SCALE || PER_TOKEN_PER_CHANNEL) ? 1.0f : *s_A;
  float sB = (BLOCK_SCALE || PER_TOKEN_PER_CHANNEL) ? 1.0f : *s_B;

  while (m < M) {
  #ifdef __GFX12__
    // gfx12: per-lane scalar accumulation via v_dot4_f32_fp8_fp8
    float sum[N][YTILE] = {};
  #else
    // gfx9: MFMA accumulation
    scalar8 sum[N][YTILE] = {};
  #endif
    for (uint32_t k1 = 0; k1 < K; k1 += THRDS * A_CHUNK * UNRL) {
      bigType bigA[N][UNRL] = {};
      bigType bigB[YTILE][UNRL];

      // Fetch the weight matrix from memory!
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        const uint32_t logical_k = min__(k_, K - A_CHUNK);
        const fp8_t* B_ = &B[logical_k];
        for (int y = 0; y < YTILE; ++y) {
          const uint32_t logical_m = min__(y + m, M - 1);
          const fp8_t* row;
          if constexpr (PRESHUFFLED_PTPC) {
            const uint64_t shuffled_offset =
                static_cast<uint64_t>(logical_m / 16) * K * 16 +
                static_cast<uint64_t>(logical_k / 32) * 512 +
                static_cast<uint64_t>((logical_k % 32) / 16) * 256 +
                static_cast<uint64_t>(logical_m % 16) * 16;
            row = &B[shuffled_offset];
          } else {
            row = &B_[logical_m * Kbp];
          }
          if constexpr (A_CHUNK == 32) {
            bigB[y][k2].l2[0] = loadnt((const intx4*)row);
            bigB[y][k2].l2[1] = loadnt((const intx4*)(row + 16));
          } else {
            bigB[y][k2].h8 = loadnt((const scalar8*)row);
          }
        }
      }

  // Fetch activation matrix from either just LDS or from both LDS / memory
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        uint32_t k = k1 + k2 * THRDS * A_CHUNK;
        uint32_t k_ = k + threadIdx.x * A_CHUNK;
        if (k_ >= K) break;
        for (int n = 0; n < N; n++) {
          if (k_ + Kap * n < max_lds_len)
            bigA[n][k2] = *((const bigType*)(&(s[k_ + Kap * n])));
          else
            bigA[n][k2] = *((const bigType*)(&(A[k_ + Kap * n])));
        }
      }

  // Do the matrix multiplication in interleaved manner
  #pragma unroll
      for (uint32_t k2 = 0; k2 < UNRL; k2++) {
        const uint32_t scale_k =
            (k1 + k2 * THRDS * A_CHUNK + threadIdx.x * A_CHUNK) / 128;
        const bool valid_scale = scale_k < (K / 128);
        if constexpr (BLOCK_SCALE && DEDUP_BLOCK_SCALE) {
  #ifdef __GFX12__
          const int lane = threadIdx.x & 31;
          const int scale_leader = lane & ~7;
          const bool leader = (lane & 7) == 0;
          const int k_blocks = K / 128;
          float weight_scales[YTILE] = {};
          if (valid_scale && leader) {
            weight_scales[0] = s_B[(m / 128) * k_blocks + scale_k];
          }
          weight_scales[0] = __shfl(weight_scales[0], scale_leader);
          if constexpr (YTILE == 2) {
            weight_scales[1] = weight_scales[0];
          } else {
    #pragma unroll
            for (int y = 1; y < YTILE; ++y) {
              if (valid_scale && leader) {
                weight_scales[y] =
                    s_B[((m + y) / 128) * k_blocks + scale_k];
              }
              weight_scales[y] = __shfl(weight_scales[y], scale_leader);
            }
          }

    #pragma unroll
          for (uint32_t n = 0; n < N; n++) {
            float activation_scale = 0.0f;
            if (valid_scale && leader) {
              activation_scale = s_A[n * k_blocks + scale_k];
            }
            activation_scale = __shfl(activation_scale, scale_leader);
            float scale_products[YTILE];
            if constexpr (YTILE == 2) {
              scale_products[0] = activation_scale * weight_scales[0];
              scale_products[1] = scale_products[0];
            } else {
    #pragma unroll
              for (int y = 0; y < YTILE; ++y) {
                scale_products[y] = activation_scale * weight_scales[y];
              }
            }
    #pragma unroll
            for (int y = 0; y < YTILE; ++y) {
              if (valid_scale) {
      #pragma unroll
                for (int i = 0; i < A_CHUNK / 4; i++) {
                  const float dot = __builtin_amdgcn_dot4_f32_fp8_fp8(
                      bigA[n][k2].i[i], bigB[y][k2].i[i], 0.0f);
                  sum[n][y] += dot * scale_products[y];
                }
              }
            }
          }
  #endif
        } else {
          for (uint32_t n = 0; n < N; n++) {
  #ifdef __GFX12__
          // gfx12: 4 x dot4 per A_CHUNK=16 bytes (4 FP8 per dot4)
          for (int y = 0; y < YTILE; ++y) {
            if constexpr (BLOCK_SCALE) {
              if (valid_scale) {
                const int k_blocks = K / 128;
                const uint32_t scale_m = YTILE == 2 ? m : m + y;
                const float scale = s_A[n * k_blocks + scale_k] *
                                    s_B[(scale_m / 128) * k_blocks + scale_k];
    #pragma unroll
                for (int i = 0; i < A_CHUNK / 4; i++) {
                  const float dot = __builtin_amdgcn_dot4_f32_fp8_fp8(
                      bigA[n][k2].i[i], bigB[y][k2].i[i], 0.0f);
                  sum[n][y] += dot * scale;
                }
              }
            } else {
    #pragma unroll
              for (int i = 0; i < A_CHUNK / 4; i++) {
                sum[n][y] = __builtin_amdgcn_dot4_f32_fp8_fp8(
                    bigA[n][k2].i[i], bigB[y][k2].i[i], sum[n][y]);
              }
            }
          }
  #else
          // gfx9: MFMA path
          for (int i = 0; i < A_CHUNK; i += 8) {
            for (int y = 0; y < YTILE; ++y) {
              sum[n][y] = __builtin_amdgcn_mfma_f32_16x16x32_fp8_fp8(
                  bigA[n][k2].l[i / 8], bigB[y][k2].l[i / 8], sum[n][y], 0, 0,
                  0);
            }
          }
  #endif
          }
        }
      }
    }

    // Final reduction
  #ifdef __GFX12__
    // gfx12 wave32: DPP row_shr within 16-lane rows + cross-row shuffle
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:8 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:4 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:2 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        asm("s_nop 0\n\tv_add_f32 %0, %2, %3 row_shr:1 bound_ctrl:0 "
            : "=v"(sum[n][y])
            : "0"(sum[n][y]), "v"(sum[n][y]), "v"(sum[n][y]));
        sum[n][y] += __shfl_xor(sum[n][y], 16);
      }
    }
  #else
    // gfx9 MFMA reduction
    for (int n = 0; n < N; n++) {
      for (int y = 0; y < YTILE; y++) {
        float accm0 = sum[n][y][0];
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][1], 0x101, 0xf, 0xf,
                                          1);  // row_shl1
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][2], 0x102, 0xf, 0xf,
                                          1);  // row_shl2
        accm0 += __builtin_amdgcn_mov_dpp(sum[n][y][3], 0x103, 0xf, 0xf,
                                          1);  // row_shl3
        accm0 += __shfl_down(accm0, 20);
        accm0 += __shfl_down(accm0, 40);
        sum[n][y][0] = accm0;
      }
    }
  #endif

    const bool writeback_lane =
  #ifdef __GFX12__
        threadIdx.x == (THRDS - 1);
  #else
        threadIdx.x == 0;
  #endif
    if (writeback_lane) {
      scalar_t biases[N][YTILE] = {};
      if (BIAS)
        for (int n = 0; n < N; n++) {
          for (int y = 0; y < YTILE; y++) {
            biases[n][y] = BIAS[(m + y) % Bx + (n % By) * Bx];
          }
        }
      for (int n = 0; n < N; n++) {
        for (int y = 0; y < YTILE; y++) {
          if (y + m >= M) break;  // To avoid mem access fault.
  #ifdef __GFX12__
          float result = sum[n][y] * sA * sB;
#else
          float result = sum[n][y][0] * sA * sB;
#endif
          if constexpr (PER_TOKEN_PER_CHANNEL) {
            result *= s_A[n] * s_B[m + y];
          }
          if constexpr (std::is_same_v<scalar_t, half>) {
            result += __half2float(biases[n][y]);
          } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {
            result += __bfloat162float(biases[n][y]);
          }
          C[m + y + n * M] = __float2s<scalar_t>(result);
        }
      }
    }

    m += CuCount * _WvPrGrp * YTILE;
  }
}
#else   // !defined(__HIP__MI3XX__) && !defined(__GFX12__)
template <typename scalar_t, typename fp8_t, int THRDS, int YTILE, int WvPrGrp,
          int A_CHUNK, int UNRL, int N, bool BLOCK_SCALE = false,
          bool DEDUP_BLOCK_SCALE = false, bool PRESHUFFLED_PTPC = false,
          bool ROW_MAJOR_PTPC = false>
__global__ void wvSplitKQ_hf_(const int K, const int Kap, const int Kbp,
                              const int M, const int Bx, const int By,
                              const fp8_t* B, const fp8_t* __restrict__ A,
                              const scalar_t* __restrict__ BIAS, scalar_t* C,
                              const float* __restrict__ s_A,
                              const float* __restrict__ s_B, const int _WvPrGrp,
                              const int CuCount) {
  UNREACHABLE_CODE
}
#endif  // defined(__HIP__MI3XX__) || defined(__GFX12__)

// __GFX12__ exists only during the device pass.  Keep the declaration visible
// to the HIP host pass as well so it can emit the launch stubs below.
#if defined(VLLM_ROCM_GFX12X)
// M=1 streamer for AITER's [N/16,K/32,2,16,16] physical weight layout.
// A wave owns one 16-channel output block.  Its two 16-lane halves consume
// the two consecutive K halves of every 16x32 physical tile, so every group
// of 16 lanes issues one contiguous 256-byte weight transaction.  This avoids
// the 256-byte lane-to-lane stride of the logical-row streamer while retaining
// the checkpoint's single preshuffled weight allocation.
template <typename scalar_t, typename fp8_t, int WAVES_PER_BLOCK>
__global__ void __launch_bounds__(WAVES_PER_BLOCK * 32)
    wvSplitKQ_preshuffled_ptpc_physical16_m1_(
        const int K, const int M, const int Bx, const fp8_t* __restrict__ B,
        const fp8_t* __restrict__ A, const scalar_t* __restrict__ BIAS,
        scalar_t* __restrict__ C, const float* __restrict__ s_A,
        const float* __restrict__ s_B) {
  using intx4 = int __attribute__((__vector_size__(4 * sizeof(int))));
  extern __shared__ __align__(16) unsigned char activation_smem_bytes[];
  auto* activation_smem =
      reinterpret_cast<fp8_t*>(activation_smem_bytes);

  const int linear_thread = threadIdx.y * 32 + threadIdx.x;
  const int block_threads = WAVES_PER_BLOCK * 32;
  for (int k = linear_thread * 16; k < K; k += block_threads * 16) {
    *reinterpret_cast<int4*>(&activation_smem[k]) =
        *reinterpret_cast<const int4*>(&A[k]);
  }
  __syncthreads();

  const int lane = threadIdx.x;
  const int n_inner = lane & 15;
  const int k_half = lane >> 4;
  const int n_blocks = M / 16;
  int n_block = blockIdx.x * WAVES_PER_BLOCK + threadIdx.y;
  const int n_block_stride = gridDim.x * WAVES_PER_BLOCK;
  const float activation_scale = s_A[0];

  while (n_block < n_blocks) {
    float sum = 0.0f;
    const uint64_t n_block_base = static_cast<uint64_t>(n_block) * K * 16;
    for (int k_block = 0; k_block < K / 32; ++k_block) {
      const int logical_k = k_block * 32 + k_half * 16;
      const uint64_t weight_offset =
          n_block_base + static_cast<uint64_t>(k_block) * 512 +
          static_cast<uint64_t>(k_half) * 256 + n_inner * 16;
      const intx4 weight =
          loadnt(reinterpret_cast<const intx4*>(&B[weight_offset]));
      const intx4 activation =
          *reinterpret_cast<const intx4*>(&activation_smem[logical_k]);
      sum = __builtin_amdgcn_dot4_f32_fp8_fp8(activation[0], weight[0], sum);
      sum = __builtin_amdgcn_dot4_f32_fp8_fp8(activation[1], weight[1], sum);
      sum = __builtin_amdgcn_dot4_f32_fp8_fp8(activation[2], weight[2], sum);
      sum = __builtin_amdgcn_dot4_f32_fp8_fp8(activation[3], weight[3], sum);
    }

    sum += __shfl_xor(sum, 16);
    if (k_half == 0) {
      const int output_channel = n_block * 16 + n_inner;
      float result = sum * activation_scale * s_B[output_channel];
      if (BIAS != nullptr) {
        if constexpr (std::is_same_v<scalar_t, half>) {
          result += __half2float(BIAS[output_channel % Bx]);
        } else {
          result += __bfloat162float(BIAS[output_channel % Bx]);
        }
      }
      C[output_channel] = __float2s<scalar_t>(result);
    }
    n_block += n_block_stride;
  }
}
#endif  // defined(VLLM_ROCM_GFX12X)

template <bool BLOCK_SCALE, bool DEDUP_BLOCK_SCALE = false,
          bool PRESHUFFLED_PTPC = false, bool ROW_MAJOR_PTPC = false>
void wvSplitKQ_impl(const at::Tensor& in_b, const at::Tensor& in_a,
                    const std::optional<at::Tensor>& in_bias,
                    at::Tensor& out_c, const at::Tensor& scale_a,
                    const at::Tensor& scale_b, const int64_t CuCount) {
  static c10::ScalarType kFp8Type = is_fp8_ocp()
                                        ? c10::ScalarType::Float8_e4m3fn
                                        : c10::ScalarType::Float8_e4m3fnuz;
  auto M_in = in_b.size(0);
  auto K_in = in_b.size(1);
  auto N_in = in_a.size(0);
  auto Kap_in = in_a.stride(0);
  auto Kbp_in = in_b.stride(0);
  auto Bx_in =
      (in_bias.has_value() && in_bias->numel() > 0)
          ? (in_bias->sizes().size() == 2) ? in_bias->size(1) : in_bias->size(0)
          : 1;
  auto By_in = (in_bias.has_value() && in_bias->numel() > 0 &&
                in_bias->sizes().size() == 2)
                   ? in_bias->size(0)
                   : 1;

  TORCH_CHECK(K_in % 16 == 0, "k % 16 == 0");
  TORCH_CHECK(in_a.dtype() == in_b.dtype() && in_a.dtype() == kFp8Type);
  TORCH_CHECK(out_c.dtype() == torch::kFloat16 ||
              out_c.dtype() == torch::kBFloat16);
  if constexpr (BLOCK_SCALE) {
    TORCH_CHECK(on_gfx12(),
                "block-scaled wvSplitKQ is supported only on gfx12xx");
    TORCH_CHECK(K_in % 128 == 0 && M_in % 128 == 0,
                "block-scaled wvSplitKQ requires M and K divisible by 128");
    TORCH_CHECK(scale_a.scalar_type() == torch::kFloat &&
                    scale_b.scalar_type() == torch::kFloat &&
                    scale_a.is_contiguous() && scale_b.is_contiguous(),
                "block scales must be contiguous float32 tensors");
    TORCH_CHECK(scale_a.numel() == N_in * (K_in / 128) &&
                    scale_b.numel() == (M_in / 128) * (K_in / 128),
                "invalid 128x128 block scale shapes");
  }
  if constexpr (PRESHUFFLED_PTPC || ROW_MAJOR_PTPC) {
    TORCH_CHECK(on_gfx12(),
                "per-token/per-channel wvSplitKQ requires gfx12");
    TORCH_CHECK(M_in % 16 == 0 && K_in % 32 == 0,
                "per-token/per-channel wvSplitKQ requires M%16==0 and K%32==0");
    TORCH_CHECK(N_in >= 1 && N_in <= 8,
                "per-token/per-channel wvSplitKQ supports 1 through 8 tokens");
    TORCH_CHECK(in_b.is_contiguous() && in_a.is_contiguous(),
                "per-token/per-channel wvSplitKQ inputs must be contiguous");
    TORCH_CHECK(scale_a.scalar_type() == torch::kFloat &&
                    scale_b.scalar_type() == torch::kFloat &&
                    scale_a.is_contiguous() && scale_b.is_contiguous(),
                "per-token/per-channel wvSplitKQ scales must be contiguous float32");
    TORCH_CHECK(scale_a.numel() == N_in && scale_b.numel() == M_in,
                "per-token/per-channel wvSplitKQ requires per-token/per-channel scales");
  }

  dim3 grid(CuCount);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(in_a));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int max_lds_len = get_lds_size();

#define WVSPLITKQ_IMPL(_THRDS, _WvPrGrp, _YTILEs, _YTILEm, _ACHUNK, _UNRLs,   \
                       _UNRLm, _N)                                            \
  {                                                                            \
    dim3 block(_THRDS, _WvPrGrp);                                              \
    if ((Kap_in * N_in <= max_lds_len) && (M_in % _YTILEs == 0)) {             \
      int __wvPrGrp = min(_WvPrGrp, mindiv(M_in, CuCount * _YTILEs, 16));      \
      wvSplitKQ_hf_sml_<fptype, fp8_t, _THRDS, _YTILEs, _WvPrGrp, _ACHUNK,     \
                        _UNRLs,                                                \
                        _N, BLOCK_SCALE,                                      \
                        DEDUP_BLOCK_SCALE, PRESHUFFLED_PTPC, ROW_MAJOR_PTPC> \
          <<<grid, block, 0, stream>>>(                                      \
          K_in, Kap_in, Kbp_in, M_in, Bx_in, By_in, b_ptr, a_ptr, bias_ptr,    \
          c_ptr, s_a, s_b, __wvPrGrp, CuCount);                                \
    } else {                                                                   \
      int __wvPrGrp = min(_WvPrGrp, mindiv(M_in, CuCount * _YTILEm, 16));      \
      wvSplitKQ_hf_<fptype, fp8_t, _THRDS, _YTILEm, _WvPrGrp, _ACHUNK, _UNRLm, \
                    _N, BLOCK_SCALE, DEDUP_BLOCK_SCALE, PRESHUFFLED_PTPC,       \
                    ROW_MAJOR_PTPC>                                             \
          <<<grid, block, 0, stream>>>(K_in, Kap_in, Kbp_in, M_in, Bx_in,      \
                                       By_in, b_ptr, a_ptr, bias_ptr, c_ptr,   \
                                       s_a, s_b, __wvPrGrp, CuCount);          \
    }                                                                          \
  }

#define WVSPLITKQ_AC(_WvPrGrp, _YTILEs, _YTILEm, _ACHUNK, _UNRLs, _UNRLm, _N) \
  if (on_gfx12())                                                             \
    WVSPLITKQ_IMPL(32, _WvPrGrp, _YTILEs, _YTILEm, _ACHUNK, _UNRLs, _UNRLm,  \
                    _N)                                                        \
  else                                                                        \
    WVSPLITKQ_IMPL(64, _WvPrGrp, _YTILEs, _YTILEm, _ACHUNK, _UNRLs, _UNRLm,  \
                    _N)

#define WVSPLITKQ(_WvPrGrp, _YTILEs, _YTILEm, _UNRLs, _UNRLm, _N) \
  WVSPLITKQ_AC(_WvPrGrp, _YTILEs, _YTILEm, 16, _UNRLs, _UNRLm, _N)

  AT_DISPATCH_REDUCED_FLOATING_TYPES(out_c.scalar_type(), "wvSplitKQ", [&] {
    using fptype = typename scalar<scalar_t>::type;
    auto c_ptr = reinterpret_cast<fptype*>(out_c.data_ptr());
    auto s_a = scale_a.data_ptr<float>();
    auto s_b = scale_b.data_ptr<float>();
    VLLM_DISPATCH_FP8_TYPES(in_a.scalar_type(), "wvSplitKQ", [&] {
      auto a_ptr = in_a.data_ptr<fp8_t>();
      auto b_ptr = in_b.data_ptr<fp8_t>();
      auto bias_ptr = (in_bias.has_value() && in_bias->numel() > 0)
                          ? reinterpret_cast<fptype*>(in_bias->data_ptr())
                          : nullptr;
      switch (N_in) {
        case 1:
          if constexpr (BLOCK_SCALE) {
            switch (gfx12_block_fp8_skinny_config()) {
              case Gfx12BlockFp8SkinnyConfig::P16_Y1_U2:
                WVSPLITKQ(16, 1, 2, 2, 2, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P16_Y4_U2:
                WVSPLITKQ(16, 4, 2, 2, 2, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P16_Y2_U1:
                WVSPLITKQ(16, 2, 2, 1, 2, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P16_Y2_U4:
                WVSPLITKQ(16, 2, 2, 4, 2, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P8_Y2_U2:
                WVSPLITKQ(8, 2, 2, 2, 2, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P8_Y4_U2:
                WVSPLITKQ(8, 4, 2, 2, 2, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P16_Y2_C32_U1:
                WVSPLITKQ_AC(16, 2, 2, 32, 1, 1, 1)
                break;
              case Gfx12BlockFp8SkinnyConfig::P16_Y2_U2:
                WVSPLITKQ(16, 2, 2, 2, 2, 1)
                break;
            }
          } else if constexpr (PRESHUFFLED_PTPC || ROW_MAJOR_PTPC) {
            Gfx12PreshuffledPtpcSkinnyConfig ptpc_config;
            if constexpr (ROW_MAJOR_PTPC) {
              ptpc_config = gfx12_row_major_ptpc_skinny_config();
            } else {
              ptpc_config = gfx12_preshuffled_ptpc_skinny_config();
            }
            if constexpr (PRESHUFFLED_PTPC) {
              if (ptpc_config == Gfx12PreshuffledPtpcSkinnyConfig::AUTO) {
                // Cold-weight sweeps use the same resident-workgroup counts
                // as the production dispatcher.  Select by mathematical
                // shape so any dense FP8 model with a matching projection
                // benefits without a model-name allowlist.
                if ((M_in == 8192 && K_in == 5376) ||
                    (M_in == 21504 && K_in == 5376)) {
                  ptpc_config =
                      Gfx12PreshuffledPtpcSkinnyConfig::PHYSICAL16_W16;
                } else if ((M_in == 5376 && K_in == 4096) ||
                           (M_in == 5376 && K_in == 10752)) {
                  ptpc_config = Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U1;
                } else {
                  ptpc_config = Gfx12PreshuffledPtpcSkinnyConfig::P16_Y8_U1;
                }
              }
            }
            switch (ptpc_config) {
              case Gfx12PreshuffledPtpcSkinnyConfig::AUTO:
                // AUTO is resolved above for preshuffled weights and is not
                // accepted by the independent row-major selector.
                WVSPLITKQ(16, 8, 2, 1, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U2:
                WVSPLITKQ(16, 2, 2, 2, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P16_Y4_U2:
                WVSPLITKQ(16, 4, 2, 2, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P16_Y4_U1:
                WVSPLITKQ(16, 4, 2, 1, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P16_Y2_U4:
                WVSPLITKQ(16, 2, 2, 4, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P8_Y4_U2:
                WVSPLITKQ(8, 4, 2, 2, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P16_Y8_U1:
                WVSPLITKQ(16, 8, 2, 1, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U1:
                WVSPLITKQ(8, 8, 2, 1, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P8_Y8_U2:
                WVSPLITKQ(8, 8, 2, 2, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::P4_Y8_U2:
                WVSPLITKQ(4, 8, 2, 2, 2, 1)
                break;
              case Gfx12PreshuffledPtpcSkinnyConfig::PHYSICAL16_W8: {
                if constexpr (PRESHUFFLED_PTPC) {
                  dim3 physical_block(32, 8);
                  wvSplitKQ_preshuffled_ptpc_physical16_m1_<fptype, fp8_t, 8>
                      <<<grid, physical_block, K_in, stream>>>(
                          K_in, M_in, Bx_in, b_ptr, a_ptr, bias_ptr, c_ptr,
                          s_a, s_b);
                } else {
                  // The physical16 kernel reads the offline-preshuffled weight
                  // layout.  Row-major channelwise checkpoints must retain the
                  // ordinary address calculation even if an administrator
                  // selects a physical16 tuning value globally.
                  WVSPLITKQ(16, 2, 2, 2, 2, 1)
                }
                break;
              }
              case Gfx12PreshuffledPtpcSkinnyConfig::PHYSICAL16_W16: {
                if constexpr (PRESHUFFLED_PTPC) {
                  dim3 physical_block(32, 16);
                  wvSplitKQ_preshuffled_ptpc_physical16_m1_<fptype, fp8_t, 16>
                      <<<grid, physical_block, K_in, stream>>>(
                          K_in, M_in, Bx_in, b_ptr, a_ptr, bias_ptr, c_ptr,
                          s_a, s_b);
                } else {
                  WVSPLITKQ(16, 2, 2, 2, 2, 1)
                }
                break;
              }
            }
          } else {
            WVSPLITKQ(16, 2, 2, 2, 2, 1)
          }
          break;
        case 2:
          WVSPLITKQ(16, 2, 2, 2, 2, 2)
          break;
        case 3:
          if constexpr (BLOCK_SCALE) {
            switch (gfx12_block_fp8_skinny_mtp_config()) {
              case Gfx12BlockFp8SkinnyMtpConfig::P16_Y2_U2:
                WVSPLITKQ(16, 2, 2, 2, 1, 3)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::P16_Y4_U1:
                WVSPLITKQ(16, 4, 2, 1, 1, 3)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::P8_Y2_U1:
                WVSPLITKQ(8, 2, 2, 1, 1, 3)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::P8_Y2_U2:
                WVSPLITKQ(8, 2, 2, 2, 1, 3)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::PRODUCTION:
                WVSPLITKQ(16, 2, 2, 1, 1, 3)
                break;
            }
          } else {
            WVSPLITKQ(16, 2, 2, 1, 1, 3)
          }
          break;
        case 4:
          if constexpr (BLOCK_SCALE) {
            switch (gfx12_block_fp8_skinny_mtp_config()) {
              case Gfx12BlockFp8SkinnyMtpConfig::P16_Y2_U2:
                WVSPLITKQ(16, 2, 2, 2, 1, 4)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::P16_Y4_U1:
                WVSPLITKQ(16, 4, 2, 1, 1, 4)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::P8_Y2_U1:
                WVSPLITKQ(8, 2, 2, 1, 1, 4)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::P8_Y2_U2:
                WVSPLITKQ(8, 2, 2, 2, 1, 4)
                break;
              case Gfx12BlockFp8SkinnyMtpConfig::PRODUCTION:
                WVSPLITKQ(16, 2, 2, 1, 1, 4)
                break;
            }
          } else {
            WVSPLITKQ(16, 2, 2, 1, 1, 4)
          }
          break;
        case 5:
          WVSPLITKQ(16, 2, 2, 1, 1, 5)
          break;
        case 6:
          WVSPLITKQ(16, 2, 2, 1, 1, 6)
          break;
        case 7:
          WVSPLITKQ(16, 2, 2, 1, 1, 7)
          break;
        case 8:
          WVSPLITKQ(16, 2, 2, 1, 1, 8)
          break;
        default:
          throw std::runtime_error(
              "Unsupported N value: " + std::to_string(M_in) + "," +
              std::to_string(K_in) + "," + std::to_string(N_in));
      }
    });
  });
}

void wvSplitKQ(const at::Tensor& in_b, const at::Tensor& in_a,
               const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
               const at::Tensor& scale_a, const at::Tensor& scale_b,
               const int64_t CuCount) {
  wvSplitKQ_impl<false, false>(in_b, in_a, in_bias, out_c, scale_a, scale_b,
                               CuCount);
}

void wvSplitKQBlock(const at::Tensor& in_b, const at::Tensor& in_a,
                    const std::optional<at::Tensor>& in_bias,
                    at::Tensor& out_c, const at::Tensor& scale_a,
                    const at::Tensor& scale_b, const int64_t CuCount) {
  if (on_gfx12() && gfx12_block_fp8_skinny_scale_dedup()) {
    wvSplitKQ_impl<true, true>(in_b, in_a, in_bias, out_c, scale_a, scale_b,
                               CuCount);
  } else {
    wvSplitKQ_impl<true, false>(in_b, in_a, in_bias, out_c, scale_a, scale_b,
                                CuCount);
  }
}

void wvSplitKQPreShuffledPTPC(
    const at::Tensor& in_b, const at::Tensor& in_a,
    const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
    const at::Tensor& scale_a, const at::Tensor& scale_b,
    const int64_t CuCount) {
  wvSplitKQ_impl<false, false, true>(in_b, in_a, in_bias, out_c, scale_a,
                                     scale_b, CuCount);
}

void wvSplitKQRowMajorPTPC(
    const at::Tensor& in_b, const at::Tensor& in_a,
    const std::optional<at::Tensor>& in_bias, at::Tensor& out_c,
    const at::Tensor& scale_a, const at::Tensor& scale_b,
    const int64_t CuCount) {
  wvSplitKQ_impl<false, false, false, true>(
      in_b, in_a, in_bias, out_c, scale_a, scale_b, CuCount);
}

// The following operator is intentionally separate from wvSplitKQBlock and
// wvSplitK. It is an opt-in, exact-shape Qwen3.5/3.6-27B TP2 decode kernel;
// keeping a distinct ABI guarantees that every existing skinny dispatch and
// fallback remains unchanged.
namespace gfx1201_gdn_dual_projection {

constexpr int kK = 5120;
constexpr int kQkvzN = 8192;
constexpr int kBaN = 48;
// These launch/tiling constants belong to the gfx12-only extension target.
[[maybe_unused]] constexpr int kGrid = 32;
[[maybe_unused]] constexpr int kWave = 32;
[[maybe_unused]] constexpr int kWavesPerBlock = 16;
[[maybe_unused]] constexpr int kQTile = 2;
[[maybe_unused]] constexpr int kQUnroll = 2;
[[maybe_unused]] constexpr int kQChunk = 16;
[[maybe_unused]] constexpr int kBaUnroll = 4;
[[maybe_unused]] constexpr int kBaChunk = 8;
constexpr int kBlockK = 128;
[[maybe_unused]] constexpr int kSharedBytes = 64 * 1024;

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
  const float2 product = __bfloat1622float2(lhs2) *
                         __bfloat1622float2(rhs2);
  return product.x + product.y;
}

// __GFX12__ is a device-pass-only compiler macro.  HIP must also see the
// kernel declaration during its host pass in order to emit a callable launch
// stub, so use the target-level CMake definition here.
#if defined(VLLM_ROCM_GFX12X)
// Phase one has the identical reduction order as the production gfx1201
// block-FP8 skinny kernel for M=1/N=8192/K=5120. Phase two reuses LDS and the
// same reduction order as the production BF16 wvSplitK kernel for
// M=1/N=48/K=5120. Only their launch boundary is removed.
__global__ void __launch_bounds__(kWave * kWavesPerBlock)
    kernel(const uint8_t* __restrict__ q_weight,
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

  const int q_activation_offset = linear_thread * kQChunk;
  if (q_activation_offset < kK) {
    *reinterpret_cast<int4x*>(&shared[q_activation_offset]) =
        *reinterpret_cast<const int4x*>(&q_activation[q_activation_offset]);
  }
  asm volatile("s_waitcnt vmcnt(0)");
  __syncthreads();

  int output_row = (blockIdx.x * kWavesPerBlock + wave) * kQTile;
  while (output_row < kQkvzN) {
    float sums[kQTile] = {};

#pragma unroll
    for (int k1 = 0; k1 < kK; k1 += kWave * kQChunk * kQUnroll) {
      int4x activation[kQUnroll] = {};
      int4x weights[kQTile][kQUnroll];

#pragma unroll
      for (int k2 = 0; k2 < kQUnroll; ++k2) {
        const int k = k1 + k2 * kWave * kQChunk + lane * kQChunk;
        activation[k2] = *reinterpret_cast<const int4x*>(&shared[k]);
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
          const float scale =
              activation_scale *
              q_weight_scale[(output_row + y) / kBlockK *
                                 (kK / kBlockK) +
                             scale_k];
#pragma unroll
          for (int packed = 0; packed < kQChunk / 4; ++packed) {
            const int a =
                reinterpret_cast<const int*>(&activation[k2])[packed];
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

  __syncthreads();
  auto* shared_bf16 = reinterpret_cast<__hip_bfloat16*>(shared);
  for (int k = linear_thread * kBaChunk; k < kK;
       k += kWave * kWavesPerBlock * kBaChunk) {
    *reinterpret_cast<int4x*>(&shared_bf16[k]) =
        *reinterpret_cast<const int4x*>(&hidden[k]);
  }
  __syncthreads();

  // wvSplitK uses four active waves for this exact N=48/grid=32 shape.
  if (wave >= 4) return;
  const int ba_row = blockIdx.x * 4 + wave;
  if (ba_row >= kBaN) return;

  float ba_sum = 0.0f;
#pragma unroll
  for (int k1 = 0; k1 < kK; k1 += kWave * kBaChunk * kBaUnroll) {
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
#endif

void check_tensor(const at::Tensor& tensor, at::ScalarType dtype,
                  at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(tensor.is_cuda(), name, " must be on a ROCm device");
  TORCH_CHECK(tensor.scalar_type() == dtype, name, " has the wrong dtype");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(tensor.sizes() == shape, name, " has the wrong shape");
}

}  // namespace gfx1201_gdn_dual_projection

void gfx1201GdnDualProjection(
    const at::Tensor& q_weight, const at::Tensor& q_activation,
    const at::Tensor& q_activation_scale, const at::Tensor& q_weight_scale,
    const at::Tensor& hidden, const at::Tensor& ba_weight,
    at::Tensor& q_output, at::Tensor& ba_output) {
  namespace dual = gfx1201_gdn_dual_projection;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(q_weight));
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(properties->gcnArchName).find("gfx1201") == 0,
              "gfx1201_gdn_dual_projection requires gfx1201");

  dual::check_tensor(q_weight, at::ScalarType::Float8_e4m3fn,
                     {dual::kQkvzN, dual::kK}, "q_weight");
  dual::check_tensor(q_activation, at::ScalarType::Float8_e4m3fn,
                     {1, dual::kK}, "q_activation");
  dual::check_tensor(q_activation_scale, at::kFloat,
                     {1, dual::kK / dual::kBlockK}, "q_activation_scale");
  dual::check_tensor(q_weight_scale, at::kFloat,
                     {dual::kQkvzN / dual::kBlockK,
                      dual::kK / dual::kBlockK},
                     "q_weight_scale");
  dual::check_tensor(hidden, at::kBFloat16, {1, dual::kK}, "hidden");
  dual::check_tensor(ba_weight, at::kBFloat16,
                     {dual::kBaN, dual::kK}, "ba_weight");
  dual::check_tensor(q_output, at::kBFloat16,
                     {1, dual::kQkvzN}, "q_output");
  dual::check_tensor(ba_output, at::kBFloat16,
                     {1, dual::kBaN}, "ba_output");

  const auto device = q_weight.device();
  TORCH_CHECK(q_activation.device() == device &&
                  q_activation_scale.device() == device &&
                  q_weight_scale.device() == device && hidden.device() == device &&
                  ba_weight.device() == device && q_output.device() == device &&
                  ba_output.device() == device,
              "gfx1201_gdn_dual_projection tensors must share one device");

#if defined(VLLM_ROCM_GFX12X)
  const auto stream = at::cuda::getCurrentCUDAStream();
  dual::kernel<<<dim3(dual::kGrid),
                 dim3(dual::kWave, dual::kWavesPerBlock), 0, stream>>>(
      reinterpret_cast<const uint8_t*>(q_weight.data_ptr()),
      reinterpret_cast<const uint8_t*>(q_activation.data_ptr()),
      q_activation_scale.data_ptr<float>(), q_weight_scale.data_ptr<float>(),
      reinterpret_cast<const __hip_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(ba_weight.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(q_output.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(ba_output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false,
              "gfx1201_gdn_dual_projection was not compiled for gfx12");
#endif
}

// Laguna-S TP4 has a fixed BF16 attention projection pair during M=1 decode:
// QKV [2048, 3072] and a per-head gate [12, 3072].  The generic path launches
// wvSplitK twice.  This specialization preserves wvSplitK's QKV tiling and
// reduction order, then distributes the twelve tiny gate rows over twelve
// workgroups.  Both projections reuse the same 6 KiB LDS copy of the input.
namespace gfx1201_laguna_qkv_gate_gemv {

constexpr int kK = 3072;
constexpr int kQkvN = 2048;
constexpr int kGateN = 12;
constexpr int kGrid = 64;
constexpr int kWave = 32;
constexpr int kWavesPerBlock = 16;
constexpr int kQTile = 2;
constexpr int kChunk = 8;
constexpr int kUnroll = 2;

using int4x = int __attribute__((__vector_size__(4 * sizeof(int))));
using float4x = float __attribute__((__vector_size__(4 * sizeof(float))));

#if defined(VLLM_ROCM_GFX12X)
__global__ void __launch_bounds__(kWave * kWavesPerBlock)
    kernel(const __hip_bfloat16* __restrict__ qkv_weight,
           const __hip_bfloat16* __restrict__ gate_weight,
           const __hip_bfloat16* __restrict__ hidden,
           __hip_bfloat16* __restrict__ qkv_output,
           __hip_bfloat16* __restrict__ gate_output) {
  __shared__ __align__(16) __hip_bfloat16 shared_hidden[kK];

  const int lane = threadIdx.x;
  const int wave = threadIdx.y;
  const int linear_thread = wave * kWave + lane;
  for (int k = linear_thread * kChunk; k < kK;
       k += kWave * kWavesPerBlock * kChunk) {
    *reinterpret_cast<int4x*>(&shared_hidden[k]) =
        *reinterpret_cast<const int4x*>(&hidden[k]);
  }
  __syncthreads();

  const int qkv_row = (blockIdx.x * kWavesPerBlock + wave) * kQTile;
  float qkv_sum[kQTile] = {};
#pragma unroll
  for (int k1 = 0; k1 < kK; k1 += kWave * kChunk * kUnroll) {
#pragma unroll
    for (int k2 = 0; k2 < kUnroll; ++k2) {
      const int k = k1 + k2 * kWave * kChunk + lane * kChunk;
      const float4x activation =
          *reinterpret_cast<const float4x*>(&shared_hidden[k]);
#pragma unroll
      for (int y = 0; y < kQTile; ++y) {
        const float4x weight =
            gfx1201_gdn_dual_projection::load_nt(
                reinterpret_cast<const float4x*>(
                    &qkv_weight[(qkv_row + y) * kK + k]));
#pragma unroll
        for (int packed = 0; packed < kChunk / 2; ++packed) {
          qkv_sum[y] += gfx1201_gdn_dual_projection::bf16_dot2(
              activation[packed], weight[packed]);
        }
      }
    }
  }
#pragma unroll
  for (int y = 0; y < kQTile; ++y) {
    qkv_sum[y] = gfx1201_gdn_dual_projection::reduce_wave32(qkv_sum[y]);
    if (lane == kWave - 1) {
      qkv_output[qkv_row + y] = __float2bfloat16(qkv_sum[y]);
    }
  }

  // One additional wave on each of the first twelve workgroups computes one
  // gate row.  Spreading the tail avoids serializing all twelve rows behind a
  // single workgroup while still eliminating the second graph node.
  if (wave != 0 || blockIdx.x >= kGateN) return;
  const int gate_row = blockIdx.x;
  float gate_sum = 0.0f;
#pragma unroll
  for (int k1 = 0; k1 < kK; k1 += kWave * kChunk * kUnroll) {
#pragma unroll
    for (int k2 = 0; k2 < kUnroll; ++k2) {
      const int k = k1 + k2 * kWave * kChunk + lane * kChunk;
      const float4x activation =
          *reinterpret_cast<const float4x*>(&shared_hidden[k]);
      const float4x weight = gfx1201_gdn_dual_projection::load_nt(
          reinterpret_cast<const float4x*>(&gate_weight[gate_row * kK + k]));
#pragma unroll
      for (int packed = 0; packed < kChunk / 2; ++packed) {
        gate_sum += gfx1201_gdn_dual_projection::bf16_dot2(
            activation[packed], weight[packed]);
      }
    }
  }
  gate_sum = gfx1201_gdn_dual_projection::reduce_wave32(gate_sum);
  if (lane == kWave - 1) {
    gate_output[gate_row] = __float2bfloat16(gate_sum);
  }
}
#endif

}  // namespace gfx1201_laguna_qkv_gate_gemv

void gfx1201LagunaQkvGateGemv(const at::Tensor& qkv_weight,
                              const at::Tensor& gate_weight,
                              const at::Tensor& hidden,
                              at::Tensor& qkv_output,
                              at::Tensor& gate_output) {
  namespace fused = gfx1201_laguna_qkv_gate_gemv;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(qkv_weight));
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(properties->gcnArchName).find("gfx1201") == 0,
              "gfx1201_laguna_qkv_gate_gemv requires gfx1201");

  gfx1201_gdn_dual_projection::check_tensor(
      qkv_weight, at::kBFloat16, {fused::kQkvN, fused::kK}, "qkv_weight");
  gfx1201_gdn_dual_projection::check_tensor(
      gate_weight, at::kBFloat16, {fused::kGateN, fused::kK}, "gate_weight");
  gfx1201_gdn_dual_projection::check_tensor(
      hidden, at::kBFloat16, {1, fused::kK}, "hidden");
  gfx1201_gdn_dual_projection::check_tensor(
      qkv_output, at::kBFloat16, {1, fused::kQkvN}, "qkv_output");
  gfx1201_gdn_dual_projection::check_tensor(
      gate_output, at::kBFloat16, {1, fused::kGateN}, "gate_output");
  const auto device = qkv_weight.device();
  TORCH_CHECK(gate_weight.device() == device && hidden.device() == device &&
                  qkv_output.device() == device && gate_output.device() == device,
              "gfx1201_laguna_qkv_gate_gemv tensors must share one device");

#if defined(VLLM_ROCM_GFX12X)
  const auto stream = at::cuda::getCurrentCUDAStream();
  fused::kernel<<<dim3(fused::kGrid),
                  dim3(fused::kWave, fused::kWavesPerBlock), 0, stream>>>(
      reinterpret_cast<const __hip_bfloat16*>(qkv_weight.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(gate_weight.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(qkv_output.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(gate_output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
#else
  TORCH_CHECK(false,
              "gfx1201_laguna_qkv_gate_gemv was not compiled for gfx12");
#endif
}

// Laguna-S uses one BF16 shared expert in every sparse layer.  Under TP4 its
// two input projections both have the exact decode shape [256, 3072] x
// [1, 3072].  The generic path launches wvSplitK twice and then a third
// pointwise SiLU/multiply kernel.  This gfx1201 specialization reads the
// activation into LDS once and produces the gated activation in one launch.
namespace gfx1201_bf16_silu_mul_gemv {

constexpr int kK = 3072;
constexpr int kN = 256;
constexpr int kWave = 32;
constexpr int kWavesPerBlock = 4;
constexpr int kChunk = 8;
constexpr int kUnroll = 4;
constexpr int kGrid = kN / kWavesPerBlock;

#if defined(VLLM_ROCM_GFX12X)
__global__ void __launch_bounds__(kWave * kWavesPerBlock)
    kernel(const __hip_bfloat16* __restrict__ gate_weight,
           const __hip_bfloat16* __restrict__ up_weight,
           const __hip_bfloat16* __restrict__ hidden,
           __hip_bfloat16* __restrict__ output) {
  __shared__ __align__(16) __hip_bfloat16 shared_hidden[kK];

  const int lane = threadIdx.x;
  const int wave = threadIdx.y;
  const int linear_thread = wave * kWave + lane;
  using int4x = int __attribute__((__vector_size__(4 * sizeof(int))));
  using float4x = float __attribute__((__vector_size__(4 * sizeof(float))));

  for (int k = linear_thread * kChunk; k < kK;
       k += kWave * kWavesPerBlock * kChunk) {
    *reinterpret_cast<int4x*>(&shared_hidden[k]) =
        *reinterpret_cast<const int4x*>(&hidden[k]);
  }
  __syncthreads();

  const int row = blockIdx.x * kWavesPerBlock + wave;
  float gate_sum = 0.0f;
  float up_sum = 0.0f;

#pragma unroll
  for (int k1 = 0; k1 < kK; k1 += kWave * kChunk * kUnroll) {
#pragma unroll
    for (int k2 = 0; k2 < kUnroll; ++k2) {
      const int k = k1 + k2 * kWave * kChunk + lane * kChunk;
      const float4x activation =
          *reinterpret_cast<const float4x*>(&shared_hidden[k]);
      const float4x gate =
          __builtin_nontemporal_load(reinterpret_cast<const float4x*>(
              &gate_weight[row * kK + k]));
      const float4x up =
          __builtin_nontemporal_load(reinterpret_cast<const float4x*>(
              &up_weight[row * kK + k]));
#pragma unroll
      for (int packed = 0; packed < kChunk / 2; ++packed) {
        gate_sum += gfx1201_gdn_dual_projection::bf16_dot2(
            activation[packed], gate[packed]);
        up_sum += gfx1201_gdn_dual_projection::bf16_dot2(
            activation[packed], up[packed]);
      }
    }
  }

  gate_sum = gfx1201_gdn_dual_projection::reduce_wave32(gate_sum);
  up_sum = gfx1201_gdn_dual_projection::reduce_wave32(up_sum);
  if (lane == kWave - 1) {
    // Match the ordinary BF16 path's projection boundary before applying
    // SiLU, rather than accidentally turning this into an FP32 MLP.
    const float gate_bf16 =
        __bfloat162float(__float2bfloat16(gate_sum));
    const float up_bf16 = __bfloat162float(__float2bfloat16(up_sum));
    const float silu = gate_bf16 / (1.0f + __expf(-gate_bf16));
    output[row] = __float2bfloat16(silu * up_bf16);
  }
}
#endif

}  // namespace gfx1201_bf16_silu_mul_gemv

torch::Tensor gfx1201Bf16SiluMulGemv(const at::Tensor& gate_weight,
                                     const at::Tensor& up_weight,
                                     const at::Tensor& hidden) {
  namespace fused = gfx1201_bf16_silu_mul_gemv;
  const at::cuda::OptionalCUDAGuard device_guard(device_of(gate_weight));
  const auto* properties = at::cuda::getCurrentDeviceProperties();
  TORCH_CHECK(std::string(properties->gcnArchName).find("gfx1201") == 0,
              "gfx1201_bf16_silu_mul_gemv requires gfx1201");

  gfx1201_gdn_dual_projection::check_tensor(
      gate_weight, at::kBFloat16, {fused::kN, fused::kK}, "gate_weight");
  gfx1201_gdn_dual_projection::check_tensor(
      up_weight, at::kBFloat16, {fused::kN, fused::kK}, "up_weight");
  gfx1201_gdn_dual_projection::check_tensor(
      hidden, at::kBFloat16, {1, fused::kK}, "hidden");
  TORCH_CHECK(gate_weight.device() == up_weight.device() &&
                  gate_weight.device() == hidden.device(),
              "gfx1201_bf16_silu_mul_gemv tensors must share one device");

  auto output = torch::empty(
      {1, fused::kN},
      torch::TensorOptions().dtype(hidden.dtype()).device(hidden.device()));
#if defined(VLLM_ROCM_GFX12X)
  const auto stream = at::cuda::getCurrentCUDAStream();
  fused::kernel<<<dim3(fused::kGrid),
                  dim3(fused::kWave, fused::kWavesPerBlock), 0, stream>>>(
      reinterpret_cast<const __hip_bfloat16*>(gate_weight.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(up_weight.data_ptr()),
      reinterpret_cast<const __hip_bfloat16*>(hidden.data_ptr()),
      reinterpret_cast<__hip_bfloat16*>(output.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return output;
#else
  TORCH_CHECK(false,
              "gfx1201_bf16_silu_mul_gemv was not compiled for gfx12");
#endif
}
