// SPDX-License-Identifier: Apache-2.0
//
// Benchmark-only gfx1201 prototype.  This file is intentionally not part of
// any vLLM CMake target and does not participate in production dispatch.
// `benchmark_rdna4_quick_reduce_fused_ar_rms_group_quant.py` builds it as an
// out-of-tree PyTorch extension.

#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <type_traits>

#include "quickreduce/quick_reduce.h"
#include "quantization/w8a8/fp8/amd/quant_utils.cuh"

namespace qr_fused_prototype {

using quickreduce::int32x4_t;
using quickreduce::nv_bfloat16;

constexpr int kHiddenSize = 5120;
constexpr int kGroupSize = 128;
constexpr int kNumGroups = kHiddenSize / kGroupSize;
constexpr int kPackElements = 8;
constexpr int kPackBytes = 16;
constexpr int kBlockThreads = 256;
constexpr int kAtomStrideBytes = kBlockThreads * kPackBytes;
constexpr int kUsefulAtoms = 3;
constexpr int kWorldSize = 2;
constexpr int kWaveSize = 32;
constexpr float kFp8Max = 448.0f;
constexpr float kQuantEpsilon = 1.0e-10f;

static_assert(kHiddenSize ==
              2 * (kAtomStrideBytes / static_cast<int>(sizeof(nv_bfloat16))) +
                  128 * kPackElements);
static_assert(kHiddenSize % kGroupSize == 0);
static_assert(kGroupSize / kPackElements == 16);

enum class MirrorMode : int64_t {
  kNone = 0,
  kAllReduce = 1,
  kBf16Norm = 2,
};

enum class TileMode : int64_t {
  k32KiB = 32,
  k16KiB = 16,
};

template <int kAtoms>
struct FpCodec {
  static_assert(kAtoms == 8 || kAtoms == 4);
  static_assert(kAtoms % kWorldSize == 0);
  static constexpr int kRankAtoms = kAtoms / kWorldSize;
  static constexpr int kRankTransmittedTileSize =
      kBlockThreads * kRankAtoms * sizeof(int32x4_t);
  static constexpr int kTransmittedTileSize =
      kRankTransmittedTileSize * kWorldSize;

  __device__ __forceinline__ static void send(
      int thread, int32x4_t* __restrict__ destination,
      const int32x4_t* __restrict__ source) {
#pragma unroll
    for (int atom = 0; atom < kRankAtoms; ++atom) {
      __builtin_nontemporal_store(source[atom], destination + thread);
      destination += kBlockThreads;
    }
  }

  __device__ __forceinline__ static void recv(
      int thread, int32x4_t** __restrict__ source,
      int32x4_t* __restrict__ destination) {
#pragma unroll
    for (int atom = 0; atom < kRankAtoms; ++atom) {
      destination[atom] = __builtin_nontemporal_load(*source + thread);
      *source += kBlockThreads;
    }
  }
};

__device__ __forceinline__ float bf16_to_float(nv_bfloat16 value) {
  return __bfloat162float(value);
}

__device__ __forceinline__ nv_bfloat16 float_to_bf16(float value) {
  return __float2bfloat16(value);
}

__device__ __forceinline__ float block_sum_256(float value, int thread) {
  __shared__ float wave_sums[kBlockThreads / kWaveSize];
  const int lane = thread & (kWaveSize - 1);
  const int wave = thread / kWaveSize;

#pragma unroll
  for (int offset = kWaveSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset, kWaveSize);
  }
  if (lane == 0) {
    wave_sums[wave] = value;
  }
  __syncthreads();

  value = (wave == 0 && lane < kBlockThreads / kWaveSize)
              ? wave_sums[lane]
              : 0.0f;
  if (wave == 0) {
#pragma unroll
    for (int offset = kWaveSize / 2; offset > 0; offset >>= 1) {
      value += __shfl_down(value, offset, kWaveSize);
    }
  }
  return value;
}

__device__ __forceinline__ float group_abs_max_16(float value) {
#pragma unroll
  for (int offset = 8; offset > 0; offset >>= 1) {
    const float peer = __shfl_xor(value, offset, 16);
    value = value > peer ? value : peer;
  }
  return value;
}

template <bool kCastBf16ToFp16>
__device__ __forceinline__ void convert_input_pack(int32x4_t* value) {
  if constexpr (kCastBf16ToFp16) {
    const auto* bf16 = reinterpret_cast<const nv_bfloat16*>(value);
    half fp16[kPackElements];
#pragma unroll
    for (int element = 0; element < kPackElements; ++element) {
      fp16[element] = __float2half_rn(bf16_to_float(bf16[element]));
    }
    *value = *reinterpret_cast<const int32x4_t*>(fp16);
  }
}

template <bool kCastBf16ToFp16>
__device__ __forceinline__ nv_bfloat16 reduced_element_as_bf16(
    const int32x4_t& value, int element) {
  if constexpr (kCastBf16ToFp16) {
    const auto* fp16 = reinterpret_cast<const half*>(&value);
    return float_to_bf16(__half2float(fp16[element]));
  } else {
    const auto* bf16 = reinterpret_cast<const nv_bfloat16*>(&value);
    return bf16[element];
  }
}

template <int kAtoms, bool kCastBf16ToFp16, MirrorMode kMirrorMode>
__global__ __launch_bounds__(kBlockThreads, 1) void
quick_reduce_fused_kernel(
    const nv_bfloat16* __restrict__ input,
    const nv_bfloat16* residual,
    const nv_bfloat16* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ quant_output,
    nv_bfloat16* __restrict__ residual_output,
    float* __restrict__ scale_output,
    nv_bfloat16* mirror_output, int rank,
    uint8_t** __restrict__ buffer_list, uint32_t data_offset,
    uint32_t flag_color, int64_t data_size_per_phase, float epsilon) {
  using Codec = FpCodec<kAtoms>;
  using ReduceT =
      std::conditional_t<kCastBf16ToFp16, half, nv_bfloat16>;

  const int thread = threadIdx.x + threadIdx.y * 64;
  uint8_t* rank_buffer = buffer_list[rank];

  // A zero launch color is the graph-capture sentinel used by production
  // QuickReduce.  Allocate a fresh rank-local epoch on every graph replay.
  const bool graph_mode = flag_color == 0;
  __shared__ uint32_t graph_flag_color;
  if (graph_mode) {
    if (thread == 0) {
      constexpr uint32_t kGraphEpochsOffset =
          4 * kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
      auto* graph_epochs =
          reinterpret_cast<uint32_t*>(rank_buffer + kGraphEpochsOffset);
      graph_flag_color = atomicAdd(&graph_epochs[0], 1U) + 1U;
    }
    __syncthreads();
    flag_color = graph_flag_color;
  }

  // The 32-KiB variant exactly mirrors production QuickReduce's kAtoms=8
  // tile.  The 16-KiB variant keeps the same two-shot protocol but uses the
  // smallest even atom count that covers the three useful H=5120 atoms.
  int32x4_t values[kAtoms];
  uint32_t source_offset = thread * sizeof(int32x4_t);
#pragma unroll
  for (int atom = 0; atom < kAtoms; ++atom) {
    if (source_offset < kHiddenSize * sizeof(nv_bfloat16)) {
      values[atom] = *reinterpret_cast<const int32x4_t*>(
          reinterpret_cast<const uint8_t*>(input) + source_offset);
    } else {
      values[atom] = {};
    }
    convert_input_pack<kCastBf16ToFp16>(&values[atom]);
    source_offset += kAtomStrideBytes;
  }

  const uint32_t phase0_data_offset = data_offset;
  const uint32_t phase1_data_offset =
      static_cast<uint32_t>(data_size_per_phase) + data_offset;
  constexpr uint32_t kFlagsBankSize =
      kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
  const uint32_t flags_pair_offset = graph_mode ? 2 * kFlagsBankSize : 0;
  const uint32_t phase0_flags_offset = flags_pair_offset;
  const uint32_t phase1_flags_offset = flags_pair_offset + kFlagsBankSize;

  // Phase 1A: publish the segment owned by each target rank.
#pragma unroll
  for (int target = 0; target < kWorldSize; ++target) {
    auto* send_buffer = reinterpret_cast<int32x4_t*>(
        buffer_list[target] + phase0_data_offset +
        rank * Codec::kRankTransmittedTileSize);
    Codec::send(thread, send_buffer,
                &values[target * Codec::kRankAtoms]);
  }
  __syncthreads();
  if (thread < kWorldSize) {
    const int target = thread;
    auto* flag = reinterpret_cast<uint32_t*>(
        buffer_list[target] + phase0_flags_offset + rank * sizeof(uint32_t));
    quickreduce::set_sync_flag(flag, flag_color);
  }

  // Phase 1B: the owner rank reduces its segment.
  int32x4_t reduced[Codec::kRankAtoms] = {};
  {
    auto* recv_buffer =
        reinterpret_cast<int32x4_t*>(rank_buffer + phase0_data_offset);
    auto* flags =
        reinterpret_cast<uint32_t*>(rank_buffer + phase0_flags_offset);
#pragma unroll
    for (int source_rank = 0; source_rank < kWorldSize; ++source_rank) {
      if (thread == 0) {
        quickreduce::wait_sync_flag(&flags[source_rank], flag_color);
      }
      __syncthreads();
      Codec::recv(thread, &recv_buffer, values);
#pragma unroll
      for (int atom = 0; atom < Codec::kRankAtoms; ++atom) {
        quickreduce::packed_assign_add<ReduceT>(&reduced[atom], &values[atom]);
      }
    }
  }

  // Phase 2A: publish the reduced owner segment to both ranks.
#pragma unroll
  for (int target = 0; target < kWorldSize; ++target) {
    auto* send_buffer = reinterpret_cast<int32x4_t*>(
        buffer_list[target] + phase1_data_offset +
        rank * Codec::kRankTransmittedTileSize);
    Codec::send(thread, send_buffer, reduced);
  }
  __syncthreads();
  if (thread < kWorldSize) {
    const int target = thread;
    auto* flag = reinterpret_cast<uint32_t*>(
        buffer_list[target] + phase1_flags_offset + rank * sizeof(uint32_t));
    quickreduce::set_sync_flag(flag, flag_color);
  }

  // Phase 2B: gather all owner segments back into logical atom order.
  {
    auto* recv_buffer =
        reinterpret_cast<int32x4_t*>(rank_buffer + phase1_data_offset);
    auto* flags =
        reinterpret_cast<uint32_t*>(rank_buffer + phase1_flags_offset);
#pragma unroll
    for (int source_rank = 0; source_rank < kWorldSize; ++source_rank) {
      if (thread == 0) {
        quickreduce::wait_sync_flag(&flags[source_rank], flag_color);
      }
      __syncthreads();
      Codec::recv(thread, &recv_buffer,
                  &values[source_rank * Codec::kRankAtoms]);
    }
  }

  // Fused residual add.  Keep the FP32 sum live across the RMS reduction so
  // normalization observes the unrounded add, while residual_output retains
  // the required BF16 carry.  Only 24 floats/thread are live at H=5120.
  float added[kUsefulAtoms][kPackElements];
  float local_square_sum = 0.0f;
#pragma unroll
  for (int atom = 0; atom < kUsefulAtoms; ++atom) {
    const bool active = atom < 2 || thread < 128;
    if (!active) {
      continue;
    }
    const int element_base = atom * 2048 + thread * kPackElements;
    const auto residual_bits = *reinterpret_cast<const int32x4_t*>(
        residual + element_base);
    const auto* residual_pack =
        reinterpret_cast<const nv_bfloat16*>(&residual_bits);
    nv_bfloat16 residual_out_pack[kPackElements];
    nv_bfloat16 allreduce_out_pack[kPackElements];
#pragma unroll
    for (int element = 0; element < kPackElements; ++element) {
      const nv_bfloat16 ar_bf16 = reduced_element_as_bf16<kCastBf16ToFp16>(
          values[atom], element);
      const float sum =
          bf16_to_float(ar_bf16) + bf16_to_float(residual_pack[element]);
      added[atom][element] = sum;
      local_square_sum += sum * sum;
      residual_out_pack[element] = float_to_bf16(sum);
      allreduce_out_pack[element] = ar_bf16;
    }
    *reinterpret_cast<int32x4_t*>(residual_output + element_base) =
        *reinterpret_cast<const int32x4_t*>(residual_out_pack);
    if constexpr (kMirrorMode == MirrorMode::kAllReduce) {
      // residual was consumed above, so mirror_output may intentionally alias
      // the residual input without changing fused-add semantics.
      *reinterpret_cast<int32x4_t*>(mirror_output + element_base) =
          *reinterpret_cast<const int32x4_t*>(allreduce_out_pack);
    }
  }

  const float block_square_sum = block_sum_256(local_square_sum, thread);
  __shared__ float inverse_rms;
  if (thread == 0) {
    inverse_rms = rsqrtf(block_square_sum / kHiddenSize + epsilon);
  }
  __syncthreads();

  // RMS weight, optional BF16 normalized mirror, 128-element group absmax,
  // and OCP e4m3fn quantization.  Each atom pack belongs to exactly one
  // 16-thread group on gfx1201's 32-lane wavefront.
#pragma unroll
  for (int atom = 0; atom < kUsefulAtoms; ++atom) {
    const bool active = atom < 2 || thread < 128;
    if (!active) {
      continue;
    }
    const int element_base = atom * 2048 + thread * kPackElements;
    const auto weight_bits =
        *reinterpret_cast<const int32x4_t*>(weight + element_base);
    const auto* weight_pack =
        reinterpret_cast<const nv_bfloat16*>(&weight_bits);
    float normalized[kPackElements];
    float local_abs_max = -1.0f;
    nv_bfloat16 bf16_norm_pack[kPackElements];
#pragma unroll
    for (int element = 0; element < kPackElements; ++element) {
      const float value = added[atom][element] * inverse_rms *
                          bf16_to_float(weight_pack[element]);
      normalized[element] = value;
      const float absolute = fabsf(value);
      local_abs_max = local_abs_max > absolute ? local_abs_max : absolute;
      bf16_norm_pack[element] = float_to_bf16(value);
    }
    if constexpr (kMirrorMode == MirrorMode::kBf16Norm) {
      *reinterpret_cast<int32x4_t*>(mirror_output + element_base) =
          *reinterpret_cast<const int32x4_t*>(bf16_norm_pack);
    }

    const float abs_max = group_abs_max_16(local_abs_max);
    // Match per_token_group_quant_fp8(..., eps=1e-10).  A unit scale for an
    // all-zero group produces the same quantized bytes, but not compatible
    // scale metadata for a downstream block-FP8 GEMM.
    const float scale = fmaxf(abs_max, kQuantEpsilon) / kFp8Max;
    const int group_id = atom * 16 + thread / 16;
    if ((thread & 15) == 0) {
      scale_output[group_id] = scale;
    }

    uint64_t packed_fp8 = 0;
#pragma unroll
    for (int element = 0; element < kPackElements; ++element) {
      const float scaled = normalized[element] / scale;
      const float clamped = fmaxf(-kFp8Max, fminf(scaled, kFp8Max));
      const auto quantized =
          vllm::fp8::cvt_c10<c10::Float8_e4m3fn>(clamped);
      packed_fp8 |= static_cast<uint64_t>(quantized.x)
                    << (element * static_cast<int>(sizeof(uint8_t)) * 8);
    }
    *reinterpret_cast<uint64_t*>(quant_output + element_base) = packed_fp8;
  }
}

void check_same_cuda_device(const torch::Tensor& reference,
                            const torch::Tensor& candidate,
                            const char* candidate_name) {
  TORCH_CHECK(candidate.is_cuda(), candidate_name, " must be a CUDA/HIP tensor");
  TORCH_CHECK(candidate.device() == reference.device(), candidate_name,
              " must be on the same device as input");
  TORCH_CHECK(candidate.is_contiguous(), candidate_name, " must be contiguous");
}

void check_bf16_shape(const torch::Tensor& input, const torch::Tensor& tensor,
                      const char* tensor_name) {
  check_same_cuda_device(input, tensor, tensor_name);
  TORCH_CHECK(tensor.scalar_type() == at::ScalarType::BFloat16, tensor_name,
              " must be BF16");
  TORCH_CHECK(tensor.sizes() == input.sizes(), tensor_name,
              " must have shape (1, 5120)");
}

template <int kAtoms, bool kCastBf16ToFp16, MirrorMode kMirrorMode>
void launch(quickreduce::DeviceComms* communicator, const torch::Tensor& input,
            const torch::Tensor& residual, const torch::Tensor& weight,
            torch::Tensor& quant_output, torch::Tensor& residual_output,
            torch::Tensor& scale_output, torch::Tensor& mirror_output,
            float epsilon, hipStream_t stream, uint32_t launch_flag_color) {
  auto* mirror = kMirrorMode == MirrorMode::kNone
                     ? nullptr
                     : reinterpret_cast<nv_bfloat16*>(mirror_output.data_ptr());
  hipLaunchKernelGGL(
      HIP_KERNEL_NAME((quick_reduce_fused_kernel<kAtoms, kCastBf16ToFp16,
                                                 kMirrorMode>)),
      dim3(1), dim3(64, 4), 0, stream,
      reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
      reinterpret_cast<const nv_bfloat16*>(residual.data_ptr()),
      reinterpret_cast<const nv_bfloat16*>(weight.data_ptr()),
      reinterpret_cast<c10::Float8_e4m3fn*>(quant_output.data_ptr()),
      reinterpret_cast<nv_bfloat16*>(residual_output.data_ptr()),
      reinterpret_cast<float*>(scale_output.data_ptr()), mirror,
      communicator->rank, communicator->dbuffer_list,
      communicator->data_offset, launch_flag_color,
      communicator->kMaxProblemSize, epsilon);
}

template <int kAtoms, bool kCastBf16ToFp16>
void dispatch_mirror(quickreduce::DeviceComms* communicator,
                     MirrorMode mirror_mode, const torch::Tensor& input,
                     const torch::Tensor& residual,
                     const torch::Tensor& weight, torch::Tensor& quant_output,
                     torch::Tensor& residual_output,
                     torch::Tensor& scale_output, torch::Tensor& mirror_output,
                     float epsilon, hipStream_t stream,
                     uint32_t launch_flag_color) {
  switch (mirror_mode) {
    case MirrorMode::kNone:
      launch<kAtoms, kCastBf16ToFp16, MirrorMode::kNone>(
          communicator, input, residual, weight, quant_output, residual_output,
          scale_output, mirror_output, epsilon, stream, launch_flag_color);
      return;
    case MirrorMode::kAllReduce:
      launch<kAtoms, kCastBf16ToFp16, MirrorMode::kAllReduce>(
          communicator, input, residual, weight, quant_output, residual_output,
          scale_output, mirror_output, epsilon, stream, launch_flag_color);
      return;
    case MirrorMode::kBf16Norm:
      launch<kAtoms, kCastBf16ToFp16, MirrorMode::kBf16Norm>(
          communicator, input, residual, weight, quant_output, residual_output,
          scale_output, mirror_output, epsilon, stream, launch_flag_color);
      return;
  }
  TORCH_CHECK(false, "unreachable mirror mode");
}

void fused(int64_t communicator_pointer, const torch::Tensor& input,
           const torch::Tensor& residual, const torch::Tensor& weight,
           torch::Tensor quant_output, torch::Tensor residual_output,
           torch::Tensor scale_output, torch::Tensor mirror_output,
           int64_t mirror_mode_value, int64_t tile_kib, bool cast_bf16_to_fp16,
           double epsilon) {
  TORCH_CHECK(communicator_pointer != 0,
              "QuickReduce communicator pointer must be non-zero");
  auto* communicator = reinterpret_cast<quickreduce::DeviceComms*>(
      communicator_pointer);
  TORCH_CHECK(communicator->status(), "QuickReduce communicator is not initialized");
  TORCH_CHECK(communicator->world_size == kWorldSize,
              "prototype requires TP2/world_size=2");
  TORCH_CHECK(communicator->rank >= 0 && communicator->rank < kWorldSize,
              "invalid QuickReduce rank");

  TORCH_CHECK(input.is_cuda(), "input must be a CUDA/HIP tensor");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16,
              "prototype requires BF16 input");
  TORCH_CHECK(input.dim() == 2 && input.size(0) == 1 &&
                  input.size(1) == kHiddenSize,
              "prototype requires input shape exactly (1, 5120)");
  TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
  check_bf16_shape(input, residual, "residual");
  check_same_cuda_device(input, weight, "weight");
  TORCH_CHECK(weight.scalar_type() == at::ScalarType::BFloat16,
              "weight must be BF16");
  TORCH_CHECK(weight.dim() == 1 && weight.numel() == kHiddenSize,
              "weight must have shape (5120,)");
  check_bf16_shape(input, residual_output, "residual_output");

  check_same_cuda_device(input, quant_output, "quant_output");
  TORCH_CHECK(quant_output.scalar_type() == at::ScalarType::Float8_e4m3fn,
              "quant_output must use OCP torch.float8_e4m3fn");
  TORCH_CHECK(quant_output.sizes() == input.sizes(),
              "quant_output must have shape (1, 5120)");

  check_same_cuda_device(input, scale_output, "scale_output");
  TORCH_CHECK(scale_output.scalar_type() == at::ScalarType::Float,
              "scale_output must be FP32");
  TORCH_CHECK(scale_output.dim() == 2 && scale_output.size(0) == 1 &&
                  scale_output.size(1) == kNumGroups,
              "scale_output must have shape (1, 40)");

  TORCH_CHECK(mirror_mode_value >= static_cast<int64_t>(MirrorMode::kNone) &&
                  mirror_mode_value <=
                      static_cast<int64_t>(MirrorMode::kBf16Norm),
              "mirror_mode must be 0 (none), 1 (allreduce), or 2 (bf16_norm)");
  const auto mirror_mode = static_cast<MirrorMode>(mirror_mode_value);
  if (mirror_mode == MirrorMode::kNone) {
    TORCH_CHECK(mirror_output.numel() == 0,
                "none mirror mode requires an empty mirror_output tensor");
    check_same_cuda_device(input, mirror_output, "mirror_output");
    TORCH_CHECK(mirror_output.scalar_type() == at::ScalarType::BFloat16,
                "empty mirror_output must be BF16");
  } else {
    check_bf16_shape(input, mirror_output, "mirror_output");
  }

  const auto pointer = [](const torch::Tensor& tensor) {
    return reinterpret_cast<uintptr_t>(tensor.data_ptr());
  };
  TORCH_CHECK(pointer(input) != pointer(residual_output),
              "input and residual_output must not alias");
  TORCH_CHECK(pointer(input) != pointer(quant_output),
              "input and quant_output must not alias");
  TORCH_CHECK(pointer(residual_output) != pointer(residual),
              "residual_output and residual must not alias in this prototype");
  if (mirror_mode != MirrorMode::kNone) {
    TORCH_CHECK(pointer(input) != pointer(mirror_output),
                "input and mirror_output must not alias");
    TORCH_CHECK(pointer(residual_output) != pointer(mirror_output),
                "residual_output and mirror_output must not alias");
    if (mirror_mode == MirrorMode::kBf16Norm) {
      TORCH_CHECK(pointer(residual) != pointer(mirror_output),
                  "bf16_norm mirror and residual must not alias");
    }
  }

  TORCH_CHECK(epsilon > 0.0 && std::isfinite(epsilon),
              "epsilon must be finite and positive");
  TORCH_CHECK(tile_kib == static_cast<int64_t>(TileMode::k32KiB) ||
                  tile_kib == static_cast<int64_t>(TileMode::k16KiB),
              "tile_kib must be 32 or 16");

  const c10::cuda::CUDAGuard device_guard(input.device());
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, input.get_device()));
  TORCH_CHECK(std::string(properties.gcnArchName).find("gfx1201") !=
                  std::string::npos,
              "prototype is hard-gated to gfx1201, got ",
              properties.gcnArchName);

  const auto stream = at::cuda::getCurrentHIPStreamMasqueradingAsCUDA();
  hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
  HIP_CHECK(hipStreamIsCapturing(stream, &capture_status));
  const uint32_t launch_flag_color =
      capture_status == hipStreamCaptureStatusNone ? communicator->flag_color
                                                   : 0U;

  if (tile_kib == static_cast<int64_t>(TileMode::k32KiB)) {
    if (cast_bf16_to_fp16) {
      dispatch_mirror<8, true>(communicator, mirror_mode, input, residual,
                               weight, quant_output, residual_output,
                               scale_output, mirror_output,
                               static_cast<float>(epsilon), stream,
                               launch_flag_color);
    } else {
      dispatch_mirror<8, false>(communicator, mirror_mode, input, residual,
                                weight, quant_output, residual_output,
                                scale_output, mirror_output,
                                static_cast<float>(epsilon), stream,
                                launch_flag_color);
    }
  } else {
    if (cast_bf16_to_fp16) {
      dispatch_mirror<4, true>(communicator, mirror_mode, input, residual,
                               weight, quant_output, residual_output,
                               scale_output, mirror_output,
                               static_cast<float>(epsilon), stream,
                               launch_flag_color);
    } else {
      dispatch_mirror<4, false>(communicator, mirror_mode, input, residual,
                                weight, quant_output, residual_output,
                                scale_output, mirror_output,
                                static_cast<float>(epsilon), stream,
                                launch_flag_color);
    }
  }
  HIP_CHECK(hipGetLastError());

  // Match DeviceComms::allreduce's host-color rotation exactly.  Graph
  // replays use the device epoch and do not observe this host value.
  communicator->flag_color += kHiddenSize;
}

pybind11::dict build_info() {
  pybind11::dict result;
  result["production_dispatch"] = false;
  result["architecture"] = "gfx1201-only runtime gate";
  result["world_size"] = kWorldSize;
  result["dtype"] = "bfloat16";
  result["shape"] = "(1, 5120)";
  result["group_size"] = kGroupSize;
  result["tile_kib"] = pybind11::make_tuple(32, 16);
  result["mirror_modes"] =
      pybind11::make_tuple("none", "allreduce", "bf16_norm");
  return result;
}

}  // namespace qr_fused_prototype

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("fused", &qr_fused_prototype::fused,
             "Benchmark-only gfx1201 TP2 QuickReduce fused epilogue");
  module.def("build_info", &qr_fused_prototype::build_info,
             "Return the compile-time prototype contract");
}
