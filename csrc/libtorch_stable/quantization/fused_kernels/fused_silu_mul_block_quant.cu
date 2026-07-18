// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#include "../../torch_utils.h"

#include <cstdlib>
#include <cstring>

#include "../../../cuda_compat.h"
#include "../../dispatch_utils.h"
#include "quant_conversions.cuh"

namespace vllm {

// Logic: one thread block per (token, group) pair

template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size>
__global__ void silu_and_mul_per_block_quant_kernel(
    scalar_out_t* __restrict__ out,  // Output: [num_tokens, hidden_size] in
                                     // FP8/INT8
    float* __restrict__ scales,      // Output: [num_tokens, hidden_size /
                                 // group_size] or [hidden_size / group_size,
                                 // num_tokens]
    scalar_t const* __restrict__ input,  // Input: [num_tokens, hidden_size * 2]
    float const* scale_ub,               // Optional scale upper bound
    int32_t const hidden_size  // Output hidden size (input is 2x this)
) {
  static_assert((group_size & (group_size - 1)) == 0,
                "group_size must be a power of 2 for correct reduction");

  // Grid: (num_tokens, num_groups)
  int const token_idx = blockIdx.x;
  int const group_idx = blockIdx.y;
  int const tid = threadIdx.x;  // tid in [0, group_size)
  int const num_tokens = gridDim.x;

  // Input layout: [gate || up] concatenated along last dimension
  int const input_stride = hidden_size * 2;
  int const group_start = group_idx * group_size;

  // Pointers to this token's data
  scalar_t const* token_input_gate =
      input + token_idx * input_stride + group_start;
  scalar_t const* token_input_up = token_input_gate + hidden_size;
  scalar_out_t* token_output = out + token_idx * hidden_size + group_start;

  // Scale pointer for this group
  int const num_groups = gridDim.y;
  float* group_scale_ptr = is_scale_transposed
                               ? scales + group_idx * num_tokens + token_idx
                               : scales + token_idx * num_groups + group_idx;

  // A group contains at most four wave32 warps (or two wave64 warps). Keep
  // only one partial maximum per warp instead of round-tripping every value
  // through shared memory at each reduction step.
  constexpr int max_num_warps = (group_size + 31) / 32;
  __shared__ float warp_max[max_num_warps];

  // Step 1: Each thread loads one element, computes SiLU, stores in register
  float gate = static_cast<float>(token_input_gate[tid]);
  float up = static_cast<float>(token_input_up[tid]);

  // Compute SiLU(gate) * up
  float silu_gate = gate / (1.0f + expf(-gate));
  // Match the unfused graph exactly: its SiLU result is first narrowed to
  // BF16/FP16, then the multiplication is narrowed again before QuantFP8
  // reloads it for the FP32 absmax reduction.  Preserve both boundaries in
  // registers without materialising the intermediate tensor globally.
  scalar_t narrowed_silu = static_cast<scalar_t>(silu_gate);
  scalar_t narrowed_result =
      static_cast<scalar_t>(static_cast<float>(narrowed_silu) * up);
  float result = static_cast<float>(narrowed_result);

  // Step 2: Reduce to find the group maximum. The old implementation used
  // log2(group_size) block barriers and shared-memory updates. Warp shuffles
  // reduce each native wave first, followed by a tiny first-wave reduction.
  int const lane_id = tid % warpSize;
  int const warp_id = tid / warpSize;
  int const num_warps = (group_size + warpSize - 1) / warpSize;

  float local_max = fabsf(result);
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(local_max, VLLM_SHFL_DOWN_SYNC(local_max, offset));
  }
  if (lane_id == 0) {
    warp_max[warp_id] = local_max;
  }
  __syncthreads();

  float group_max = 0.0f;
  if (warp_id == 0) {
    group_max = lane_id < num_warps ? warp_max[lane_id] : 0.0f;
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
      group_max = fmaxf(group_max, VLLM_SHFL_DOWN_SYNC(group_max, offset));
    }
  }

  // Step 3: Compute scale (thread 0), broadcast via shared memory
  if (tid == 0) {
    float const quant_range = quant_type_max_v<scalar_out_t>;
    float group_scale;
    if (scale_ub != nullptr) {
      // scale_ub bounds the activation magnitude, not the already-normalized
      // quantization scale (matching dynamic_per_token_scaled_fp8_quant).
      group_scale = fmaxf(fminf(group_max, *scale_ub) / quant_range,
                          min_scaling_factor<scalar_out_t>::val());
    } else {
      // Match per_token_group_quant_8bit(..., eps=1e-10) exactly.
      group_scale = fmaxf(group_max, 1e-10f) / quant_range;
    }

    // Store scale to global memory
    *group_scale_ptr = group_scale;

    // Reuse the first partial slot to broadcast the scale.
    warp_max[0] = group_scale;
  }
  __syncthreads();

  float group_scale = warp_max[0];

  // Step 4: Quantize and write output
  token_output[tid] =
      vllm::ScaledQuant<scalar_out_t, false>::quant_fn(result, group_scale);
}

// Throughput-oriented variant for large token batches.  The latency kernel
// above gives every element its own thread, which is ideal for decode but
// creates one block per (token, group) pair.  At prefill sizes that produces
// hundreds of thousands of tiny blocks.  Here one logical wave handles a
// complete group and a block packs several groups, while keeping the
// activation values in registers across absmax reduction and quantization.
template <typename scalar_t, typename scalar_out_t, bool is_scale_transposed,
          int32_t group_size, int32_t groups_per_block>
__global__ void silu_and_mul_per_block_quant_throughput_kernel(
    scalar_out_t* __restrict__ out,
    float* __restrict__ scales,
    scalar_t const* __restrict__ input,
    float const* scale_ub,
    int32_t const hidden_size,
    int32_t const num_tokens,
    int32_t const num_groups) {
  constexpr int threads_per_group = 32;
  constexpr int values_per_thread = group_size / threads_per_group;
  static_assert(group_size % threads_per_group == 0);

  int const local_group_id = threadIdx.x / threads_per_group;
  int const lane_id = threadIdx.x % threads_per_group;
  int64_t const global_group_id =
      static_cast<int64_t>(blockIdx.x) * groups_per_block + local_group_id;
  int64_t const total_groups =
      static_cast<int64_t>(num_tokens) * num_groups;

  // The final block may contain whole inactive logical waves.  There are no
  // block-wide barriers in this kernel, so those waves can safely return.
  if (global_group_id >= total_groups) {
    return;
  }

  int64_t const token_idx = global_group_id / num_groups;
  int64_t const group_idx = global_group_id - token_idx * num_groups;
  int64_t const group_start = group_idx * group_size;
  int64_t const input_stride = static_cast<int64_t>(hidden_size) * 2;

  scalar_t const* token_input_gate =
      input + token_idx * input_stride + group_start;
  scalar_t const* token_input_up = token_input_gate + hidden_size;
  scalar_out_t* token_output =
      out + token_idx * hidden_size + group_start;

  // Preserve the exact unfused graph semantics: narrow the SiLU result, then
  // narrow the multiplication result, before converting back to FP32 for the
  // absmax calculation.
  scalar_t narrowed_results[values_per_thread];
  float local_max = 0.0f;
#pragma unroll
  for (int i = 0; i < values_per_thread; ++i) {
    int const element = lane_id + i * threads_per_group;
    float const gate = static_cast<float>(token_input_gate[element]);
    float const up = static_cast<float>(token_input_up[element]);
    float const silu_gate = gate / (1.0f + expf(-gate));
    scalar_t const narrowed_silu = static_cast<scalar_t>(silu_gate);
    scalar_t const narrowed_result =
        static_cast<scalar_t>(static_cast<float>(narrowed_silu) * up);
    narrowed_results[i] = narrowed_result;
    local_max = fmaxf(local_max, fabsf(static_cast<float>(narrowed_result)));
  }

  // Width 32 makes this one logical group on CUDA and gfx12 wave32, and two
  // independent logical groups on gfx9 wave64.
#pragma unroll
  for (int offset = threads_per_group / 2; offset > 0; offset >>= 1) {
    local_max = fmaxf(
        local_max,
        VLLM_SHFL_XOR_SYNC_WIDTH(local_max, offset, threads_per_group));
  }

  float const quant_range = quant_type_max_v<scalar_out_t>;
  float group_scale;
  if (scale_ub != nullptr) {
    group_scale = fmaxf(fminf(local_max, *scale_ub) / quant_range,
                        min_scaling_factor<scalar_out_t>::val());
  } else {
    group_scale = fmaxf(local_max, 1e-10f) / quant_range;
  }

  if (lane_id == 0) {
    float* group_scale_ptr =
        is_scale_transposed
            ? scales + group_idx * num_tokens + token_idx
            : scales + token_idx * num_groups + group_idx;
    *group_scale_ptr = group_scale;
  }

#pragma unroll
  for (int i = 0; i < values_per_thread; ++i) {
    int const element = lane_id + i * threads_per_group;
    token_output[element] =
        vllm::ScaledQuant<scalar_out_t, false>::quant_fn(
            static_cast<float>(narrowed_results[i]), group_scale);
  }
}

}  // namespace vllm

void silu_and_mul_per_block_quant(torch::stable::Tensor& out,
                                  torch::stable::Tensor const& input,
                                  torch::stable::Tensor& scales,
                                  int64_t group_size,
                                  std::optional<torch::stable::Tensor> scale_ub,
                                  bool is_scale_transposed) {
  static torch::headeronly::ScalarType kFp8Type =
      is_fp8_ocp() ? torch::headeronly::ScalarType::Float8_e4m3fn
                   : torch::headeronly::ScalarType::Float8_e4m3fnuz;

  STD_TORCH_CHECK(out.scalar_type() == kFp8Type ||
                  out.scalar_type() == torch::headeronly::ScalarType::Char);
  STD_TORCH_CHECK(out.is_contiguous() && input.is_contiguous());
  STD_TORCH_CHECK(
      input.scalar_type() == torch::headeronly::ScalarType::Half ||
          input.scalar_type() == torch::headeronly::ScalarType::BFloat16,
      "Input must be FP16 or BF16");
  STD_TORCH_CHECK(scales.scalar_type() == torch::headeronly::ScalarType::Float);
  STD_TORCH_CHECK(group_size == 128 || group_size == 64,
                  "Unsupported group size: ", group_size);

  if (scale_ub.has_value()) {
    STD_TORCH_CHECK(out.scalar_type() == kFp8Type);
  }

  int32_t hidden_size = out.size(-1);
  auto num_tokens = input.size(0);
  int32_t num_groups = hidden_size / group_size;

  STD_TORCH_CHECK(input.size(-1) == hidden_size * 2,
                  "input last dim must be 2x output hidden_size");
  STD_TORCH_CHECK(hidden_size % group_size == 0,
                  "hidden_size must be divisible by group_size");

  const torch::stable::accelerator::DeviceGuard device_guard(
      input.get_device_index());
  const cudaStream_t stream = get_current_cuda_stream(input.get_device_index());

  // The one-element-per-thread kernel minimizes decode latency.  Once the
  // token dimension is large, packing eight groups into each block removes
  // most scheduler and barrier overhead without changing the graph surface.
  constexpr int64_t throughput_token_threshold = 128;
  constexpr int32_t groups_per_throughput_block = 8;
  // Keep non-ROCm launch behavior unchanged until the new path is benchmarked
  // on those architectures as well.
#ifdef USE_ROCM
  static bool const enable_throughput_kernel = [] {
    char const* value =
        std::getenv("VLLM_ROCM_FUSED_SILU_QUANT_THROUGHPUT");
    if (value != nullptr) {
      return std::atoi(value) != 0 || std::strcmp(value, "true") == 0 ||
             std::strcmp(value, "True") == 0;
    }

    // The crossover and exact numerics have been validated on gfx1201. Keep
    // the conservative latency kernel as the default everywhere else until
    // those architectures are benchmarked independently.
    std::string const device_arch = get_device_prop()->gcnArchName;
    return device_arch.rfind("gfx1201", 0) == 0;
  }();
  bool const use_throughput_kernel =
      enable_throughput_kernel && num_tokens > throughput_token_threshold;
#else
  bool const use_throughput_kernel = false;
#endif

  VLLM_STABLE_DISPATCH_FLOATING_TYPES(
      input.scalar_type(), "silu_and_mul_per_block_quant", [&] {
        using scalar_in_t = scalar_t;

        VLLM_STABLE_DISPATCH_QUANT_TYPES(
            out.scalar_type(), "silu_and_mul_per_block_quant", [&] {
              using scalar_out_t = scalar_t;

              VLLM_STABLE_DISPATCH_GROUP_SIZE(group_size, gs, [&] {
                VLLM_STABLE_DISPATCH_BOOL(
                    is_scale_transposed, transpose_scale, [&] {
                      if (use_throughput_kernel) {
                        int64_t const total_groups = num_tokens * num_groups;
                        dim3 grid((total_groups +
                                   groups_per_throughput_block - 1) /
                                  groups_per_throughput_block);
                        dim3 block(32 * groups_per_throughput_block);
                        vllm::silu_and_mul_per_block_quant_throughput_kernel<
                            scalar_in_t, scalar_out_t, transpose_scale, gs,
                            groups_per_throughput_block>
                            <<<grid, block, 0, stream>>>(
                                out.mutable_data_ptr<scalar_out_t>(),
                                scales.mutable_data_ptr<float>(),
                                input.const_data_ptr<scalar_in_t>(),
                                scale_ub.has_value()
                                    ? scale_ub->const_data_ptr<float>()
                                    : nullptr,
                                hidden_size, num_tokens, num_groups);
                      } else {
                        dim3 grid(num_tokens, num_groups);
                        dim3 block(group_size);
                        vllm::silu_and_mul_per_block_quant_kernel<
                            scalar_in_t, scalar_out_t, transpose_scale, gs>
                            <<<grid, block, 0, stream>>>(
                                out.mutable_data_ptr<scalar_out_t>(),
                                scales.mutable_data_ptr<float>(),
                                input.const_data_ptr<scalar_in_t>(),
                                scale_ub.has_value()
                                    ? scale_ub->const_data_ptr<float>()
                                    : nullptr,
                                hidden_size);
                      }
                    });
              });
            });
      });
}
