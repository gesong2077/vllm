#include <torch/all.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>
#include <string>

namespace {

constexpr int kWarpSize = 32;
constexpr int kPartitionThreads = 256;
constexpr int kDotThreads = 512;
constexpr int kDotWaves = kDotThreads / kWarpSize;
constexpr int kMaxThreads = 512;

template <typename scalar_t>
struct DeviceScalar;

template <>
struct DeviceScalar<c10::Half> {
  using type = half;
};

template <>
struct DeviceScalar<c10::BFloat16> {
  using type = __hip_bfloat16;
};

template <typename scalar_t>
__device__ __forceinline__ float to_float(scalar_t value);

template <>
__device__ __forceinline__ float to_float(half value) {
  return __half2float(value);
}

template <>
__device__ __forceinline__ float to_float(__hip_bfloat16 value) {
  return __bfloat162float(value);
}

template <typename scalar_t>
__device__ __forceinline__ scalar_t from_float(float value);

template <>
__device__ __forceinline__ half from_float(float value) {
  return __float2half(value);
}

template <>
__device__ __forceinline__ __hip_bfloat16 from_float(float value) {
  return __float2bfloat16(value);
}

struct MaxPair {
  float value;
  int index;
};

__device__ __forceinline__ bool pair_is_better(const MaxPair& candidate,
                                                const MaxPair& current) {
  return candidate.value > current.value ||
         (candidate.value == current.value && candidate.index < current.index);
}

__device__ __forceinline__ MaxPair warp_reduce_max_pair(MaxPair pair) {
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    MaxPair other{__shfl_down(pair.value, offset),
                  __shfl_down(pair.index, offset)};
    if (pair_is_better(other, pair)) pair = other;
  }
  return pair;
}

// Stage 1: choose one approximate-logit winner from every contiguous,
// balanced vocabulary partition. The input is the BF16/FP16 output of the
// full-vocabulary FP8 lm_head GEMM.
template <typename scalar_t>
__global__ __launch_bounds__(kPartitionThreads) void partition_top1_kernel(
    const scalar_t* __restrict__ logits, int* __restrict__ candidate_indices,
    int vocab_size, int partitions) {
  const int partition = blockIdx.x;
  const int batch = blockIdx.y;
  const int start =
      static_cast<int>((static_cast<int64_t>(partition) * vocab_size) /
                       partitions);
  const int end =
      static_cast<int>((static_cast<int64_t>(partition + 1) * vocab_size) /
                       partitions);

  MaxPair pair{-INFINITY, INT_MAX};
  for (int row = start + threadIdx.x; row < end; row += blockDim.x) {
    MaxPair candidate{to_float(logits[static_cast<int64_t>(batch) * vocab_size +
                                      row]),
                      row};
    if (pair_is_better(candidate, pair)) pair = candidate;
  }

  pair = warp_reduce_max_pair(pair);
  __shared__ float wave_values[kPartitionThreads / kWarpSize];
  __shared__ int wave_indices[kPartitionThreads / kWarpSize];
  const int lane = threadIdx.x % kWarpSize;
  const int wave = threadIdx.x / kWarpSize;
  if (lane == 0) {
    wave_values[wave] = pair.value;
    wave_indices[wave] = pair.index;
  }
  __syncthreads();

  if (wave == 0) {
    constexpr int kWaves = kPartitionThreads / kWarpSize;
    pair = lane < kWaves ? MaxPair{wave_values[lane], wave_indices[lane]}
                         : MaxPair{-INFINITY, INT_MAX};
    pair = warp_reduce_max_pair(pair);
    if (lane == 0) {
      candidate_indices[static_cast<int64_t>(batch) * partitions + partition] =
          pair.index;
    }
  }
}

// Stage 2: re-score the partition winners from the original BF16/FP16 hidden
// state and lm_head. Each wave owns one candidate. The hidden vector is staged
// once per 16 candidates to keep its repeated traffic out of L2/HBM.
template <typename scalar_t>
__global__ __launch_bounds__(kDotThreads) void candidate_dot_kernel(
    const scalar_t* __restrict__ hidden,
    const scalar_t* __restrict__ weight,
    const int* __restrict__ candidate_indices,
    scalar_t* __restrict__ candidate_logits, int hidden_size, int partitions) {
  extern __shared__ char shared_bytes[];
  auto* shared_hidden = reinterpret_cast<scalar_t*>(shared_bytes);
  const int batch = blockIdx.y;
  for (int k = threadIdx.x; k < hidden_size; k += blockDim.x) {
    shared_hidden[k] =
        hidden[static_cast<int64_t>(batch) * hidden_size + k];
  }
  __syncthreads();

  const int lane = threadIdx.x % kWarpSize;
  const int wave = threadIdx.x / kWarpSize;
  const int partition = blockIdx.x * kDotWaves + wave;
  if (partition >= partitions) return;

  const int candidate_row =
      candidate_indices[static_cast<int64_t>(batch) * partitions + partition];
  const scalar_t* candidate_weight =
      weight + static_cast<int64_t>(candidate_row) * hidden_size;
  float sum = 0.0f;
  for (int k = lane; k < hidden_size; k += kWarpSize) {
    sum += to_float(shared_hidden[k]) * to_float(candidate_weight[k]);
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    sum += __shfl_down(sum, offset);
  }
  if (lane == 0) {
    // Match the lm_head output contract: accumulate in FP32, then round once
    // to the original logits dtype before the final max reduction.
    candidate_logits[static_cast<int64_t>(batch) * partitions + partition] =
        from_float<scalar_t>(sum);
  }
}

// Stage 3: reduce the exact, rounded candidate scores to one shard-local pair.
template <typename scalar_t>
__global__ __launch_bounds__(kMaxThreads) void candidate_top1_kernel(
    const scalar_t* __restrict__ candidate_logits,
    const int* __restrict__ candidate_indices,
    scalar_t* __restrict__ out_values, int64_t* __restrict__ out_indices,
    int partitions) {
  const int batch = blockIdx.x;
  MaxPair pair{-INFINITY, INT_MAX};
  for (int partition = threadIdx.x; partition < partitions;
       partition += blockDim.x) {
    const int offset = batch * partitions + partition;
    MaxPair candidate{to_float(candidate_logits[offset]),
                      candidate_indices[offset]};
    if (pair_is_better(candidate, pair)) pair = candidate;
  }

  pair = warp_reduce_max_pair(pair);
  __shared__ float wave_values[kMaxThreads / kWarpSize];
  __shared__ int wave_indices[kMaxThreads / kWarpSize];
  const int lane = threadIdx.x % kWarpSize;
  const int wave = threadIdx.x / kWarpSize;
  if (lane == 0) {
    wave_values[wave] = pair.value;
    wave_indices[wave] = pair.index;
  }
  __syncthreads();

  if (wave == 0) {
    constexpr int kWaves = kMaxThreads / kWarpSize;
    pair = lane < kWaves ? MaxPair{wave_values[lane], wave_indices[lane]}
                         : MaxPair{-INFINITY, INT_MAX};
    pair = warp_reduce_max_pair(pair);
    if (lane == 0) {
      out_values[batch] = from_float<scalar_t>(pair.value);
      out_indices[batch] = static_cast<int64_t>(pair.index);
    }
  }
}

bool on_gfx1201() {
  static const bool result = [] {
    const auto* properties = at::cuda::getCurrentDeviceProperties();
    return std::string(properties->gcnArchName).find("gfx1201") !=
           std::string::npos;
  }();
  return result;
}

}  // namespace

void fp8_lm_head_refine(const at::Tensor& local_logits,
                        const at::Tensor& hidden,
                        const at::Tensor& weight,
                        at::Tensor& candidate_indices,
                        at::Tensor& candidate_logits, at::Tensor& out_values,
                        at::Tensor& out_indices, const int64_t partitions) {
  TORCH_CHECK(on_gfx1201(),
              "fp8_lm_head_refine is supported only on gfx1201");
  TORCH_CHECK(local_logits.is_cuda() && hidden.is_cuda() && weight.is_cuda(),
              "inputs must be ROCm tensors");
  TORCH_CHECK(local_logits.is_contiguous() && hidden.is_contiguous() &&
                  weight.is_contiguous(),
              "inputs must be contiguous");
  TORCH_CHECK(local_logits.dim() == 2 && hidden.dim() == 2 &&
                  weight.dim() == 2,
              "inputs must be two-dimensional");
  TORCH_CHECK(local_logits.scalar_type() == hidden.scalar_type() &&
                  hidden.scalar_type() == weight.scalar_type(),
              "logits, hidden, and weight must have the same dtype");
  TORCH_CHECK(local_logits.scalar_type() == torch::kFloat16 ||
                  local_logits.scalar_type() == torch::kBFloat16,
              "only float16 and bfloat16 are supported");

  const int64_t batch = local_logits.size(0);
  const int64_t vocab_size = local_logits.size(1);
  const int64_t hidden_size = hidden.size(1);
  TORCH_CHECK(batch >= 1 && batch <= 8, "batch size must be in [1, 8]");
  TORCH_CHECK(hidden.size(0) == batch && weight.size(0) == vocab_size &&
                  weight.size(1) == hidden_size,
              "incompatible logits, hidden, and weight shapes");
  TORCH_CHECK(partitions >= 1 && partitions <= vocab_size &&
                  partitions <= 4096,
              "partitions must be in [1, min(vocab_size, 4096)]");
  TORCH_CHECK(local_logits.get_device() == hidden.get_device() &&
                  hidden.get_device() == weight.get_device(),
              "inputs must be on the same device");

  TORCH_CHECK(candidate_indices.is_cuda() && candidate_indices.is_contiguous() &&
                  candidate_indices.scalar_type() == torch::kInt &&
                  candidate_indices.dim() == 2 &&
                  candidate_indices.size(0) == batch &&
                  candidate_indices.size(1) == partitions,
              "candidate_indices must be contiguous int32 [batch, partitions]");
  TORCH_CHECK(candidate_logits.is_cuda() && candidate_logits.is_contiguous() &&
                  candidate_logits.scalar_type() == local_logits.scalar_type() &&
                  candidate_logits.dim() == 2 &&
                  candidate_logits.size(0) == batch &&
                  candidate_logits.size(1) == partitions,
              "candidate_logits must match logits dtype and have shape "
              "[batch, partitions]");
  TORCH_CHECK(out_values.is_cuda() && out_values.is_contiguous() &&
                  out_values.scalar_type() == local_logits.scalar_type() &&
                  out_values.numel() == batch,
              "out_values must match logits dtype and have batch elements");
  TORCH_CHECK(out_indices.is_cuda() && out_indices.is_contiguous() &&
                  out_indices.scalar_type() == torch::kLong &&
                  out_indices.numel() == batch,
              "out_indices must be contiguous int64 with batch elements");
  TORCH_CHECK(candidate_indices.get_device() == local_logits.get_device() &&
                  candidate_logits.get_device() == local_logits.get_device() &&
                  out_values.get_device() == local_logits.get_device() &&
                  out_indices.get_device() == local_logits.get_device(),
              "outputs must be on the same device as inputs");

  const at::cuda::OptionalCUDAGuard device_guard(device_of(local_logits));
  const cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const dim3 partition_grid(static_cast<unsigned int>(partitions),
                            static_cast<unsigned int>(batch));
  const dim3 dot_grid(
      static_cast<unsigned int>((partitions + kDotWaves - 1) / kDotWaves),
      static_cast<unsigned int>(batch));

  AT_DISPATCH_REDUCED_FLOATING_TYPES(
      local_logits.scalar_type(), "fp8_lm_head_refine", [&] {
        using device_t = typename DeviceScalar<scalar_t>::type;
        const auto* logits_ptr =
            reinterpret_cast<const device_t*>(local_logits.data_ptr());
        const auto* hidden_ptr =
            reinterpret_cast<const device_t*>(hidden.data_ptr());
        const auto* weight_ptr =
            reinterpret_cast<const device_t*>(weight.data_ptr());
        auto* candidate_logits_ptr =
            reinterpret_cast<device_t*>(candidate_logits.data_ptr());
        auto* out_values_ptr =
            reinterpret_cast<device_t*>(out_values.data_ptr());

        partition_top1_kernel<device_t>
            <<<partition_grid, kPartitionThreads, 0, stream>>>(
                logits_ptr, candidate_indices.data_ptr<int>(), vocab_size,
                partitions);
        candidate_dot_kernel<device_t>
            <<<dot_grid, kDotThreads, hidden_size * sizeof(device_t), stream>>>(
                hidden_ptr, weight_ptr, candidate_indices.data_ptr<int>(),
                candidate_logits_ptr, hidden_size, partitions);
        candidate_top1_kernel<device_t>
            <<<static_cast<unsigned int>(batch), kMaxThreads, 0, stream>>>(
                candidate_logits_ptr, candidate_indices.data_ptr<int>(),
                out_values_ptr, out_indices.data_ptr<int64_t>(), partitions);
      });
}
