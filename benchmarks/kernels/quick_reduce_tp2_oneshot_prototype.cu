// SPDX-License-Identifier: Apache-2.0
//
// Benchmark-only gfx1201 TP2 one-shot all-reduce prototype.  This source is
// compiled out of tree by benchmark_rdna4_quick_reduce_tp2_oneshot.py.  It is
// deliberately not part of any production vLLM target or dispatch path.

#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>

#include "quickreduce/quick_reduce.h"

namespace qr_tp2_oneshot {

using quickreduce::int32x4_t;
using quickreduce::nv_bfloat16;

constexpr int kWorldSize = 2;
constexpr int kBlockThreads = 256;
constexpr int kWavefrontX = 64;
constexpr int kPackBytes = sizeof(int32x4_t);
constexpr int kMaxGfx1201Blocks = 64;

enum class Transport : int64_t {
  // Publish into this rank's registered buffer and consume the peer's buffer
  // through P2P loads.
  kLocalPublish = 0,
  // Publish directly into the peer's registered buffer through P2P stores and
  // consume the locally resident receive buffer.
  kRemotePublish = 1,
};

enum class Schedule : int64_t {
  // Publish every CTA-owned tile, rendezvous once, then consume them.  This
  // maximizes concurrent P2P traffic but reloads the local input.
  kBulk = 0,
  // Retain one tile in registers across its rendezvous and immediately
  // consume it.  This removes the extra local HBM read at the cost of one
  // monotonically colored release/acquire per logical tile.
  kStreaming = 1,
};

template <bool kCastBf16ToFp16>
__device__ __forceinline__ int32x4_t load_input_pack(
    const nv_bfloat16* __restrict__ input, uint32_t byte_offset,
    uint32_t input_bytes) {
  int32x4_t value{};
  if (byte_offset < input_bytes) {
    value = *reinterpret_cast<const int32x4_t*>(
        reinterpret_cast<const uint8_t*>(input) + byte_offset);
  }
  if constexpr (kCastBf16ToFp16) {
    const auto* bf16 = reinterpret_cast<const nv_bfloat16*>(&value);
    half fp16[8];
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      fp16[element] = __float2half_rn(__bfloat162float(bf16[element]));
    }
    value = *reinterpret_cast<const int32x4_t*>(fp16);
  }
  return value;
}

template <bool kCastBf16ToFp16>
__device__ __forceinline__ void store_output_pack(
    nv_bfloat16* __restrict__ output, uint32_t byte_offset,
    const int32x4_t& value) {
  if constexpr (kCastBf16ToFp16) {
    const auto* fp16 = reinterpret_cast<const half*>(&value);
    nv_bfloat16 bf16[8];
#pragma unroll
    for (int element = 0; element < 8; ++element) {
      bf16[element] = __float2bfloat16(__half2float(fp16[element]));
    }
    *reinterpret_cast<int32x4_t*>(reinterpret_cast<uint8_t*>(output) +
                                  byte_offset) =
        *reinterpret_cast<const int32x4_t*>(bf16);
  } else {
    *reinterpret_cast<int32x4_t*>(reinterpret_cast<uint8_t*>(output) +
                                  byte_offset) = value;
  }
}

template <int kAtoms, bool kCastBf16ToFp16, Transport kTransport>
__global__ __launch_bounds__(kBlockThreads, 1) void tp2_oneshot_bulk_kernel(
    const nv_bfloat16* __restrict__ input,
    nv_bfloat16* __restrict__ output, uint32_t input_bytes,
    uint32_t num_tiles, int rank, uint8_t** __restrict__ buffer_list,
    uint32_t data_offset, uint32_t flag_color) {
  static_assert(kAtoms == 4 || kAtoms == 8 || kAtoms == 16);
  using ReduceT =
      std::conditional_t<kCastBf16ToFp16, half, nv_bfloat16>;
  constexpr uint32_t kTileBytes =
      kBlockThreads * kAtoms * static_cast<uint32_t>(kPackBytes);
  constexpr uint32_t kAtomStride = kBlockThreads * kPackBytes;
  constexpr uint32_t kFlagsBankSize =
      kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);

  const int thread = threadIdx.x + threadIdx.y * kWavefrontX;
  const int peer = rank ^ 1;
  uint8_t* rank_buffer = buffer_list[rank];
  uint8_t* peer_buffer = buffer_list[peer];

  // Captured launches use zero as a sentinel, exactly like production
  // QuickReduce.  Every physical CTA owns one rank-local epoch counter.  A
  // replay therefore obtains a fresh peer-visible color without any host
  // mutation, including when production and prototype graphs are interleaved.
  const bool graph_mode = flag_color == 0;
  __shared__ uint32_t graph_epoch;
  if (graph_mode) {
    if (thread == 0) {
      constexpr uint32_t kGraphEpochsOffset =
          4 * kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
      auto* graph_epochs =
          reinterpret_cast<uint32_t*>(rank_buffer + kGraphEpochsOffset);
      graph_epoch = atomicAdd(&graph_epochs[blockIdx.x], 1U) + 1U;
    }
    __syncthreads();
    flag_color = graph_epoch;
  }

  uint8_t* publish_buffer =
      kTransport == Transport::kLocalPublish ? rank_buffer : peer_buffer;
  uint8_t* consume_buffer =
      kTransport == Transport::kLocalPublish ? peer_buffer : rank_buffer;
  uint8_t* publish_flag_buffer = publish_buffer;
  uint8_t* consume_flag_buffer = consume_buffer;

  // Publish every tile assigned to this resident CTA before waiting.  This
  // keeps all 64 CUs issuing P2P traffic concurrently and needs only one
  // release/acquire rendezvous per CTA, independent of message length.
  for (uint32_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const uint32_t tile_offset = tile * kTileBytes;
    uint32_t pack_offset =
        tile_offset + thread * static_cast<uint32_t>(kPackBytes);
#pragma unroll
    for (int atom = 0; atom < kAtoms; ++atom) {
      if (pack_offset < input_bytes) {
        const int32x4_t value = load_input_pack<kCastBf16ToFp16>(
            input, pack_offset, input_bytes);
        auto* destination = reinterpret_cast<int32x4_t*>(
            publish_buffer + data_offset + pack_offset);
        __builtin_nontemporal_store(value, destination);
      }
      pack_offset += kAtomStride;
    }
  }

  __syncthreads();
  const uint32_t flags_pair_offset = graph_mode ? 2 * kFlagsBankSize : 0;
  const uint32_t flag_index =
      blockIdx.x * kWorldSize * sizeof(uint32_t);
  if (thread == 0) {
    auto* publish_flag = reinterpret_cast<uint32_t*>(
        publish_flag_buffer + flags_pair_offset + flag_index +
        rank * sizeof(uint32_t));
    quickreduce::set_sync_flag(publish_flag, flag_color);

    auto* consume_flag = reinterpret_cast<uint32_t*>(
        consume_flag_buffer + flags_pair_offset + flag_index +
        peer * sizeof(uint32_t));
    quickreduce::wait_sync_flag(consume_flag, flag_color);
  }
  __syncthreads();

  // Consume the peer payload.  Reloading the local input costs one additional
  // local HBM read but avoids a second communication phase and its rendezvous.
  // Preserve production's rank-ordered reduction (rank 0, then rank 1), which
  // also makes NaN payloads and signed-zero behavior reproducible.
  for (uint32_t tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
    const uint32_t tile_offset = tile * kTileBytes;
    uint32_t pack_offset =
        tile_offset + thread * static_cast<uint32_t>(kPackBytes);
#pragma unroll
    for (int atom = 0; atom < kAtoms; ++atom) {
      if (pack_offset < input_bytes) {
        int32x4_t local = load_input_pack<kCastBf16ToFp16>(
            input, pack_offset, input_bytes);
        const auto* source = reinterpret_cast<const int32x4_t*>(
            consume_buffer + data_offset + pack_offset);
        int32x4_t remote = __builtin_nontemporal_load(source);
        // Production initializes its reduction fragment to +0 and then adds
        // rank 0 followed by rank 1.  Retain both additions: directly adding
        // the two inputs changes the sign of (-0)+(-0) on gfx1201 and can also
        // select a different NaN payload.
        int32x4_t reduced{};
        if (rank == 0) {
          quickreduce::packed_assign_add<ReduceT>(&reduced, &local);
          quickreduce::packed_assign_add<ReduceT>(&reduced, &remote);
        } else {
          quickreduce::packed_assign_add<ReduceT>(&reduced, &remote);
          quickreduce::packed_assign_add<ReduceT>(&reduced, &local);
        }
        store_output_pack<kCastBf16ToFp16>(output, pack_offset, reduced);
      }
      pack_offset += kAtomStride;
    }
  }
}

__device__ __forceinline__ void wait_sync_flag_at_least(
    uint32_t* flag_ptr, uint32_t flag) {
  // Eager and graph colors are monotonically allocated per physical CTA.
  // A fast peer may publish the next logical tile before this CTA observes
  // the previous color.  Every logical tile has a disjoint data offset, so a
  // later release also makes all earlier payloads visible and is valid here.
  while (static_cast<int32_t>(__atomic_load_n(flag_ptr, __ATOMIC_ACQUIRE) -
                              flag) < 0) {
  }
}

template <int kAtoms, bool kCastBf16ToFp16, Transport kTransport>
__global__ __launch_bounds__(kBlockThreads, 1) void
tp2_oneshot_streaming_kernel(
    const nv_bfloat16* __restrict__ input,
    nv_bfloat16* __restrict__ output, uint32_t input_bytes,
    uint32_t num_tiles, int rank, uint8_t** __restrict__ buffer_list,
    uint32_t data_offset, uint32_t flag_color) {
  static_assert(kAtoms == 4 || kAtoms == 8 || kAtoms == 16);
  using ReduceT =
      std::conditional_t<kCastBf16ToFp16, half, nv_bfloat16>;
  constexpr uint32_t kTileBytes =
      kBlockThreads * kAtoms * static_cast<uint32_t>(kPackBytes);
  constexpr uint32_t kAtomStride = kBlockThreads * kPackBytes;
  constexpr uint32_t kFlagsBankSize =
      kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);

  const int thread = threadIdx.x + threadIdx.y * kWavefrontX;
  const int peer = rank ^ 1;
  uint8_t* rank_buffer = buffer_list[rank];
  uint8_t* peer_buffer = buffer_list[peer];
  const bool graph_mode = flag_color == 0;
  __shared__ uint32_t graph_epoch;
  if (graph_mode) {
    if (thread == 0) {
      constexpr uint32_t kGraphEpochsOffset =
          4 * kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
      auto* graph_epochs =
          reinterpret_cast<uint32_t*>(rank_buffer + kGraphEpochsOffset);
      const uint32_t logical_tiles =
          quickreduce::divceil(num_tiles - blockIdx.x, gridDim.x);
      graph_epoch =
          atomicAdd(&graph_epochs[blockIdx.x], logical_tiles) + 1U;
    }
    __syncthreads();
    flag_color = graph_epoch;
  }

  uint8_t* publish_buffer =
      kTransport == Transport::kLocalPublish ? rank_buffer : peer_buffer;
  uint8_t* consume_buffer =
      kTransport == Transport::kLocalPublish ? peer_buffer : rank_buffer;
  const uint32_t flags_pair_offset = graph_mode ? 2 * kFlagsBankSize : 0;
  const uint32_t flag_index =
      blockIdx.x * kWorldSize * sizeof(uint32_t);
  auto* publish_flag = reinterpret_cast<uint32_t*>(
      publish_buffer + flags_pair_offset + flag_index +
      rank * sizeof(uint32_t));
  auto* consume_flag = reinterpret_cast<uint32_t*>(
      consume_buffer + flags_pair_offset + flag_index +
      peer * sizeof(uint32_t));

  uint32_t logical_index = 0;
  for (uint32_t tile = blockIdx.x; tile < num_tiles;
       tile += gridDim.x, ++logical_index) {
    const uint32_t tile_offset = tile * kTileBytes;
    uint32_t pack_offset =
        tile_offset + thread * static_cast<uint32_t>(kPackBytes);
    int32x4_t local[kAtoms];
#pragma unroll
    for (int atom = 0; atom < kAtoms; ++atom) {
      local[atom] = load_input_pack<kCastBf16ToFp16>(
          input, pack_offset, input_bytes);
      if (pack_offset < input_bytes) {
        auto* destination = reinterpret_cast<int32x4_t*>(
            publish_buffer + data_offset + pack_offset);
        __builtin_nontemporal_store(local[atom], destination);
      }
      pack_offset += kAtomStride;
    }

    __syncthreads();
    const uint32_t tile_color = flag_color + logical_index;
    if (thread == 0) {
      quickreduce::set_sync_flag(publish_flag, tile_color);
      wait_sync_flag_at_least(consume_flag, tile_color);
    }
    __syncthreads();

    pack_offset = tile_offset + thread * static_cast<uint32_t>(kPackBytes);
#pragma unroll
    for (int atom = 0; atom < kAtoms; ++atom) {
      if (pack_offset < input_bytes) {
        const auto* source = reinterpret_cast<const int32x4_t*>(
            consume_buffer + data_offset + pack_offset);
        int32x4_t remote = __builtin_nontemporal_load(source);
        int32x4_t reduced{};
        if (rank == 0) {
          quickreduce::packed_assign_add<ReduceT>(&reduced, &local[atom]);
          quickreduce::packed_assign_add<ReduceT>(&reduced, &remote);
        } else {
          quickreduce::packed_assign_add<ReduceT>(&reduced, &remote);
          quickreduce::packed_assign_add<ReduceT>(&reduced, &local[atom]);
        }
        store_output_pack<kCastBf16ToFp16>(output, pack_offset, reduced);
      }
      pack_offset += kAtomStride;
    }
    // All packs have been consumed before this CTA reuses its flag slot.  A
    // peer may advance early; wait_sync_flag_at_least accepts its later color.
    __syncthreads();
  }
}

template <int kAtoms, bool kCastBf16ToFp16>
void launch_transport(quickreduce::DeviceComms* communicator,
                      Transport transport, const torch::Tensor& input,
                      torch::Tensor& output, uint32_t input_bytes,
                      uint32_t num_tiles, uint32_t grid,
                      uint32_t launch_flag_color, hipStream_t stream) {
  const dim3 block(kWavefrontX, kBlockThreads / kWavefrontX);
  if (transport == Transport::kLocalPublish) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_oneshot_bulk_kernel<
                         kAtoms, kCastBf16ToFp16,
                         Transport::kLocalPublish>)),
        dim3(grid), block, 0, stream,
        reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), input_bytes,
        num_tiles, communicator->rank, communicator->dbuffer_list,
        communicator->data_offset, launch_flag_color);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_oneshot_bulk_kernel<
                         kAtoms, kCastBf16ToFp16,
                         Transport::kRemotePublish>)),
        dim3(grid), block, 0, stream,
        reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), input_bytes,
        num_tiles, communicator->rank, communicator->dbuffer_list,
        communicator->data_offset, launch_flag_color);
  }
}

template <int kAtoms, bool kCastBf16ToFp16>
void launch_streaming_transport(
    quickreduce::DeviceComms* communicator, Transport transport,
    const torch::Tensor& input, torch::Tensor& output, uint32_t input_bytes,
    uint32_t num_tiles, uint32_t grid, uint32_t launch_flag_color,
    hipStream_t stream) {
  const dim3 block(kWavefrontX, kBlockThreads / kWavefrontX);
  if (transport == Transport::kLocalPublish) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_oneshot_streaming_kernel<
                         kAtoms, kCastBf16ToFp16,
                         Transport::kLocalPublish>)),
        dim3(grid), block, 0, stream,
        reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), input_bytes,
        num_tiles, communicator->rank, communicator->dbuffer_list,
        communicator->data_offset, launch_flag_color);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_oneshot_streaming_kernel<
                         kAtoms, kCastBf16ToFp16,
                         Transport::kRemotePublish>)),
        dim3(grid), block, 0, stream,
        reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), input_bytes,
        num_tiles, communicator->rank, communicator->dbuffer_list,
        communicator->data_offset, launch_flag_color);
  }
}

template <bool kCastBf16ToFp16>
__global__ __launch_bounds__(kBlockThreads, 1) void tp2_dma_publish_wait_kernel(
    const nv_bfloat16* __restrict__ input, uint32_t input_bytes, int rank,
    uint8_t** __restrict__ buffer_list, uint32_t data_offset,
    uint32_t flag_color) {
  constexpr uint32_t kFlagsBankSize =
      kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
  const int thread = threadIdx.x + threadIdx.y * kWavefrontX;
  const int peer = rank ^ 1;
  uint8_t* rank_buffer = buffer_list[rank];
  uint8_t* peer_buffer = buffer_list[peer];
  const bool graph_mode = flag_color == 0;
  __shared__ uint32_t graph_epoch;
  if (graph_mode) {
    if (thread == 0) {
      constexpr uint32_t kGraphEpochsOffset =
          4 * kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
      auto* graph_epochs =
          reinterpret_cast<uint32_t*>(rank_buffer + kGraphEpochsOffset);
      graph_epoch = atomicAdd(&graph_epochs[blockIdx.x], 1U) + 1U;
    }
    __syncthreads();
    flag_color = graph_epoch;
  }

  const uint32_t packs = input_bytes / kPackBytes;
  for (uint32_t pack = blockIdx.x * kBlockThreads + thread; pack < packs;
       pack += gridDim.x * kBlockThreads) {
    const uint32_t byte_offset = pack * kPackBytes;
    const int32x4_t value = load_input_pack<kCastBf16ToFp16>(
        input, byte_offset, input_bytes);
    auto* destination = reinterpret_cast<int32x4_t*>(
        rank_buffer + data_offset + byte_offset);
    __builtin_nontemporal_store(value, destination);
  }
  __syncthreads();

  const uint32_t flags_pair_offset = graph_mode ? 2 * kFlagsBankSize : 0;
  const uint32_t flag_index =
      blockIdx.x * kWorldSize * sizeof(uint32_t);
  if (thread == 0) {
    auto* publish_flag = reinterpret_cast<uint32_t*>(
        rank_buffer + flags_pair_offset + flag_index +
        rank * sizeof(uint32_t));
    quickreduce::set_sync_flag(publish_flag, flag_color);
    auto* peer_flag = reinterpret_cast<uint32_t*>(
        peer_buffer + flags_pair_offset + flag_index +
        peer * sizeof(uint32_t));
    quickreduce::wait_sync_flag(peer_flag, flag_color);
  }
}

template <bool kCastBf16ToFp16>
__global__ __launch_bounds__(kBlockThreads, 1) void tp2_dma_add_kernel(
    const nv_bfloat16* __restrict__ input,
    nv_bfloat16* __restrict__ peer_and_output, uint32_t input_bytes,
    int rank, uint8_t** __restrict__ buffer_list, uint32_t flag_color) {
  using ReduceT =
      std::conditional_t<kCastBf16ToFp16, half, nv_bfloat16>;
  constexpr uint32_t kFlagsBankSize =
      kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
  const int thread = threadIdx.x + threadIdx.y * kWavefrontX;
  const int peer = rank ^ 1;
  uint8_t* rank_buffer = buffer_list[rank];
  uint8_t* peer_buffer = buffer_list[peer];
  const bool graph_mode = flag_color == 0;
  __shared__ uint32_t graph_epoch;
  if (graph_mode) {
    if (thread == 0) {
      constexpr uint32_t kGraphEpochsOffset =
          4 * kWorldSize * quickreduce::kMaxNumBlocks * sizeof(uint32_t);
      auto* graph_epochs =
          reinterpret_cast<uint32_t*>(rank_buffer + kGraphEpochsOffset);
      graph_epoch = atomicAdd(&graph_epochs[blockIdx.x], 1U) + 1U;
    }
    __syncthreads();
    flag_color = graph_epoch;
  }
  const uint32_t packs = input_bytes / kPackBytes;
  for (uint32_t pack = blockIdx.x * kBlockThreads + thread; pack < packs;
       pack += gridDim.x * kBlockThreads) {
    const uint32_t byte_offset = pack * kPackBytes;
    int32x4_t local = load_input_pack<kCastBf16ToFp16>(
        input, byte_offset, input_bytes);
    int32x4_t remote = *reinterpret_cast<const int32x4_t*>(
        reinterpret_cast<const uint8_t*>(peer_and_output) + byte_offset);
    int32x4_t reduced{};
    if (rank == 0) {
      quickreduce::packed_assign_add<ReduceT>(&reduced, &local);
      quickreduce::packed_assign_add<ReduceT>(&reduced, &remote);
    } else {
      quickreduce::packed_assign_add<ReduceT>(&reduced, &remote);
      quickreduce::packed_assign_add<ReduceT>(&reduced, &local);
    }
    store_output_pack<kCastBf16ToFp16>(peer_and_output, byte_offset, reduced);
  }

  // A following replay may overwrite rank_buffer as soon as its publish
  // kernel starts.  A DMA on the peer stream can still be consuming that
  // buffer after this rank's own DMA/add has completed, so acknowledge peer
  // consumption in the second eager/graph flag bank before the kernel exits.
  __syncthreads();
  const uint32_t flags_pair_offset = graph_mode ? 2 * kFlagsBankSize : 0;
  const uint32_t ack_bank_offset = flags_pair_offset + kFlagsBankSize;
  const uint32_t flag_index =
      blockIdx.x * kWorldSize * sizeof(uint32_t);
  if (thread == 0) {
    auto* local_ack = reinterpret_cast<uint32_t*>(
        rank_buffer + ack_bank_offset + flag_index + rank * sizeof(uint32_t));
    quickreduce::set_sync_flag(local_ack, flag_color);
    auto* peer_ack = reinterpret_cast<uint32_t*>(
        peer_buffer + ack_bank_offset + flag_index + peer * sizeof(uint32_t));
    quickreduce::wait_sync_flag(peer_ack, flag_color);
  }
}

template <int kAtoms>
void launch_cast(quickreduce::DeviceComms* communicator, Transport transport,
                 Schedule schedule, bool cast_bf16_to_fp16,
                 const torch::Tensor& input,
                 torch::Tensor& output, uint32_t input_bytes,
                 uint32_t num_tiles, uint32_t grid,
                 uint32_t launch_flag_color, hipStream_t stream) {
  if (cast_bf16_to_fp16) {
    if (schedule == Schedule::kBulk) {
      launch_transport<kAtoms, true>(
          communicator, transport, input, output, input_bytes, num_tiles,
          grid, launch_flag_color, stream);
    } else {
      launch_streaming_transport<kAtoms, true>(
          communicator, transport, input, output, input_bytes, num_tiles,
          grid, launch_flag_color, stream);
    }
  } else {
    if (schedule == Schedule::kBulk) {
      launch_transport<kAtoms, false>(
          communicator, transport, input, output, input_bytes, num_tiles,
          grid, launch_flag_color, stream);
    } else {
      launch_streaming_transport<kAtoms, false>(
          communicator, transport, input, output, input_bytes, num_tiles,
          grid, launch_flag_color, stream);
    }
  }
}

void oneshot(int64_t communicator_pointer, const torch::Tensor& input,
             torch::Tensor output, bool cast_bf16_to_fp16,
             int64_t transport_value, int64_t schedule_value,
             int64_t tile_kib,
             int64_t max_blocks) {
  TORCH_CHECK(communicator_pointer != 0,
              "QuickReduce communicator pointer must be non-zero");
  auto* communicator = reinterpret_cast<quickreduce::DeviceComms*>(
      communicator_pointer);
  TORCH_CHECK(communicator->status(),
              "QuickReduce communicator is not initialized");
  TORCH_CHECK(communicator->world_size == kWorldSize,
              "one-shot prototype requires TP2/world_size=2");
  TORCH_CHECK(communicator->rank >= 0 && communicator->rank < kWorldSize,
              "invalid QuickReduce rank");

  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "input and output must be CUDA/HIP tensors");
  TORCH_CHECK(input.get_device() == output.get_device(),
              "input and output must be on the same device");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16 &&
                  output.scalar_type() == at::ScalarType::BFloat16,
              "prototype requires BF16 input and output");
  TORCH_CHECK(input.sizes() == output.sizes(),
              "input and output shapes must match");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "input and output must be contiguous");
  TORCH_CHECK(input.data_ptr() != output.data_ptr(),
              "in-place operation is not supported");
  TORCH_CHECK(input.numel() > 0, "prototype requires a non-empty tensor");
  TORCH_CHECK(input.numel() % 8 == 0,
              "prototype requires a multiple of eight BF16 elements");
  TORCH_CHECK(input.nbytes() <= communicator->kMaxProblemSize,
              "input exceeds the registered QuickReduce buffer");
  TORCH_CHECK(input.nbytes() <=
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "input byte size exceeds the uint32 kernel ABI");
  TORCH_CHECK(transport_value >=
                      static_cast<int64_t>(Transport::kLocalPublish) &&
                  transport_value <=
                      static_cast<int64_t>(Transport::kRemotePublish),
              "transport must be 0 (local_publish) or 1 (remote_publish)");
  TORCH_CHECK(schedule_value >= static_cast<int64_t>(Schedule::kBulk) &&
                  schedule_value <=
                      static_cast<int64_t>(Schedule::kStreaming),
              "schedule must be 0 (bulk) or 1 (streaming)");
  TORCH_CHECK(tile_kib == 16 || tile_kib == 32 || tile_kib == 64,
              "tile_kib must be 16, 32, or 64");
  TORCH_CHECK(max_blocks > 0 && max_blocks <= kMaxGfx1201Blocks,
              "max_blocks must be in [1, 64]");

  const c10::cuda::CUDAGuard device_guard(input.device());
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, input.get_device()));
  TORCH_CHECK(std::string(properties.gcnArchName).find("gfx1201") !=
                  std::string::npos,
              "prototype is hard-gated to gfx1201, got ",
              properties.gcnArchName);

  const auto transport = static_cast<Transport>(transport_value);
  const auto schedule = static_cast<Schedule>(schedule_value);
  const uint32_t input_bytes = static_cast<uint32_t>(input.nbytes());
  const uint32_t tile_bytes = static_cast<uint32_t>(tile_kib * 1024);
  const uint32_t num_tiles = quickreduce::divceil(input_bytes, tile_bytes);
  const uint32_t grid =
      std::min<uint32_t>(num_tiles, static_cast<uint32_t>(max_blocks));

  const auto stream = at::cuda::getCurrentHIPStreamMasqueradingAsCUDA();
  hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
  HIP_CHECK(hipStreamIsCapturing(stream, &capture_status));
  const uint32_t launch_flag_color =
      capture_status == hipStreamCaptureStatusNone ? communicator->flag_color
                                                   : 0U;

  if (tile_kib == 16) {
    launch_cast<4>(communicator, transport, schedule, cast_bf16_to_fp16, input,
                   output, input_bytes, num_tiles, grid, launch_flag_color,
                   stream);
  } else if (tile_kib == 32) {
    launch_cast<8>(communicator, transport, schedule, cast_bf16_to_fp16, input,
                   output, input_bytes, num_tiles, grid, launch_flag_color,
                   stream);
  } else {
    launch_cast<16>(communicator, transport, schedule, cast_bf16_to_fp16,
                    input, output, input_bytes, num_tiles, grid,
                    launch_flag_color, stream);
  }
  HIP_CHECK(hipGetLastError());

  // One flag color is consumed per physical CTA, independent of how many
  // logical tiles it publishes.  Captured graphs use the device epoch bank.
  if (capture_status == hipStreamCaptureStatusNone) {
    const uint32_t colors =
        schedule == Schedule::kBulk ? 1U : quickreduce::divceil(num_tiles, grid);
    communicator->flag_color += colors;
    if (communicator->flag_color == 0U) {
      communicator->flag_color = 1U;
    }
  }
}

void dma_oneshot(int64_t communicator_pointer, const torch::Tensor& input,
                 torch::Tensor output, bool cast_bf16_to_fp16,
                 int64_t max_blocks) {
  TORCH_CHECK(communicator_pointer != 0,
              "QuickReduce communicator pointer must be non-zero");
  auto* communicator = reinterpret_cast<quickreduce::DeviceComms*>(
      communicator_pointer);
  TORCH_CHECK(communicator->status(),
              "QuickReduce communicator is not initialized");
  TORCH_CHECK(communicator->world_size == kWorldSize,
              "DMA prototype requires TP2/world_size=2");
  TORCH_CHECK(communicator->rank >= 0 && communicator->rank < kWorldSize,
              "invalid QuickReduce rank");
  TORCH_CHECK(input.is_cuda() && output.is_cuda(),
              "input and output must be CUDA/HIP tensors");
  TORCH_CHECK(input.get_device() == output.get_device(),
              "input and output must be on the same device");
  TORCH_CHECK(input.scalar_type() == at::ScalarType::BFloat16 &&
                  output.scalar_type() == at::ScalarType::BFloat16,
              "DMA prototype requires BF16 input and output");
  TORCH_CHECK(input.sizes() == output.sizes(),
              "input and output shapes must match");
  TORCH_CHECK(input.is_contiguous() && output.is_contiguous(),
              "input and output must be contiguous");
  TORCH_CHECK(input.data_ptr() != output.data_ptr(),
              "in-place operation is not supported");
  TORCH_CHECK(input.numel() > 0 && input.numel() % 8 == 0,
              "input must contain a positive multiple of eight elements");
  TORCH_CHECK(input.nbytes() <= communicator->kMaxProblemSize,
              "input exceeds the registered QuickReduce buffer");
  TORCH_CHECK(input.nbytes() <=
                  static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
              "input byte size exceeds the uint32 kernel ABI");
  TORCH_CHECK(max_blocks > 0 && max_blocks <= kMaxGfx1201Blocks,
              "max_blocks must be in [1, 64]");

  const c10::cuda::CUDAGuard device_guard(input.device());
  hipDeviceProp_t properties{};
  HIP_CHECK(hipGetDeviceProperties(&properties, input.get_device()));
  TORCH_CHECK(std::string(properties.gcnArchName).find("gfx1201") !=
                  std::string::npos,
              "DMA prototype is hard-gated to gfx1201, got ",
              properties.gcnArchName);

  const uint32_t input_bytes = static_cast<uint32_t>(input.nbytes());
  const uint32_t packs = input_bytes / kPackBytes;
  const uint32_t grid = std::min<uint32_t>(
      quickreduce::divceil(packs, kBlockThreads),
      static_cast<uint32_t>(max_blocks));
  const auto stream = at::cuda::getCurrentHIPStreamMasqueradingAsCUDA();
  hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
  HIP_CHECK(hipStreamIsCapturing(stream, &capture_status));
  const uint32_t launch_flag_color =
      capture_status == hipStreamCaptureStatusNone ? communicator->flag_color
                                                   : 0U;
  const dim3 block(kWavefrontX, kBlockThreads / kWavefrontX);
  if (cast_bf16_to_fp16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_dma_publish_wait_kernel<true>)), dim3(grid),
        block, 0, stream,
        reinterpret_cast<const nv_bfloat16*>(input.data_ptr()), input_bytes,
        communicator->rank, communicator->dbuffer_list,
        communicator->data_offset, launch_flag_color);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_dma_publish_wait_kernel<false>)), dim3(grid),
        block, 0, stream,
        reinterpret_cast<const nv_bfloat16*>(input.data_ptr()), input_bytes,
        communicator->rank, communicator->dbuffer_list,
        communicator->data_offset, launch_flag_color);
  }
  HIP_CHECK(hipGetLastError());

  const int peer = communicator->rank ^ 1;
  const void* peer_source =
      communicator->buffer_list[peer] + communicator->data_offset;
  hipPointerAttribute_t peer_attributes{};
  HIP_CHECK(hipPointerGetAttributes(&peer_attributes, peer_source));
  TORCH_CHECK(peer_attributes.type == hipMemoryTypeDevice,
              "peer IPC buffer is not device memory");
  HIP_CHECK(hipMemcpyPeerAsync(
      output.data_ptr(), input.get_device(), peer_source,
      peer_attributes.device, input.nbytes(), stream));

  if (cast_bf16_to_fp16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_dma_add_kernel<true>)), dim3(grid), block, 0,
        stream, reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), input_bytes,
        communicator->rank, communicator->dbuffer_list, launch_flag_color);
  } else {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME((tp2_dma_add_kernel<false>)), dim3(grid), block, 0,
        stream, reinterpret_cast<const nv_bfloat16*>(input.data_ptr()),
        reinterpret_cast<nv_bfloat16*>(output.data_ptr()), input_bytes,
        communicator->rank, communicator->dbuffer_list, launch_flag_color);
  }
  HIP_CHECK(hipGetLastError());

  if (capture_status == hipStreamCaptureStatusNone) {
    communicator->flag_color += 1U;
    if (communicator->flag_color == 0U) {
      communicator->flag_color = 1U;
    }
  }
}

pybind11::dict build_info() {
  pybind11::dict result;
  result["production_dispatch"] = false;
  result["architecture"] = "gfx1201-only runtime gate";
  result["world_size"] = kWorldSize;
  result["input_dtype"] = "bfloat16";
  result["reduce_modes"] =
      pybind11::make_tuple("native_bf16", "bf16_cast_to_fp16");
  result["transports"] =
      pybind11::make_tuple("local_publish", "remote_publish");
  result["schedules"] = pybind11::make_tuple("bulk", "streaming");
  result["tile_kib"] = pybind11::make_tuple(16, 32, 64);
  result["max_blocks"] = kMaxGfx1201Blocks;
  result["protocol"] =
      "one kernel, one peer payload, one release/acquire per physical CTA";
  result["dma_pipeline"] =
      "publish/wait kernel + hipMemcpyPeerAsync + local add/consume-ack kernel";
  return result;
}

}  // namespace qr_tp2_oneshot

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("oneshot", &qr_tp2_oneshot::oneshot,
             "Benchmark-only gfx1201 TP2 one-shot all-reduce");
  module.def("dma_oneshot", &qr_tp2_oneshot::dma_oneshot,
             "Benchmark-only gfx1201 TP2 DMA one-shot all-reduce");
  module.def("build_info", &qr_tp2_oneshot::build_info,
             "Return the compile-time prototype contract");
}
