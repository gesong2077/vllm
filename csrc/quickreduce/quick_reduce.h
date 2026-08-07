#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <hip/hip_runtime.h>
#include "quick_reduce_impl.cuh"

#define HIP_CHECK(err)                                                     \
  do {                                                                     \
    hipError_t err_ = (err);                                               \
    if (err_ != hipSuccess) {                                              \
      std::printf("HIP error %d at %s:%d. %s\n", err_, __FILE__, __LINE__, \
                  hipGetErrorString(err_));                                \
      throw std::runtime_error("HIP error");                               \
    }                                                                      \
  } while (0)

namespace quickreduce {
using fptr_t = int64_t;
static_assert(sizeof(void*) == sizeof(fptr_t));

template <typename AllReduceKernel, typename T>
__global__ __quickreduce_launch_bounds_two_shot__ static void
allreduce_prototype_twoshot(T const* A, T* B, uint32_t N, uint32_t num_blocks,
                            int rank, uint8_t** dbuffer_list,
                            uint32_t data_offset, uint32_t flag_color,
                            int64_t data_size_per_phase) {
  int block = blockIdx.x;
  int grid = gridDim.x;
  const bool graph_mode = flag_color == 0;
  __shared__ uint32_t graph_flag_base;
  if (graph_mode) {
    if (threadIdx.x == 0 && threadIdx.y == 0) {
      constexpr uint32_t kGraphEpochsOffset =
          4 * AllReduceKernel::kWorldSize * kMaxNumBlocks * sizeof(uint32_t);
      auto* graph_epochs = reinterpret_cast<uint32_t*>(
          dbuffer_list[rank] + kGraphEpochsOffset);
      const uint32_t logical_tiles = divceil(num_blocks - block, grid);
      // Reserve one contiguous color range per physical CTA and replay. This
      // costs one device atomic per CTA, while keeping every logical tile in
      // the graph-only flag bank with a unique color.
      graph_flag_base =
          atomicAdd(&graph_epochs[blockIdx.x], logical_tiles) + 1U;
    }
    __syncthreads();
    flag_color = graph_flag_base;
  }

  while (block < num_blocks) {
    AllReduceKernel::run(A, B, N, block, rank, dbuffer_list, data_offset,
                         flag_color, graph_mode, data_size_per_phase);
    block += grid;
    flag_color++;
  }
}

#define TWOSHOT_DISPATCH(__codec)                                           \
  if (world_size == 2) {                                                    \
    using LineCodec = __codec<T, 2>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       launch_flag_color, this->kMaxProblemSize);           \
  } else if (world_size == 4) {                                             \
    using LineCodec = __codec<T, 4>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       launch_flag_color, this->kMaxProblemSize);           \
  } else if (world_size == 8) {                                             \
    using LineCodec = __codec<T, 8>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       launch_flag_color, this->kMaxProblemSize);           \
  }

// INT3 only retains good performance on TP2 (world_size == 2). On TP4/TP8
// the 3-bit codec's pack/unpack overhead outweighs the reduced communication
// volume, so INT3 is restricted to a TP2-only dispatch here.
#define TWOSHOT_DISPATCH_TP2_ONLY(__codec)                                  \
  if (world_size == 2) {                                                    \
    using LineCodec = __codec<T, 2>;                                        \
    using AllReduceKernel = AllReduceTwoshot<T, LineCodec, cast_bf2half>;   \
    hipLaunchKernelGGL((allreduce_prototype_twoshot<AllReduceKernel, T>),   \
                       dim3(grid), dim3(kBlockTwoShot), 0, stream, A, B, N, \
                       num_blocks, rank, dbuffer_list, data_offset,         \
                       launch_flag_color, this->kMaxProblemSize);           \
  } else {                                                                  \
    throw std::runtime_error(                                               \
        "INT3 quick all-reduce is only supported for world_size == 2 "      \
        "(TP2); use INT4/NONE for larger world sizes.");                    \
  }

enum QuickReduceQuantLevel {
  // Keep these ids in sync with Python QuickReduceRegime enum.
  F16 = 0,   // full-precision fp16/bf16 communication
  INT8 = 1,  // symmetric int8 + per-block scale
  INT6 = 2,  // symmetric int6 + per-block scale
  INT4 = 3,  // symmetric int4 + per-block scale
  INT3 = 4,  // symmetric int3 + per-block scale (TP2 only)
};

struct DeviceComms {
  // Max problem size is 2GB (in bytes) or half of uint32_t max value.
  int64_t kMaxProblemSize =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;

  // Max TP-8
  static int constexpr kMaxWorldSize = 8;

  bool initialized = false;
  uint32_t flag_color = 1;
  uint32_t max_grid_blocks = kMaxNumBlocks;
  int world_size;
  int rank;

  uint8_t* dbuffer;
  uint8_t** dbuffer_list;
  hipIpcMemHandle_t buffer_ipc_handle;
  std::vector<hipIpcMemHandle_t> all_buffer_ipc_handles;
  std::vector<uint8_t*> buffer_list;
  uint32_t data_offset;

  DeviceComms() : initialized(false), world_size(1), rank(0) {}
  ~DeviceComms() { destroy(); }

  void init(int world_size, int rank,
            std::optional<int64_t> max_problem_size = std::nullopt) {
    destroy();
    this->world_size = world_size;
    this->rank = rank;
    if (max_problem_size.has_value() && max_problem_size.value() > 0) {
      if (max_problem_size.value() >
          static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1) {
        throw std::runtime_error(
            "QuickReduce max_problem_size must not exceed 2 GiB");
      }
      this->kMaxProblemSize = max_problem_size.value();
    }
    max_grid_blocks = kMaxNumBlocks;
    int device = 0;
    hipDeviceProp_t device_prop{};
    HIP_CHECK(hipGetDevice(&device));
    HIP_CHECK(hipGetDeviceProperties(&device_prop, device));
    if (std::string(device_prop.gcnArchName).find("gfx1201") !=
        std::string::npos) {
      // A 64-block grid stays within R9700's 64-CU scheduling capacity and
      // avoids oversubscribing a peer-spinning collective. Large messages are
      // balanced across several logical tiles per resident CTA below.
      max_grid_blocks = 64;
    }
    if (const char* value =
            std::getenv("VLLM_ROCM_GFX1201_QUICK_REDUCE_MAX_BLOCKS")) {
      char* end = nullptr;
      errno = 0;
      const unsigned long requested = std::strtoul(value, &end, 10);
      if (value[0] == '-' || errno == ERANGE || end == value || *end != '\0' ||
          requested == 0) {
        throw std::runtime_error(
            "VLLM_ROCM_GFX1201_QUICK_REDUCE_MAX_BLOCKS must be a "
            "positive integer");
      }
      max_grid_blocks = static_cast<uint32_t>(
          std::min<unsigned long>(requested, kMaxNumBlocks));
    }
    // Allocate buffer size for worst case: F16 2-stage buffer.
    // Eager and captured graphs use disjoint pairs of peer-visible flag banks,
    // followed by one rank-local device epoch bank.  A captured graph replays
    // the same host launch arguments indefinitely, so its kernel allocates a
    // fresh epoch from device memory.  Keeping the phase banks disjoint also
    // makes the first replay safe after an eager launch whose last color was
    // numerically equal to the first device epoch.
    uint32_t flags_buffer_size =
        (4 * world_size + 1) * kMaxNumBlocks * sizeof(uint32_t);
    const int64_t data_buffer_size = 2 * this->kMaxProblemSize;
    int64_t total_buffer_size = flags_buffer_size + data_buffer_size;
    data_offset = flags_buffer_size;
    HIP_CHECK(hipExtMallocWithFlags((void**)&dbuffer, total_buffer_size,
                                    hipDeviceMallocUncached));

    // Clear the flags buffer.
    HIP_CHECK(hipMemset(dbuffer, 0, flags_buffer_size));

    // Device-side list of IPC buffers.
    buffer_list.resize(world_size);
    HIP_CHECK(hipMalloc(&dbuffer_list, world_size * sizeof(uint8_t*)));

    // Create IPC handles for rank's communication buffer.
    all_buffer_ipc_handles.resize(world_size);
    HIP_CHECK(hipIpcGetMemHandle(&buffer_ipc_handle, dbuffer));

    initialized = true;
  }
  int get_world_size() { return world_size; }
  int get_rank() { return rank; }
  bool status() { return initialized; }
  hipIpcMemHandle_t const get_handle() { return buffer_ipc_handle; }

  void destroy() {
    if (initialized) {
      for (int i = 0; i < world_size; i++) {
        if (i != rank) {
          HIP_CHECK(hipIpcCloseMemHandle(dbuffer_list[i]));
        }
      }

      HIP_CHECK(hipFree(dbuffer));
      HIP_CHECK(hipFree(dbuffer_list));

      initialized = false;
    }
  }

  void open_ipc_handles(std::vector<hipIpcMemHandle_t> const& ipc_handles) {
    assert(ipc_handles.size() == all_buffer_ipc_handles.size());
    for (int i = 0; i < world_size; i++) {
      all_buffer_ipc_handles[i] = ipc_handles[i];
    }

    // Open device memory access to the IPC communication buffers.
    // Note: For our own rank, we do not need to open a handle.
    for (int i = 0; i < world_size; i++) {
      if (i != rank) {
        HIP_CHECK(hipIpcOpenMemHandle((void**)&buffer_list[i],
                                      all_buffer_ipc_handles[i],
                                      hipIpcMemLazyEnablePeerAccess));
      } else {
        buffer_list[i] = dbuffer;
      }
    }

    HIP_CHECK(hipMemcpy(dbuffer_list, buffer_list.data(),
                        world_size * sizeof(uint8_t*), hipMemcpyHostToDevice));
  }

  template <typename T, bool cast_bf2half>
  void allreduce(T const* A, T* B, uint32_t N, int quant_level,
                 hipStream_t stream) {
    if (world_size != 2 && world_size != 4 && world_size != 8) {
      throw std::runtime_error("All Reduce not supported for world_size = " +
                               std::to_string(world_size));
    }
    if (N == 0) {
      return;
    }

    // Configuration.
    uint32_t msg_size = N * sizeof(T);
    uint32_t num_blocks = divceil(msg_size, kTileSize);
    // Choose a balanced physical grid under the configured cap.  Launching
    // min(cap, num_blocks) directly can leave a small subset of CTAs doing an
    // extra logical tile while most CTAs retire, which is particularly costly
    // when the inherited MI300 cap (1216) runs on a 64-CU R9700.  This form
    // keeps every CTA's loop count equal or within one tile.
    const uint32_t logical_tiles_per_block =
        divceil(num_blocks, max_grid_blocks);
    uint32_t grid = divceil(num_blocks, logical_tiles_per_block);
    const uint32_t logical_tiles_per_launch = divceil(num_blocks, grid);
    // An eager CTA uses a consecutive color range while walking logical
    // tiles. Avoid crossing the graph sentinel (zero) inside that range.
    if (flag_color == 0 ||
        flag_color > std::numeric_limits<uint32_t>::max() -
                         logical_tiles_per_launch) {
      flag_color = 1;
    }
    uint32_t launch_flag_color = flag_color;
    hipStreamCaptureStatus capture_status = hipStreamCaptureStatusNone;
    HIP_CHECK(hipStreamIsCapturing(stream, &capture_status));
    if (capture_status != hipStreamCaptureStatusNone) {
      // Zero is a sentinel telling the kernel to allocate a fresh epoch from
      // device memory on every graph replay.
      launch_flag_color = 0;
    }
    auto quant_level_ = static_cast<QuickReduceQuantLevel>(quant_level);
    switch (quant_level_) {
      case QuickReduceQuantLevel::INT8:
        TWOSHOT_DISPATCH(CodecQ8)
        break;
      case QuickReduceQuantLevel::INT6:
        TWOSHOT_DISPATCH(CodecQ6)
        break;
      case QuickReduceQuantLevel::INT4:
        TWOSHOT_DISPATCH(CodecQ4)
        break;
      case QuickReduceQuantLevel::INT3:
        TWOSHOT_DISPATCH_TP2_ONLY(CodecQ3)
        break;
      default:
        TWOSHOT_DISPATCH(CodecFP)
        break;
    }
    HIP_CHECK(cudaGetLastError());
    // Rotate the flag color.
    // Each physical block advances the color once per logical tile it handles
    // in allreduce_prototype_twoshot.  Advance by that loop count—not by the
    // number of tensor elements—so colors remain unique without needlessly
    // wrapping the 32-bit namespace on large prefill tensors.
    flag_color += logical_tiles_per_launch;
    // Zero is reserved as the graph-capture launch sentinel.  It is safe for
    // a device-allocated graph epoch to wrap to zero after the branch inside
    // the kernel, but an eager launch must never enter through that branch.
    if (flag_color == 0) {
      flag_color = 1;
    }
  }
};

}  // namespace quickreduce
