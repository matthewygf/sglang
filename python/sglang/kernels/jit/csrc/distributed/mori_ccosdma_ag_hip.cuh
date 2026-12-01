#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <mori/cco/cco.hpp>
#include <mori/utils/hip_compat.hpp>
#include <tvm/ffi/error.h>

// Match MORI's uncached VMM path, without relying on its older-version fallbacks.
static_assert(HIP_VERSION > 70051831, "CCO SDMA AllGather requires uncached HIP VMM");

namespace sglang::mori_ccosdma_ag {

using namespace mori::cco;
constexpr int kRanks = 8;
constexpr int kThreads = 256;
constexpr size_t kPackBytes = 16;

// Prefix of the symmetric window, followed by two rank-indexed inboxes.
// Each inbox has kRanks * capacity bytes; the self slice is unused.
struct State {
  uint64_t dev_epoch;          // next post (owned by the post stream)
  uint64_t copy_epoch;         // next consume (owned by the copy stream)
  uint64_t credit[2][kRanks];  // most recently consumed epoch, indexed by consumer
  alignas(64) uint32_t done_blocks;
};
static_assert(sizeof(State) % kPackBytes == 0);

__host__ inline int64_t window_bytes(int64_t capacity) {
  return sizeof(State) + 2 * kRanks * capacity;
}

__device__ inline size_t inbox(uint64_t epoch, size_t capacity) {
  return sizeof(State) + (epoch & 1) * kRanks * capacity;
}

// Control state is polled through an uncached window. The two dense data
// slots are separate, cached VMM mappings read directly by the consumer GEMM.
struct OneHopState {
  alignas(128) uint64_t dev_epoch;
  alignas(128) uint64_t wait_epoch;
  alignas(128) uint64_t consume_epoch;
  alignas(128) uint64_t credit[2][kRanks];
};
static_assert(sizeof(OneHopState) <= 4096);

__device__ inline bool connected(const ccoDevComm* comm) {
  const auto& sdma = comm->sdma;
  // Checking the host shadow alone cannot detect a disconnected individual pair.
  for (int peer = 0; peer < kRanks; ++peer) {
    if (peer == comm->lsaRank) continue;
    if (!sdma.peerSignalPtrs[peer]) {
      return false;
    }
    for (uint32_t q = 0; q < sdma.sdmaNumQueue; ++q) {
      if (!sdma.deviceHandles[peer * sdma.sdmaNumQueue + q]) {
        return false;
      }
    }
  }
  return true;
}

__global__ void init_kernel(ccoWindow_t win, const ccoDevComm* comm, int32_t* ok_flag) {
  if (!connected(comm)) {
    *ok_flag = 0;
    return;
  }
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  *state = State{};
  state->dev_epoch = state->copy_epoch = 1;
  *ok_flag = 1;
}

// f39fa765 lacks public putPtr, but its own window put resolves the two VAs
// and immediately calls this same raw-address dispatch. Use the public entry
// point when present, without making a fake window descriptor on the old pin.
template <typename Sdma>
__device__ inline void put_from_input(Sdma sdma, int peer, void* dst, const void* src, size_t bytes, int q) {
  auto* source = const_cast<void*>(src);  // MORI does not write the source.
  if constexpr (requires { sdma.template putPtr<ccoCoopThread, false, true>(peer, dst, source, bytes, q); }) {
    sdma.template putPtr<ccoCoopThread, false, true>(peer, dst, source, bytes, q);
  } else {
    const auto& comm = sdma.comm;
    ccoSdmaDispatchChunked<ccoCoopThread, false, true, ccoSdmaOptFlagsDefault, ccoSdmaThreadIndependent>(
        comm.sdma, peer, comm.sdma.sdmaNumQueue, dst, source, bytes, q, comm.lsaRank, comm.lsaSize);
  }
}

template <bool WaitInPost>
__device__ inline void post_impl(
    ccoWindow_t win, const ccoDevComm* comm, const char* input, size_t capacity, size_t bytes) {
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  const uint64_t epoch = state->dev_epoch;
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  const int q = threadIdx.x % queues;
  const int rank = comm->lsaRank;
  if (peer < kRanks && epoch > 2) {
    auto* credit = impl::global(&state->credit[epoch & 1][peer]);
    while (__hip_atomic_load(credit, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch - 2) {
      __builtin_amdgcn_s_sleep(2);
    }
  }
  if (peer < kRanks && peer != rank) {
    // Split in dwords so even a 16-byte shard has a non-empty stripe on
    // each of four queues. Every queue must advance its signal each epoch.
    const size_t dwords = bytes / sizeof(uint32_t);
    const size_t begin = (dwords * q / queues) * sizeof(uint32_t);
    const size_t end = (dwords * (q + 1) / queues) * sizeof(uint32_t);
    const size_t dst_offset = inbox(epoch, capacity) + rank * capacity + begin;
    put_from_input(ccoSdma{*comm}, peer, ccoGetLsaPeerPtr(win, peer, dst_offset), input + begin, end - begin, q);
  }
  if constexpr (WaitInPost) {
    // Ring every outgoing doorbell before any lane drains or waits.
    __syncthreads();
  }
  if (peer < kRanks && peer != rank) {
    // The post-stream dependency (and allocator record_stream) must cover
    // every outbound engine read, not only packet submission.
    ccoSdma{*comm}.quietQueue<ccoCoopThread>(peer, q);
    if constexpr (WaitInPost) {
      // Both epochs start at 1 and advance once per collective.
      ccoSdma{*comm}.waitSignal(peer, q, epoch);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) state->dev_epoch = epoch + 1;
}

__global__ void ag_post_kernel(ccoWindow_t win, const ccoDevComm* comm, const char* input, size_t capacity, size_t bytes) {
  post_impl<false>(win, comm, input, capacity, bytes);
}

__global__ __launch_bounds__(64) void ag_post_and_wait_kernel(
    ccoWindow_t win, const ccoDevComm* comm, const char* input, size_t capacity, size_t bytes) {
  post_impl<true>(win, comm, input, capacity, bytes);
}

__global__ void ag_wait_kernel(ccoWindow_t win, const ccoDevComm* comm) {
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  if (peer < kRanks && peer != comm->lsaRank) {
    const auto* state = static_cast<const State*>(ccoGetLocalPtr(win));
    // One signal per (sender, receiver, queue) per epoch; never clear counters.
    ccoSdma{*comm}.waitSignal(peer, threadIdx.x % queues, state->copy_epoch);
    // waitSignal uses a relaxed system load (including on the image pin).
    __threadfence_system();
  }
}

template <bool ReadDirect>
__device__ inline void ag_copy_and_release_impl(
    ccoWindow_t win, const ccoDevComm* comm, const char* input, char* output, size_t capacity, size_t bytes) {
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  const uint64_t epoch = state->copy_epoch;
  // The AQL kernel boundary after the signal wait invalidates L2 across XCDs.
  const auto* local_inbox = reinterpret_cast<const char*>(ccoGetLocalPtr(win)) + inbox(epoch, capacity);
  const size_t packs = bytes / kPackBytes;
  const int rank = comm->lsaRank;
  for (size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < kRanks * packs; idx += gridDim.x * blockDim.x) {
    const int p = idx / packs;
    const size_t j = idx - p * packs;
    const char* shard = ReadDirect && p == rank ? input : local_inbox + p * capacity;
    reinterpret_cast<uint4*>(output)[idx] = reinterpret_cast<const uint4*>(shard)[j];
  }
  // Return credits only after every block has finished reading the inbox slot.
  __syncthreads();
  __shared__ bool is_last;
  if (threadIdx.x == 0) {
    const uint32_t prev =
        __hip_atomic_fetch_add(impl::global(&state->done_blocks), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    is_last = (prev == gridDim.x - 1);
  }
  __syncthreads();
  if (is_last) {
    if (threadIdx.x < kRanks) {
      auto* sender = static_cast<State*>(ccoGetLsaPeerPtr(win, threadIdx.x));
      __hip_atomic_store(
          impl::global(&sender->credit[epoch & 1][rank]), epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (threadIdx.x == 0) {
      state->done_blocks = 0;
      state->copy_epoch = epoch + 1;
    }
  }
}

__global__ void ag_copy_and_release_kernel(
    ccoWindow_t win, const ccoDevComm* comm, const char* input, char* output, size_t capacity, size_t bytes) {
  // Self is never sent through SDMA, so this path must read the local input.
  ag_copy_and_release_impl<true>(win, comm, input, output, capacity, bytes);
}

__global__ void onehop_init_kernel(ccoWindow_t ctrl_win, const ccoDevComm* comm, int32_t* ok_flag) {
  if (!connected(comm)) {
    *ok_flag = 0;
    return;
  }
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  *state = OneHopState{};
  state->dev_epoch = state->wait_epoch = state->consume_epoch = 1;
  *ok_flag = 1;
}

__global__ __launch_bounds__(64) void onehop_ag_post_kernel(
    ccoWindow_t ctrl_win, ccoWindow_t data_win, const ccoDevComm* comm,
    const char* input, size_t capacity, size_t bytes) {
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const uint64_t epoch = state->dev_epoch;
  const int slot = epoch & 1;
  // Include self: the following self-copy must not race the prior GEMM.
  if (threadIdx.x < kRanks && epoch > 2) {
    auto* credit = impl::global(&state->credit[slot][threadIdx.x]);
    while (__hip_atomic_load(credit, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < epoch - 2) {
      __builtin_amdgcn_s_sleep(2);
    }
  }
  __syncthreads();
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  const int q = threadIdx.x % queues;
  const int rank = comm->lsaRank;
  if (peer < kRanks && peer != rank) {
    const size_t dwords = bytes / sizeof(uint32_t);
    const size_t begin = (dwords * q / queues) * sizeof(uint32_t);
    const size_t end = (dwords * (q + 1) / queues) * sizeof(uint32_t);
    const size_t offset = slot * kRanks * capacity + rank * bytes + begin;
    put_from_input(ccoSdma{*comm}, peer, ccoGetLsaPeerPtr(data_win, peer, offset), input + begin, end - begin, q);
  }
  __syncthreads();
  if (threadIdx.x == 0) state->dev_epoch = epoch + 1;
}

__global__ void onehop_self_copy_kernel(const uint4* input, uint4* local_shard, size_t packs) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += gridDim.x * blockDim.x) {
    local_shard[i] = input[i];
  }
}

__global__ __launch_bounds__(64) void onehop_ag_wait_kernel(ccoWindow_t ctrl_win, const ccoDevComm* comm) {
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const uint64_t epoch = state->wait_epoch;
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  const int q = threadIdx.x % queues;
  if (peer < kRanks && peer != comm->lsaRank) {
    ccoSdma{*comm}.quietQueue<ccoCoopThread>(peer, q);
    ccoSdma{*comm}.waitSignal(peer, q, epoch);
    __threadfence_system();
  }
  __syncthreads();
  if (threadIdx.x == 0) state->wait_epoch = epoch + 1;
}

__global__ __launch_bounds__(64) void onehop_ag_release_credit_kernel(
    ccoWindow_t ctrl_win, const ccoDevComm* comm) {
  auto* state = static_cast<OneHopState*>(ccoGetLocalPtr(ctrl_win));
  const uint64_t epoch = state->consume_epoch;
  if (threadIdx.x < kRanks) {
    auto* peer_state = static_cast<OneHopState*>(ccoGetLsaPeerPtr(ctrl_win, threadIdx.x));
    __hip_atomic_store(impl::global(&peer_state->credit[epoch & 1][comm->lsaRank]),
                       epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  }
  __syncthreads();
  if (threadIdx.x == 0) state->consume_epoch = epoch + 1;
}

inline void check_hip(hipError_t status) {
  TVM_FFI_CHECK(status == hipSuccess, RuntimeError) << hipGetErrorString(status);
}

// This is a HOST pointer from the Cython DevComm, not the address passed to kernels.
inline bool has_queues(int64_t host_comm, int64_t queues) {
  const auto& s = reinterpret_cast<const ccoDevComm*>(host_comm)->sdma;
  return (queues == 1 || queues == 2 || queues == 4) && s.sdmaNumQueue == queues && s.deviceHandles && s.signalBuf &&
         s.peerSignalPtrs;
}

inline void init(int64_t window, int64_t device_comm, int64_t ok_flag, int64_t stream) {
  init_kernel<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<ccoWindow_t>(window),
      reinterpret_cast<const ccoDevComm*>(device_comm),
      reinterpret_cast<int32_t*>(ok_flag));
  check_hip(hipGetLastError());
}

inline void post_sdma(
    int64_t window,
    int64_t device_comm,
    int64_t input,
    int64_t capacity,
    int64_t bytes,
    bool copy_on_same_stream,
    int64_t stream) {
  auto win = reinterpret_cast<ccoWindow_t>(window);
  auto comm = reinterpret_cast<const ccoDevComm*>(device_comm);
  auto src = reinterpret_cast<const char*>(input);
  auto s = reinterpret_cast<hipStream_t>(stream);
  if (copy_on_same_stream) {
    ag_post_and_wait_kernel<<<1, 64, 0, s>>>(win, comm, src, capacity, bytes);
  } else {
    ag_post_kernel<<<1, 64, 0, s>>>(win, comm, src, capacity, bytes);
  }
  check_hip(hipGetLastError());
}

inline void wait_and_copy(
    int64_t window,
    int64_t device_comm,
    int64_t input,
    int64_t output,
    int64_t capacity,
    int64_t bytes,
    bool copy_on_same_stream,
    int64_t stream) {
  auto win = reinterpret_cast<ccoWindow_t>(window);
  auto comm = reinterpret_cast<const ccoDevComm*>(device_comm);
  auto s = reinterpret_cast<hipStream_t>(stream);
  const int64_t packs = bytes / static_cast<int64_t>(kPackBytes);
  TVM_FFI_CHECK(packs > 0, ValueError) << "AllGather requires at least one pack";
  constexpr int64_t max_blocks = 2048;
  const int64_t blocks = (kRanks * packs + kThreads - 1) / kThreads;
  const unsigned grid = blocks < max_blocks ? blocks : max_blocks;
  if (!copy_on_same_stream) {
    ag_wait_kernel<<<1, 64, 0, s>>>(win, comm);
    check_hip(hipGetLastError());
  }
  ag_copy_and_release_kernel<<<grid, kThreads, 0, s>>>(
      win, comm, reinterpret_cast<const char*>(input), reinterpret_cast<char*>(output), capacity, bytes);
  check_hip(hipGetLastError());
}

inline void onehop_init(int64_t ctrl, int64_t device_comm, int64_t ok_flag, int64_t stream) {
  onehop_init_kernel<<<1, 1, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<ccoWindow_t>(ctrl), reinterpret_cast<const ccoDevComm*>(device_comm),
      reinterpret_cast<int32_t*>(ok_flag));
  check_hip(hipGetLastError());
}

inline void onehop_post_and_self_copy_and_wait(
    int64_t ctrl, int64_t data, int64_t device_comm, int64_t input, int64_t local_shard,
    int64_t capacity, int64_t bytes, int64_t stream) {
  auto ctrl_win = reinterpret_cast<ccoWindow_t>(ctrl);
  auto comm = reinterpret_cast<const ccoDevComm*>(device_comm);
  auto s = reinterpret_cast<hipStream_t>(stream);
  onehop_ag_post_kernel<<<1, 64, 0, s>>>(
      ctrl_win, reinterpret_cast<ccoWindow_t>(data), comm, reinterpret_cast<const char*>(input), capacity, bytes);
  check_hip(hipGetLastError());
  // Use the original local mapping, the same VA that the GEMM reads.
  onehop_self_copy_kernel<<<16, 256, 0, s>>>(
      reinterpret_cast<const uint4*>(input), reinterpret_cast<uint4*>(local_shard), bytes / kPackBytes);
  check_hip(hipGetLastError());
  onehop_ag_wait_kernel<<<1, 64, 0, s>>>(ctrl_win, comm);
  check_hip(hipGetLastError());
}

inline void onehop_release_credit(int64_t ctrl, int64_t device_comm, int64_t stream) {
  onehop_ag_release_credit_kernel<<<1, 64, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<ccoWindow_t>(ctrl), reinterpret_cast<const ccoDevComm*>(device_comm));
  check_hip(hipGetLastError());
}

inline hipMemAllocationProp ext_prop(int device, hipMemAllocationHandleType type) {
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.requestedHandleType = type;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  prop.allocFlags.gpuDirectRDMACapable = 1;
  return prop;
}

// Match MORI's communicator probe: an external handle must export as the
// same type as the communicator's own allocations.
inline hipMemAllocationHandleType ext_handle_type(int device) {
  auto prop = ext_prop(device, hipMemHandleTypeFabricCompat);
  size_t gran = 0;
  hipMemGenericAllocationHandle_t handle{};
  if (hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended) == hipSuccess &&
      gran > 0 && hipMemCreate(&handle, gran, &prop, 0) == hipSuccess) {
    hipMemFabricHandle_compat_t fabric;
    const auto status = hipMemExportToShareableHandle(&fabric, handle, hipMemHandleTypeFabricCompat, 0);
    check_hip(hipMemRelease(handle));
    if (status == hipSuccess) return hipMemHandleTypeFabricCompat;
  }
  (void)hipGetLastError();  // Clear the expected probe failure before launching kernels.
  return hipMemHandleTypePosixFileDescriptor;
}

inline int64_t ext_vmm_alloc(int64_t size) {
  TVM_FFI_CHECK(size > 0, ValueError) << "invalid external VMM size";
  int runtime_version = 0;
  check_hip(hipRuntimeGetVersion(&runtime_version));
  // Stock ROCm 7.2's hipMemRetainAllocationHandle does not add a reference,
  // but MORI ccoMemImport drops one on teardown. Require a runtime with the
  // fix (ROCm/rocm-systems#2696; first tagged HIP build 7.12.60590).
  TVM_FFI_CHECK(runtime_version >= 71260590, RuntimeError)
      << "one-hop CCO SDMA requires HIP with refcounted VMM import (7.12.60590 or newer)";
  int device;
  check_hip(hipGetDevice(&device));
  auto prop = ext_prop(device, ext_handle_type(device));
  size_t gran = 0;
  check_hip(hipMemGetAllocationGranularity(&gran, &prop, hipMemAllocationGranularityRecommended));
  TVM_FFI_CHECK(gran > 0, RuntimeError) << "invalid HIP VMM granularity";
  const size_t aligned = (static_cast<size_t>(size) + gran - 1) / gran * gran;
  hipMemGenericAllocationHandle_t handle{};
  check_hip(hipMemCreate(&handle, aligned, &prop, 0));
  void* ptr = nullptr;
  bool mapped = false;
  try {
    check_hip(hipMemAddressReserve(&ptr, aligned, gran, nullptr, 0));
    check_hip(hipMemMap(ptr, aligned, 0, handle, 0));
    mapped = true;
    hipMemAccessDesc access{};
    access.location = prop.location;
    access.flags = hipMemAccessFlagsProtReadWrite;
    check_hip(hipMemSetAccess(ptr, aligned, &access, 1));
    check_hip(hipMemRelease(handle));  // The mapping retains the allocation.
  } catch (...) {
    if (mapped) (void)hipMemUnmap(ptr, aligned);
    if (ptr) (void)hipMemAddressFree(ptr, aligned);
    (void)hipMemRelease(handle);
    throw;
  }
  return reinterpret_cast<int64_t>(ptr);
}

inline void ext_vmm_free(int64_t ptr, int64_t size) {
  void* base = nullptr;
  size_t aligned = 0;
  auto* address = reinterpret_cast<void*>(ptr);
  check_hip(hipMemGetAddressRange(&base, &aligned, address));
  TVM_FFI_CHECK(address == base && size > 0 && static_cast<size_t>(size) <= aligned, ValueError)
      << "invalid external VMM range";
  check_hip(hipMemUnmap(base, aligned));
  check_hip(hipMemAddressFree(base, aligned));
}

}  // namespace sglang::mori_ccosdma_ag
