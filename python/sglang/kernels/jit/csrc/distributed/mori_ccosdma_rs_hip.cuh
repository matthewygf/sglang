#pragma once

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hip/hip_version.h>
#include <mori/cco/cco.hpp>
#include <tvm/ffi/error.h>

// Match MORI's uncached VMM path, without relying on its older-version fallbacks.
static_assert(HIP_VERSION > 70051831, "CCO SDMA ReduceScatter requires uncached HIP VMM");

namespace sglang::mori_ccosdma_rs {

using namespace mori::cco;
constexpr int kRanks = 8;
constexpr int kThreads = 256;
constexpr size_t kPackBytes = 16;

// Prefix of the symmetric window, followed by two rank-indexed inboxes.
// Each inbox has kRanks * capacity bytes; the self slice is unused.
struct alignas(16) State {
  uint64_t dev_epoch;          // next post (owned by the post stream)
  uint64_t reduce_epoch;       // next consume (owned by the reduce stream)
  uint64_t credit[2][kRanks];  // most recently consumed epoch, indexed by consumer
};

__host__ inline int64_t window_bytes(int64_t capacity) {
  return sizeof(State) + 2 * kRanks * capacity;
}

__device__ inline size_t inbox(uint64_t epoch, size_t capacity) {
  return sizeof(State) + (epoch & 1) * kRanks * capacity;
}

__global__ void init_kernel(ccoWindow_t win, const ccoDevComm* comm, int32_t* ok_flag) {
  const auto& sdma = comm->sdma;
  // Checking the host shadow alone cannot detect a disconnected individual pair.
  for (int peer = 0; peer < kRanks; ++peer) {
    if (peer == comm->lsaRank) continue;
    if (!sdma.peerSignalPtrs[peer]) {
      *ok_flag = 0;
      return;
    }
    for (uint32_t q = 0; q < sdma.sdmaNumQueue; ++q) {
      if (!sdma.deviceHandles[peer * sdma.sdmaNumQueue + q]) {
        *ok_flag = 0;
        return;
      }
    }
  }
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  *state = State{};
  state->dev_epoch = state->reduce_epoch = 1;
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

__global__ void post_kernel(ccoWindow_t win, const ccoDevComm* comm, const char* input, size_t capacity, size_t bytes) {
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
    put_from_input(
        ccoSdma{*comm}, peer, ccoGetLsaPeerPtr(win, peer, dst_offset), input + peer * bytes + begin, end - begin, q);
    // The post-stream dependency (and allocator record_stream) must cover
    // every outbound engine read, not only packet submission.
    ccoSdma{*comm}.quietQueue<ccoCoopThread>(peer, q);
  }
  __syncthreads();
  if (threadIdx.x == 0) state->dev_epoch = epoch + 1;
}

__global__ void wait_kernel(ccoWindow_t win, const ccoDevComm* comm) {
  const int queues = comm->sdma.sdmaNumQueue;
  const int peer = threadIdx.x / queues;
  if (peer < kRanks && peer != comm->lsaRank) {
    const auto* state = static_cast<const State*>(ccoGetLocalPtr(win));
    // One signal per (sender, receiver, queue) per epoch; never clear counters.
    ccoSdma{*comm}.waitSignal(peer, threadIdx.x % queues, state->reduce_epoch);
    // waitSignal uses a relaxed system load (including on the image pin).
    __threadfence_system();
  }
}

template <typename T>
struct alignas(kPackBytes) Values {
  T data[kPackBytes / sizeof(T)];
};

template <typename T>
__global__ void reduce_kernel(ccoWindow_t win, const char* input, T* output, size_t capacity, size_t packs) {
  using V = Values<T>;
  const auto* state = static_cast<const State*>(ccoGetLocalPtr(win));
  const auto* base = static_cast<const char*>(ccoGetLocalPtr(win, inbox(state->reduce_epoch, capacity)));
  const int rank = win->lsaRank;
  const char* local = input + rank * packs * kPackBytes;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < packs; i += gridDim.x * blockDim.x) {
    float sum[kPackBytes / sizeof(T)]{};
#pragma unroll
    for (int peer = 0; peer < kRanks; ++peer) {
      V v;
      const char* shard = peer == rank ? local : base + peer * capacity;
      __builtin_memcpy(&v, __builtin_assume_aligned(shard + i * sizeof(V), kPackBytes), sizeof(V));
#pragma unroll
      for (int j = 0; j < kPackBytes / sizeof(T); ++j)
        sum[j] += static_cast<float>(v.data[j]);
    }
    V result;
#pragma unroll
    for (int j = 0; j < kPackBytes / sizeof(T); ++j)
      result.data[j] = static_cast<T>(sum[j]);
    __builtin_memcpy(__builtin_assume_aligned(output + i * (kPackBytes / sizeof(T)), kPackBytes), &result, sizeof(V));
  }
}

__global__ void release_kernel(ccoWindow_t win, const ccoDevComm* comm) {
  auto* state = static_cast<State*>(ccoGetLocalPtr(win));
  const uint64_t epoch = state->reduce_epoch;
  const int peer = threadIdx.x;
  auto* sender = static_cast<State*>(ccoGetLsaPeerPtr(win, peer));
  // Stream order puts this kernel after EVERY block reading the inbox slot.
  __hip_atomic_store(
      impl::global(&sender->credit[epoch & 1][comm->lsaRank]), epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
  __syncthreads();
  if (peer == 0) state->reduce_epoch = epoch + 1;
}

inline unsigned grid(size_t packs) {
  const size_t blocks = (packs + kThreads - 1) / kThreads;
  return blocks < 2048 ? blocks : 2048;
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

inline void post(int64_t window, int64_t device_comm, int64_t capacity, int64_t input, int64_t bytes, int64_t stream) {
  auto win = reinterpret_cast<ccoWindow_t>(window);
  auto s = reinterpret_cast<hipStream_t>(stream);
  post_kernel<<<1, 64, 0, s>>>(
      win, reinterpret_cast<const ccoDevComm*>(device_comm), reinterpret_cast<const char*>(input), capacity, bytes);
  check_hip(hipGetLastError());
}

inline void consume(
    int64_t window,
    int64_t device_comm,
    int64_t capacity,
    int64_t input,
    int64_t output,
    int64_t bytes,
    int64_t dtype,
    int64_t stream) {
  auto win = reinterpret_cast<ccoWindow_t>(window);
  auto comm = reinterpret_cast<const ccoDevComm*>(device_comm);
  auto s = reinterpret_cast<hipStream_t>(stream);
  auto src = reinterpret_cast<const char*>(input);
  const size_t packs = bytes / kPackBytes;
  TVM_FFI_CHECK(0 <= dtype && dtype <= 2, ValueError) << "unsupported ReduceScatter dtype";
  wait_kernel<<<1, 64, 0, s>>>(win, comm);
  check_hip(hipGetLastError());
  if (dtype == 0) {
    reduce_kernel<<<grid(packs), kThreads, 0, s>>>(win, src, reinterpret_cast<hip_bfloat16*>(output), capacity, packs);
  } else if (dtype == 1) {
    reduce_kernel<<<grid(packs), kThreads, 0, s>>>(win, src, reinterpret_cast<__half*>(output), capacity, packs);
  } else {
    reduce_kernel<<<grid(packs), kThreads, 0, s>>>(win, src, reinterpret_cast<float*>(output), capacity, packs);
  }
  check_hip(hipGetLastError());
  release_kernel<<<1, kRanks, 0, s>>>(win, comm);
  check_hip(hipGetLastError());
}

}  // namespace sglang::mori_ccosdma_rs
