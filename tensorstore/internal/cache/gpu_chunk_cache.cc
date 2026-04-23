// Copyright 2024 The TensorStore Authors
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "tensorstore/internal/cache/gpu_chunk_cache.h"

#include <cstring>
#include <memory>
#include <optional>
#include <utility>

#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "tensorstore/array.h"
#include "tensorstore/internal/cache/async_cache.h"
#include "tensorstore/internal/cache/cache.h"
#include "tensorstore/internal/cache/chunk_cache.h"
#include "tensorstore/internal/cache/kvs_backed_chunk_cache.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/internal/gpu/p2p_manager.h"
#include "tensorstore/kvstore/generation.h"
#include "tensorstore/util/execution/execution.h"

namespace tensorstore {
namespace internal {

using internal_gpu::DeviceId;
using internal_gpu::GpuBuffer;
using internal_gpu::P2pManager;
using internal_gpu::PinnedHostBuffer;

// ---------------------------------------------------------------------------
// GpuChunkCache::Entry — public accessors
// ---------------------------------------------------------------------------

std::shared_ptr<GpuBuffer> GpuChunkCache::Entry::GetGpuBuffer() const {
  absl::ReaderMutexLock lock(&gpu_mutex_);
  return gpu_buffer_;
}

StorageGeneration GpuChunkCache::Entry::GetGpuGeneration() const {
  absl::ReaderMutexLock lock(&gpu_mutex_);
  return gpu_generation_;
}

// ---------------------------------------------------------------------------
// GpuChunkCache::Entry::StoreGpuBuffer
// ---------------------------------------------------------------------------

void GpuChunkCache::Entry::StoreGpuBuffer(
    std::shared_ptr<GpuBuffer> buf, const StorageGeneration& generation) {
  auto& cache = GetOwningCache(*this);
  std::shared_ptr<GpuBuffer> old_buf;
  StorageGeneration old_gen;

  {
    absl::MutexLock lock(&gpu_mutex_);
    old_buf = std::move(gpu_buffer_);
    old_gen = std::move(gpu_generation_);
    gpu_buffer_ = buf;
    gpu_generation_ = generation;
  }

  // Unregister any old buffer from the P2P manager so it can be freed.
  if (old_buf && old_buf->valid() && cache.p2p_manager()) {
    cache.p2p_manager()->Unregister(this->GetKeyValueStoreKey(), old_gen,
                                    old_buf->device_id());
  }

  // Register the new buffer.
  if (buf && buf->valid() && cache.p2p_manager()) {
    cache.p2p_manager()->Register(this->GetKeyValueStoreKey(), generation,
                                  buf->device_id(), std::move(buf));
  }
}

// ---------------------------------------------------------------------------
// GpuChunkCache::Entry::UploadToGpu
// Called on the upload_executor.
// ---------------------------------------------------------------------------

void GpuChunkCache::Entry::UploadToGpu(std::shared_ptr<const void> cpu_data,
                                       StorageGeneration gpu_generation) {
  if (!cpu_data) return;

  auto& cache = GetOwningCache(*this);
  const DeviceId dst_device = cache.device_id();
  if (!dst_device.valid()) return;

  P2pManager* p2p = cache.p2p_manager();
  const std::string chunk_key = this->GetKeyValueStoreKey();

  // ------------------------------------------------------------------
  // Step 1: Try P2P copy from a peer device.
  // ------------------------------------------------------------------
  if (p2p) {
    auto peer_buf =
        p2p->FindBufferOnPeer(chunk_key, gpu_generation, dst_device);
    if (peer_buf && peer_buf->valid()) {
      auto copy_result = p2p->P2pCopyFromPeer(peer_buf, dst_device);
      if (copy_result.ok()) {
        ABSL_LOG(INFO) << "GpuChunkCache P2P hit for chunk \"" << chunk_key
                       << "\" gen=" << gpu_generation.value
                       << " (dev" << peer_buf->device_id().ordinal << " -> dev"
                       << dst_device.ordinal << ")";
        StoreGpuBuffer(std::move(*copy_result), gpu_generation);
        return;
      }
      // P2P failed; fall through to H2D upload.
      ABSL_LOG(WARNING) << "GpuChunkCache P2P copy failed for chunk \""
                        << chunk_key << "\": " << copy_result.status();
    }
  }

  // ------------------------------------------------------------------
  // Step 2: H2D upload via pinned host memory.
  // ------------------------------------------------------------------

  // Compute total bytes across all component arrays.
  // The cpu_data pointer is actually shared_ptr<ChunkCache::ReadData[]>
  // (= SharedArray<const void>[]) cast to shared_ptr<const void>.
  // We recover the typed pointer via static_cast.
  const size_t num_components = this->component_specs().size();
  const auto* components =
      static_cast<const ChunkCache::ReadData*>(cpu_data.get());

  size_t total_bytes = 0;
  for (size_t i = 0; i < num_components; ++i) {
    if (components[i].valid()) {
      total_bytes +=
          components[i].num_elements() * components[i].dtype().size();
    }
  }
  if (total_bytes == 0) return;

  // Allocate a pinned staging buffer.
  auto pinned_or = PinnedHostBuffer::Allocate(total_bytes);
  if (!pinned_or.ok()) {
    ABSL_LOG(WARNING) << "GpuChunkCache: pinned host alloc failed for chunk \""
                      << chunk_key << "\": " << pinned_or.status();
    return;
  }

  // Pack component arrays contiguously into the staging buffer.
  //
  // Layout: [component_0_data | component_1_data | ...]
  // Each component is stored in row-major (C) order as laid out in the
  // SharedArray (which may itself be non-contiguous, so we iterate).
  {
    char* dst = static_cast<char*>(pinned_or->ptr());
    for (size_t i = 0; i < num_components; ++i) {
      if (!components[i].valid()) continue;
      const SharedArray<const void>& arr = components[i];
      const size_t elem_bytes = arr.dtype().size();
      // IterateOverArrays with a single-element callback copies efficiently.
      // For simplicity and correctness we use a byte-level copy via iteration.
      IterateOverArrays(
          [&](const void* src_elem) {
            std::memcpy(dst, src_elem, elem_bytes);
            dst += elem_bytes;
            return true;
          },
          /*constraints=*/{},
          arr);
    }
  }

  // Allocate device buffer and copy H2D.
  auto gpu_buf_or = GpuBuffer::Allocate(dst_device, total_bytes);
  if (!gpu_buf_or.ok()) {
    ABSL_LOG(WARNING) << "GpuChunkCache: device alloc failed for chunk \""
                      << chunk_key << "\": " << gpu_buf_or.status();
    return;
  }

#ifdef TENSORSTORE_HAVE_CUDA
  {
    int prev_device = 0;
    cudaGetDevice(&prev_device);
    cudaSetDevice(dst_device.ordinal);
    cudaError_t err =
        cudaMemcpy(gpu_buf_or->ptr(), pinned_or->ptr(), total_bytes,
                   cudaMemcpyHostToDevice);
    cudaSetDevice(prev_device);
    if (err != cudaSuccess) {
      ABSL_LOG(WARNING)
          << "GpuChunkCache: cudaMemcpy H2D failed for chunk \"" << chunk_key
          << "\": " << cudaGetErrorString(err);
      return;
    }
  }
#else
  // Non-CUDA build: no-op.  GpuBuffer::Allocate already returned an error
  // above, so we should not reach this point.  Defensive return.
  return;
#endif

  ABSL_LOG(INFO) << "GpuChunkCache H2D upload for chunk \"" << chunk_key
                 << "\" gen=" << gpu_generation.value << " " << total_bytes
                 << " bytes -> dev" << dst_device.ordinal;

  StoreGpuBuffer(std::make_shared<GpuBuffer>(std::move(*gpu_buf_or)),
                 gpu_generation);
}

// ---------------------------------------------------------------------------
// GpuChunkCache::Entry::DoDecode
// ---------------------------------------------------------------------------

void GpuChunkCache::Entry::DoDecode(std::optional<absl::Cord> value,
                                    DecodeReceiver receiver) {
  auto& cache = GetOwningCache(*this);

  // If GPU is not configured or the chunk is missing, behave identically
  // to the base class.
  if (!cache.device_id().valid() || !value.has_value()) {
    KvsBackedChunkCache::Entry::DoDecode(std::move(value), std::move(receiver));
    return;
  }

  // Wrap the receiver so we can intercept the decoded CPU data after the
  // base class commits it to ReadState.
  //
  // The wrapper's set_value:
  //   1. Forwards the CPU data to the real receiver (commits ReadState).
  //   2. Reads the just-committed StorageGeneration from the entry.
  //   3. Schedules UploadToGpu on the upload_executor (async, best-effort).
  //
  // Because the base KvsBackedChunkCache::Entry::DoDecode dispatches its
  // work onto cache.executor() before calling set_value, our wrapper's
  // set_value is invoked from within that executor task.  UploadToGpu is
  // then scheduled on the separate upload_executor to avoid blocking the
  // decode thread pool.
  struct GpuUploadReceiver {
    GpuChunkCache::Entry* entry;
    DecodeReceiver inner;

    void set_error(absl::Status s) {
      execution::set_error(inner, std::move(s));
    }
    void set_cancel() { execution::set_cancel(inner); }

    // Called by the base DoDecode with the decoded chunk data.
    // `data` is actually shared_ptr<ChunkCache::ReadData[]> aliased as
    // shared_ptr<const void> (the aliasing is done by the base via
    // static_pointer_cast<ReadData>).
    void set_value(std::shared_ptr<const void> data) {
      // 1. Commit ReadState by forwarding to the real DecodeReceiverImpl.
      execution::set_value(inner, std::move(data));

      // `inner` has now called ReadSuccess which updated the entry's
      // read_state under entry->mutex().  Re-acquire to read the generation.
      StorageGeneration gen;
      {
        AsyncCache::ReadLock<void> lock(*entry);
        auto read_state = lock.read_state();
        gen = read_state.stamp.generation;
        // Sanity check: if the generation is Unknown the read was already
        // superseded; skip the upload.
        if (StorageGeneration::IsUnknown(gen)) return;
        // Capture data_for_upload while we hold the lock to check consistency.
        // (data was already moved into inner above; re-read from read_state.)
        const auto& committed_data = read_state.data;
        if (!committed_data) return;

        // Schedule the GPU upload using the data that was just committed.
        auto& cache = GetOwningCache(*entry);
        if (!cache.device_id().valid()) return;

        // Use the data pointer from ReadState (same allocation, already
        // shared with the cache).
        std::shared_ptr<const void> upload_data = committed_data;
        cache.upload_executor()(
            [e = entry, d = std::move(upload_data),
             g = std::move(gen)]() mutable {
              e->UploadToGpu(std::move(d), std::move(g));
            });
      }
    }
  };

  KvsBackedChunkCache::Entry::DoDecode(
      std::move(value), GpuUploadReceiver{this, std::move(receiver)});
}

// ---------------------------------------------------------------------------
// GpuChunkCache::DoGetSizeInBytes
// ---------------------------------------------------------------------------

size_t GpuChunkCache::DoGetSizeInBytes(Cache::Entry* base_entry) {
  size_t base_size = KvsBackedChunkCache::DoGetSizeInBytes(base_entry);
  auto* entry = static_cast<Entry*>(base_entry);
  absl::ReaderMutexLock lock(&entry->gpu_mutex_);
  if (entry->gpu_buffer_ && entry->gpu_buffer_->valid()) {
    // Account for the GPU allocation in the pool's byte tracking so that
    // the eviction policy can factor it in.
    base_size += entry->gpu_buffer_->size_bytes();
  }
  return base_size;
}

}  // namespace internal
}  // namespace tensorstore
