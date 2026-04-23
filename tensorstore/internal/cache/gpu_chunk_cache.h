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

#ifndef TENSORSTORE_INTERNAL_CACHE_GPU_CHUNK_CACHE_H_
#define TENSORSTORE_INTERNAL_CACHE_GPU_CHUNK_CACHE_H_

/// \file
/// GPU-aware chunk cache with peer-to-peer transfer support.
///
/// GpuChunkCache extends KvsBackedChunkCache by intercepting DoDecode to
/// upload decoded chunks to a CUDA device.  Subsequent requests from other
/// devices can copy the data peer-to-peer (via P2pManager) rather than
/// re-downloading from the remote kvstore.
///
/// Data flow:
///
///   1. Remote download  (same as KvsBackedChunkCache)
///        kvstore::Driver::Read()  →  absl::Cord bytes
///
///   2. CPU decode  (same as KvsBackedChunkCache)
///        DoDecode()  →  SharedArray<const void>[] on CPU  (ReadData)
///        ReadData is committed to AsyncCache::ReadState (CPU side unchanged)
///
///   3. GPU upload  (new — async on upload_executor)
///        (a) P2P shortcut: if a peer device already holds this chunk at the
///            same StorageGeneration, use cudaMemcpyPeer into a new GpuBuffer
///            on this device.
///        (b) Fallback: pack CPU arrays into a pinned-host staging buffer,
///            then cudaMemcpy H2D.
///        Either way: store result in Entry::gpu_buffer_ and register with
///        P2pManager.
///
/// The CPU ReadData is always kept and forwarded unchanged; existing code
/// that reads chunks via ChunkCache is unaffected.  GPU consumers access
/// the device-resident data by calling Entry::GetGpuBuffer() directly.

#include <memory>
#include <optional>

#include "absl/base/thread_annotations.h"
#include "absl/strings/cord.h"
#include "absl/synchronization/mutex.h"
#include "tensorstore/internal/cache/async_cache.h"
#include "tensorstore/internal/cache/cache.h"
#include "tensorstore/internal/cache/chunk_cache.h"
#include "tensorstore/internal/cache/kvs_backed_cache.h"
#include "tensorstore/internal/cache/kvs_backed_chunk_cache.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/internal/gpu/gpu_resource.h"
#include "tensorstore/internal/gpu/p2p_manager.h"
#include "tensorstore/kvstore/driver.h"
#include "tensorstore/kvstore/generation.h"
#include "tensorstore/util/executor.h"

namespace tensorstore {
namespace internal {

/// GPU-backed chunk cache with peer-to-peer transfer support.
///
/// Usage:
///
///   auto cache = internal::GetCache<GpuChunkCache>(
///       pool, cache_key, [&] {
///         auto c = std::make_unique<ConcreteGpuChunkCache>(...);
///         c->SetGpuConfig({device_id, p2p_manager, upload_executor});
///         return c;
///       });
///
/// Derived classes implement GetChunkStorageKey(), DecodeChunk(), and
/// EncodeChunk() exactly as they would for KvsBackedChunkCache.
class GpuChunkCache : public KvsBackedChunkCache {
 public:
  /// Configuration for the GPU side of this cache.
  struct GpuConfig {
    /// CUDA device to upload decoded chunks to.
    /// If DeviceId::Invalid(), GPU upload is disabled and this cache behaves
    /// identically to KvsBackedChunkCache.
    internal_gpu::DeviceId device_id;

    /// Shared P2P manager for peer-to-peer transfers.
    /// May be nullptr; if so, only H2D uploads are performed.
    std::shared_ptr<internal_gpu::P2pManager> p2p_manager;

    /// Executor used for GPU uploads (cudaMemcpy / cudaMemcpyPeer calls).
    /// Should be a dedicated thread pool (1–4 threads per device is typical)
    /// so GPU work does not block the CPU decode executor.
    Executor upload_executor;
  };

  using KvsBackedChunkCache::KvsBackedChunkCache;

  /// Sets the GPU configuration.
  ///
  /// Must be called before any read operations are initiated.
  void SetGpuConfig(GpuConfig config) { gpu_config_ = std::move(config); }

  const internal_gpu::DeviceId& device_id() const {
    return gpu_config_.device_id;
  }
  internal_gpu::P2pManager* p2p_manager() const {
    return gpu_config_.p2p_manager.get();
  }
  const Executor& upload_executor() const {
    return gpu_config_.upload_executor;
  }

  // -------------------------------------------------------------------------
  // Entry
  // -------------------------------------------------------------------------

  class Entry : public KvsBackedChunkCache::Entry {
   public:
    using OwningCache = GpuChunkCache;

    /// Returns the most recently uploaded GpuBuffer for this entry.
    ///
    /// Returns nullptr if:
    ///   - No GPU upload has occurred yet.
    ///   - The GPU buffer belongs to a different StorageGeneration than the
    ///     current CPU read state (i.e., it is stale).
    ///
    /// Thread-safe.
    std::shared_ptr<internal_gpu::GpuBuffer> GetGpuBuffer() const;

    /// Returns the StorageGeneration associated with the current GpuBuffer.
    /// Thread-safe.
    StorageGeneration GetGpuGeneration() const;

    // Override DoDecode to intercept after CPU decode and trigger GPU upload.
    void DoDecode(std::optional<absl::Cord> value,
                  DecodeReceiver receiver) override;

   private:
    friend class GpuChunkCache;

    /// Uploads cpu_data to the GPU (or copies from a peer).
    ///
    /// Called on the upload_executor.  gpu_generation is the StorageGeneration
    /// that was committed together with cpu_data; it is used to key the
    /// P2pManager registration and to detect races.
    void UploadToGpu(std::shared_ptr<const void> cpu_data,
                     StorageGeneration gpu_generation);

    /// Stores a successfully-allocated GpuBuffer and registers it with the
    /// P2pManager.
    void StoreGpuBuffer(std::shared_ptr<internal_gpu::GpuBuffer> buf,
                        const StorageGeneration& generation);

    mutable absl::Mutex gpu_mutex_;

    std::shared_ptr<internal_gpu::GpuBuffer> gpu_buffer_
        ABSL_GUARDED_BY(gpu_mutex_);

    StorageGeneration gpu_generation_ ABSL_GUARDED_BY(gpu_mutex_);
  };

  // -------------------------------------------------------------------------
  // Cache overrides
  // -------------------------------------------------------------------------

  Entry* DoAllocateEntry() override { return new Entry; }
  size_t DoGetSizeofEntry() override { return sizeof(Entry); }

  TransactionNode* DoAllocateTransactionNode(
      AsyncCache::Entry& entry) override {
    return new TransactionNode(static_cast<KvsBackedChunkCache::Entry&>(entry));
  }

  /// Accounts for the GpuBuffer allocation in the CachePool size tracking.
  size_t DoGetSizeInBytes(Cache::Entry* base_entry) override;

 private:
  GpuConfig gpu_config_;
};

}  // namespace internal
}  // namespace tensorstore

#endif  // TENSORSTORE_INTERNAL_CACHE_GPU_CHUNK_CACHE_H_
