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

#ifndef TENSORSTORE_INTERNAL_GPU_P2P_MANAGER_H_
#define TENSORSTORE_INTERNAL_GPU_P2P_MANAGER_H_

/// \file
/// GPU peer-to-peer transfer coordinator.
///
/// P2pManager maintains a registry that maps (chunk_key, StorageGeneration,
/// device_id) → GpuBuffer.  When a chunk arrives on one device, it is
/// registered here.  When another device needs the same chunk, it can
/// obtain a P2P copy via cudaMemcpyPeer rather than re-downloading from
/// the remote kvstore.
///
/// Thread-safety: all public methods are thread-safe.

#include <memory>
#include <string>
#include <utility>

#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/kvstore/generation.h"
#include "tensorstore/util/future.h"

namespace tensorstore {
namespace internal_gpu {

/// Shared coordinator for GPU peer-to-peer chunk transfers.
///
/// Lifecycle:
///   - Created once per Context (via GpuP2pManagerResource).
///   - GpuChunkCache entries call Register() after uploading to GPU.
///   - GpuChunkCache entries call FindBufferOnPeer() before doing their own
///     H2D upload; if a peer buffer exists and P2P access is available,
///     they call P2pCopyFromPeer() instead.
///   - GpuChunkCache entries call Unregister() when the cache evicts them.
class P2pManager {
 public:
  struct Config {
    /// Maximum total bytes to keep in the registry.  When exceeded, the
    /// least-recently-used entry is evicted.  Zero means unlimited.
    size_t max_cached_bytes = 0;
  };

  explicit P2pManager(Config config = {});
  ~P2pManager();

  P2pManager(const P2pManager&) = delete;
  P2pManager& operator=(const P2pManager&) = delete;

  // -------------------------------------------------------------------------
  // Registration
  // -------------------------------------------------------------------------

  /// Registers a GpuBuffer for (chunk_key, generation) on device_id.
  ///
  /// If max_cached_bytes > 0 and the limit is exceeded, the LRU entry is
  /// evicted from the registry (the GpuBuffer itself is released when no
  /// other shared_ptr holds a reference).
  ///
  /// It is safe to call Register() for the same key+generation+device
  /// multiple times; the newer registration replaces the older one.
  void Register(std::string chunk_key, StorageGeneration generation,
                DeviceId device_id, std::shared_ptr<GpuBuffer> buffer);

  /// Removes a registered buffer.
  ///
  /// Should be called when a cache entry for (chunk_key, generation) on
  /// device_id is evicted, so the registry does not hold a dangling pointer
  /// to freed GPU memory.
  void Unregister(const std::string& chunk_key,
                  const StorageGeneration& generation, DeviceId device_id);

  // -------------------------------------------------------------------------
  // Query
  // -------------------------------------------------------------------------

  /// Returns a GpuBuffer for (chunk_key, generation) that lives on any device
  /// other than skip_device.
  ///
  /// Returns nullptr if no peer buffer is registered.
  std::shared_ptr<GpuBuffer> FindBufferOnPeer(
      const std::string& chunk_key, const StorageGeneration& generation,
      DeviceId skip_device) const;

  /// Returns true if P2P access from src_device to dst_device is possible.
  ///
  /// The result of cudaDeviceCanAccessPeer is cached after the first query
  /// for a given pair.
  bool CanAccessPeer(DeviceId src_device, DeviceId dst_device) const;

  // -------------------------------------------------------------------------
  // P2P transfer
  // -------------------------------------------------------------------------

  /// Copies src_buffer (on src_buffer->device_id()) to a new GpuBuffer on
  /// dst_device using cudaMemcpyPeer.
  ///
  /// The copy runs synchronously in the calling thread.  Callers should
  /// invoke this from a dedicated GPU executor thread.
  ///
  /// Returns an error if:
  ///   - CUDA is not available.
  ///   - P2P access is not supported between the two devices.
  ///   - Memory allocation or copy fails.
  absl::StatusOr<std::shared_ptr<GpuBuffer>> P2pCopyFromPeer(
      const std::shared_ptr<GpuBuffer>& src_buffer, DeviceId dst_device);

 private:
  struct RegistryKey {
    std::string chunk_key;
    StorageGeneration generation;
    DeviceId device_id;

    bool operator==(const RegistryKey& o) const {
      return device_id == o.device_id && generation == o.generation &&
             chunk_key == o.chunk_key;
    }

    template <typename H>
    friend H AbslHashValue(H h, const RegistryKey& k) {
      return H::combine(std::move(h), k.chunk_key,
                        k.generation.value,
                        k.device_id.ordinal);
    }
  };

  struct RegistryEntry {
    std::shared_ptr<GpuBuffer> buffer;
    size_t lru_counter = 0;
  };

  Config config_;

  mutable absl::Mutex mutex_;

  absl::flat_hash_map<RegistryKey, RegistryEntry, absl::Hash<RegistryKey>>
      registry_ ABSL_GUARDED_BY(mutex_);

  size_t lru_counter_ ABSL_GUARDED_BY(mutex_) = 0;
  size_t total_cached_bytes_ ABSL_GUARDED_BY(mutex_) = 0;

  // Cache for cudaDeviceCanAccessPeer results: key = {src, dst} ordinals.
  mutable absl::Mutex peer_cache_mutex_;
  mutable absl::flat_hash_map<std::pair<int, int>, bool>
      peer_access_cache_ ABSL_GUARDED_BY(peer_cache_mutex_);
};

}  // namespace internal_gpu
}  // namespace tensorstore

#endif  // TENSORSTORE_INTERNAL_GPU_P2P_MANAGER_H_
