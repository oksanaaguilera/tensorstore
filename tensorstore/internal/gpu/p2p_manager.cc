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

#include "tensorstore/internal/gpu/p2p_manager.h"

#include <memory>
#include <string>
#include <utility>

#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/kvstore/generation.h"

namespace tensorstore {
namespace internal_gpu {

P2pManager::P2pManager(Config config) : config_(config) {}

P2pManager::~P2pManager() = default;

void P2pManager::Register(std::string chunk_key, StorageGeneration generation,
                           DeviceId device_id,
                           std::shared_ptr<GpuBuffer> buffer) {
  if (!buffer || !buffer->valid()) return;

  absl::MutexLock lock(&mutex_);

  RegistryKey key{chunk_key, generation, device_id};
  size_t buf_bytes = buffer->size_bytes();

  auto it = registry_.find(key);
  if (it != registry_.end()) {
    // Replace existing entry; adjust byte accounting.
    if (it->second.buffer) {
      total_cached_bytes_ -= it->second.buffer->size_bytes();
    }
    it->second.buffer = std::move(buffer);
    it->second.lru_counter = ++lru_counter_;
    total_cached_bytes_ += buf_bytes;
    return;
  }

  registry_.emplace(std::move(key),
                    RegistryEntry{std::move(buffer), ++lru_counter_});
  total_cached_bytes_ += buf_bytes;

  // Evict the LRU entry if the byte limit is exceeded.
  if (config_.max_cached_bytes > 0 &&
      total_cached_bytes_ > config_.max_cached_bytes) {
    auto lru_it = registry_.begin();
    for (auto jt = registry_.begin(); jt != registry_.end(); ++jt) {
      if (jt->second.lru_counter < lru_it->second.lru_counter) {
        lru_it = jt;
      }
    }
    if (lru_it != registry_.end()) {
      if (lru_it->second.buffer) {
        total_cached_bytes_ -= lru_it->second.buffer->size_bytes();
      }
      registry_.erase(lru_it);
    }
  }
}

void P2pManager::Unregister(const std::string& chunk_key,
                             const StorageGeneration& generation,
                             DeviceId device_id) {
  absl::MutexLock lock(&mutex_);
  RegistryKey key{chunk_key, generation, device_id};
  auto it = registry_.find(key);
  if (it != registry_.end()) {
    if (it->second.buffer) {
      total_cached_bytes_ -= it->second.buffer->size_bytes();
    }
    registry_.erase(it);
  }
}

std::shared_ptr<GpuBuffer> P2pManager::FindBufferOnPeer(
    const std::string& chunk_key, const StorageGeneration& generation,
    DeviceId skip_device) const {
  absl::ReaderMutexLock lock(&mutex_);
  for (const auto& [key, entry] : registry_) {
    if (key.chunk_key == chunk_key && key.generation == generation &&
        key.device_id != skip_device && entry.buffer &&
        entry.buffer->valid()) {
      return entry.buffer;
    }
  }
  return nullptr;
}

bool P2pManager::CanAccessPeer(DeviceId src_device,
                                DeviceId dst_device) const {
  if (!src_device.valid() || !dst_device.valid()) return false;
  if (src_device == dst_device) return false;

  std::pair<int, int> pair{src_device.ordinal, dst_device.ordinal};

  {
    absl::ReaderMutexLock lock(&peer_cache_mutex_);
    auto it = peer_access_cache_.find(pair);
    if (it != peer_access_cache_.end()) return it->second;
  }

  bool result = internal_gpu::CanAccessPeer(src_device, dst_device);

  {
    absl::MutexLock lock(&peer_cache_mutex_);
    peer_access_cache_.emplace(pair, result);
  }
  return result;
}

absl::StatusOr<std::shared_ptr<GpuBuffer>> P2pManager::P2pCopyFromPeer(
    const std::shared_ptr<GpuBuffer>& src_buffer, DeviceId dst_device) {
  if (!src_buffer || !src_buffer->valid()) {
    return absl::InvalidArgumentError("P2pCopyFromPeer: invalid source buffer");
  }
  if (!dst_device.valid()) {
    return absl::InvalidArgumentError(
        "P2pCopyFromPeer: invalid destination device");
  }

  DeviceId src_device = src_buffer->device_id();
  if (!CanAccessPeer(src_device, dst_device)) {
    return absl::UnavailableError(
        "P2pCopyFromPeer: P2P access not available between devices");
  }

  ABSL_LOG(INFO) << "P2P copy " << src_buffer->size_bytes()
                 << " bytes from device " << src_device.ordinal
                 << " to device " << dst_device.ordinal;

  auto dst_buf_or = GpuBuffer::Allocate(dst_device, src_buffer->size_bytes());
  if (!dst_buf_or.ok()) return dst_buf_or.status();

  auto status = internal_gpu::P2pCopy(dst_buf_or->ptr(), dst_device,
                                      src_buffer->ptr(), src_device,
                                      src_buffer->size_bytes());
  if (!status.ok()) return status;

  return std::make_shared<GpuBuffer>(std::move(*dst_buf_or));
}

}  // namespace internal_gpu
}  // namespace tensorstore
