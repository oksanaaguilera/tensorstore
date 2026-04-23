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

#ifndef TENSORSTORE_INTERNAL_GPU_GPU_MEMORY_H_
#define TENSORSTORE_INTERNAL_GPU_GPU_MEMORY_H_

/// \file
/// GPU device memory abstractions.
///
/// Provides RAII wrappers for CUDA device-resident buffers and
/// page-locked (pinned) host buffers used for fast H2D transfers.
///
/// All CUDA API calls are compiled only when TENSORSTORE_HAVE_CUDA is defined.
/// Without CUDA, all factory methods return absl::UnimplementedError and
/// all objects report valid() == false.  This lets headers that depend on
/// gpu_memory.h compile on non-CUDA targets without any ifdefs at the
/// call site.

#include <stddef.h>

#include "absl/status/status.h"
#include "absl/status/statusor.h"

namespace tensorstore {
namespace internal_gpu {

// ---------------------------------------------------------------------------
// DeviceId
// ---------------------------------------------------------------------------

/// Identifies a CUDA device by its ordinal index.
///
/// DeviceId{-1} represents "no device" / invalid.
struct DeviceId {
  int ordinal = -1;

  bool valid() const { return ordinal >= 0; }

  bool operator==(const DeviceId& o) const { return ordinal == o.ordinal; }
  bool operator!=(const DeviceId& o) const { return ordinal != o.ordinal; }

  static DeviceId Invalid() { return DeviceId{-1}; }
};

// ---------------------------------------------------------------------------
// GpuBuffer
// ---------------------------------------------------------------------------

/// Owns a cudaMalloc-allocated region on a specific CUDA device.
///
/// Move-only.  The destructor calls cudaFree on the device pointer
/// if non-null.  On non-CUDA builds the destructor is a no-op and
/// Allocate() always returns an error.
class GpuBuffer {
 public:
  GpuBuffer() = default;

  /// Takes ownership of an existing device allocation.
  ///
  /// \pre ptr was allocated on device_id via cudaMalloc (or equivalent).
  GpuBuffer(DeviceId device_id, void* ptr, size_t size_bytes);

  GpuBuffer(GpuBuffer&&) noexcept;
  GpuBuffer& operator=(GpuBuffer&&) noexcept;

  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;

  ~GpuBuffer();

  DeviceId device_id() const { return device_id_; }
  void* ptr() const { return ptr_; }
  size_t size_bytes() const { return size_bytes_; }
  bool valid() const { return ptr_ != nullptr; }

  /// Allocates size_bytes on device_id via cudaMalloc.
  ///
  /// Returns an error if CUDA is not available or the allocation fails.
  static absl::StatusOr<GpuBuffer> Allocate(DeviceId device_id,
                                             size_t size_bytes);

 private:
  DeviceId device_id_ = DeviceId::Invalid();
  void* ptr_ = nullptr;
  size_t size_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// PinnedHostBuffer
// ---------------------------------------------------------------------------

/// Owns a cudaMallocHost (page-locked) allocation on the host.
///
/// Page-locked memory enables asynchronous DMA transfers between host
/// and device, offering higher bandwidth than pageable host memory.
///
/// Move-only.  The destructor calls cudaFreeHost if non-null.
class PinnedHostBuffer {
 public:
  PinnedHostBuffer() = default;

  /// Takes ownership of an existing pinned host allocation.
  PinnedHostBuffer(void* ptr, size_t size_bytes);

  PinnedHostBuffer(PinnedHostBuffer&&) noexcept;
  PinnedHostBuffer& operator=(PinnedHostBuffer&&) noexcept;

  PinnedHostBuffer(const PinnedHostBuffer&) = delete;
  PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

  ~PinnedHostBuffer();

  void* ptr() const { return ptr_; }
  size_t size_bytes() const { return size_bytes_; }
  bool valid() const { return ptr_ != nullptr; }

  /// Allocates size_bytes of page-locked host memory via cudaMallocHost.
  ///
  /// Returns an error if CUDA is not available or the allocation fails.
  static absl::StatusOr<PinnedHostBuffer> Allocate(size_t size_bytes);

 private:
  void* ptr_ = nullptr;
  size_t size_bytes_ = 0;
};

// ---------------------------------------------------------------------------
// CUDA helpers (no-ops on non-CUDA builds)
// ---------------------------------------------------------------------------

/// Copies size_bytes from src on src_device to dst on dst_device using
/// cudaMemcpyPeer.  Both pointers must already be valid device allocations.
///
/// Returns an error if CUDA P2P is not supported between the two devices,
/// or if the copy fails.
absl::Status P2pCopy(void* dst, DeviceId dst_device, const void* src,
                     DeviceId src_device, size_t size_bytes);

/// Returns true if direct P2P memory access is supported from src_device
/// to dst_device (cudaDeviceCanAccessPeer).
///
/// Always returns false on non-CUDA builds.
bool CanAccessPeer(DeviceId src_device, DeviceId dst_device);

}  // namespace internal_gpu
}  // namespace tensorstore

#endif  // TENSORSTORE_INTERNAL_GPU_GPU_MEMORY_H_
