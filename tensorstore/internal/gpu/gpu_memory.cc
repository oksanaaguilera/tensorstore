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

#include "tensorstore/internal/gpu/gpu_memory.h"

#include <stddef.h>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"

#ifdef TENSORSTORE_HAVE_CUDA
#include <cuda_runtime.h>

#define TENSORSTORE_CUDA_CHECK(expr)                                   \
  do {                                                                 \
    cudaError_t _err = (expr);                                        \
    if (_err != cudaSuccess) {                                        \
      return absl::InternalError(absl::StrFormat(                     \
          "CUDA error in %s: %s", #expr, cudaGetErrorString(_err))); \
    }                                                                  \
  } while (0)

#define TENSORSTORE_CUDA_CHECK_VOID(expr)                              \
  do {                                                                 \
    cudaError_t _err = (expr);                                        \
    if (_err != cudaSuccess) {                                        \
      /* Log and continue on non-fatal paths */                       \
    }                                                                  \
  } while (0)

#endif  // TENSORSTORE_HAVE_CUDA

namespace tensorstore {
namespace internal_gpu {

// ---------------------------------------------------------------------------
// GpuBuffer
// ---------------------------------------------------------------------------

GpuBuffer::GpuBuffer(DeviceId device_id, void* ptr, size_t size_bytes)
    : device_id_(device_id), ptr_(ptr), size_bytes_(size_bytes) {}

GpuBuffer::GpuBuffer(GpuBuffer&& o) noexcept
    : device_id_(o.device_id_), ptr_(o.ptr_), size_bytes_(o.size_bytes_) {
  o.ptr_ = nullptr;
  o.size_bytes_ = 0;
  o.device_id_ = DeviceId::Invalid();
}

GpuBuffer& GpuBuffer::operator=(GpuBuffer&& o) noexcept {
  if (this != &o) {
    // Free existing allocation.
    if (ptr_) {
#ifdef TENSORSTORE_HAVE_CUDA
      cudaFree(ptr_);
#endif
    }
    device_id_ = o.device_id_;
    ptr_ = o.ptr_;
    size_bytes_ = o.size_bytes_;
    o.ptr_ = nullptr;
    o.size_bytes_ = 0;
    o.device_id_ = DeviceId::Invalid();
  }
  return *this;
}

GpuBuffer::~GpuBuffer() {
  if (ptr_) {
#ifdef TENSORSTORE_HAVE_CUDA
    cudaFree(ptr_);
#endif
    ptr_ = nullptr;
  }
}

/*static*/ absl::StatusOr<GpuBuffer> GpuBuffer::Allocate(DeviceId device_id,
                                                          size_t size_bytes) {
  if (!device_id.valid()) {
    return absl::InvalidArgumentError("GpuBuffer::Allocate: invalid device");
  }
  if (size_bytes == 0) {
    return absl::InvalidArgumentError(
        "GpuBuffer::Allocate: size_bytes must be > 0");
  }
#ifdef TENSORSTORE_HAVE_CUDA
  int prev_device = 0;
  TENSORSTORE_CUDA_CHECK(cudaGetDevice(&prev_device));
  TENSORSTORE_CUDA_CHECK(cudaSetDevice(device_id.ordinal));

  void* ptr = nullptr;
  cudaError_t err = cudaMalloc(&ptr, size_bytes);

  // Restore device before checking error.
  cudaSetDevice(prev_device);

  if (err != cudaSuccess) {
    return absl::ResourceExhaustedError(absl::StrFormat(
        "cudaMalloc(%zu bytes) on device %d failed: %s", size_bytes,
        device_id.ordinal, cudaGetErrorString(err)));
  }
  return GpuBuffer(device_id, ptr, size_bytes);
#else
  return absl::UnimplementedError(
      "GpuBuffer::Allocate: TensorStore built without CUDA support");
#endif
}

// ---------------------------------------------------------------------------
// PinnedHostBuffer
// ---------------------------------------------------------------------------

PinnedHostBuffer::PinnedHostBuffer(void* ptr, size_t size_bytes)
    : ptr_(ptr), size_bytes_(size_bytes) {}

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& o) noexcept
    : ptr_(o.ptr_), size_bytes_(o.size_bytes_) {
  o.ptr_ = nullptr;
  o.size_bytes_ = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& o) noexcept {
  if (this != &o) {
    if (ptr_) {
#ifdef TENSORSTORE_HAVE_CUDA
      cudaFreeHost(ptr_);
#endif
    }
    ptr_ = o.ptr_;
    size_bytes_ = o.size_bytes_;
    o.ptr_ = nullptr;
    o.size_bytes_ = 0;
  }
  return *this;
}

PinnedHostBuffer::~PinnedHostBuffer() {
  if (ptr_) {
#ifdef TENSORSTORE_HAVE_CUDA
    cudaFreeHost(ptr_);
#endif
    ptr_ = nullptr;
  }
}

/*static*/ absl::StatusOr<PinnedHostBuffer> PinnedHostBuffer::Allocate(
    size_t size_bytes) {
  if (size_bytes == 0) {
    return absl::InvalidArgumentError(
        "PinnedHostBuffer::Allocate: size_bytes must be > 0");
  }
#ifdef TENSORSTORE_HAVE_CUDA
  void* ptr = nullptr;
  cudaError_t err = cudaMallocHost(&ptr, size_bytes);
  if (err != cudaSuccess) {
    return absl::ResourceExhaustedError(
        absl::StrFormat("cudaMallocHost(%zu bytes) failed: %s", size_bytes,
                        cudaGetErrorString(err)));
  }
  return PinnedHostBuffer(ptr, size_bytes);
#else
  return absl::UnimplementedError(
      "PinnedHostBuffer::Allocate: TensorStore built without CUDA support");
#endif
}

// ---------------------------------------------------------------------------
// P2P helpers
// ---------------------------------------------------------------------------

absl::Status P2pCopy(void* dst, DeviceId dst_device, const void* src,
                     DeviceId src_device, size_t size_bytes) {
  if (!dst_device.valid() || !src_device.valid()) {
    return absl::InvalidArgumentError("P2pCopy: invalid device id");
  }
#ifdef TENSORSTORE_HAVE_CUDA
  cudaError_t err = cudaMemcpyPeer(dst, dst_device.ordinal,
                                   src, src_device.ordinal, size_bytes);
  if (err != cudaSuccess) {
    return absl::InternalError(absl::StrFormat(
        "cudaMemcpyPeer(%zu bytes, dev%d -> dev%d) failed: %s", size_bytes,
        src_device.ordinal, dst_device.ordinal, cudaGetErrorString(err)));
  }
  return absl::OkStatus();
#else
  return absl::UnimplementedError(
      "P2pCopy: TensorStore built without CUDA support");
#endif
}

bool CanAccessPeer(DeviceId src_device, DeviceId dst_device) {
#ifdef TENSORSTORE_HAVE_CUDA
  if (!src_device.valid() || !dst_device.valid()) return false;
  if (src_device == dst_device) return false;
  int can_access = 0;
  cudaDeviceCanAccessPeer(&can_access, dst_device.ordinal, src_device.ordinal);
  return can_access != 0;
#else
  return false;
#endif
}

}  // namespace internal_gpu
}  // namespace tensorstore
