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

#ifndef TENSORSTORE_INTERNAL_GPU_GPU_RESOURCE_H_
#define TENSORSTORE_INTERNAL_GPU_GPU_RESOURCE_H_

/// \file
/// Context resources for GPU configuration.
///
/// Two resources are defined:
///
///   "gpu_device"
///     Identifies which CUDA device a driver instance should use.
///     JSON schema:  { "ordinal": <int>  }   (default: 0)
///
///   "gpu_p2p_manager"
///     Shared P2pManager instance within a Context.  All GpuChunkCache
///     instances that share a Context share this P2pManager, enabling
///     cross-cache P2P hits.
///     JSON schema:  { "max_cached_bytes": <int> }   (default: 0 = unlimited)
///
/// Example JSON spec:
///   {
///     "gpu_device": { "ordinal": 1 },
///     "gpu_p2p_manager": { "max_cached_bytes": 4294967296 }
///   }

#include <memory>

#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/internal/gpu/p2p_manager.h"

namespace tensorstore {
namespace internal_gpu {

// ---------------------------------------------------------------------------
// GpuDeviceResource
// ---------------------------------------------------------------------------

/// Context resource that identifies a CUDA device (by ordinal).
///
/// The resolved resource value is a DeviceId.
struct GpuDeviceResource {
  static constexpr char id[] = "gpu_device";

  using Resource = DeviceId;
};

// ---------------------------------------------------------------------------
// GpuP2pManagerResource
// ---------------------------------------------------------------------------

/// Context resource wrapping a shared P2pManager.
///
/// The resolved resource value is a shared_ptr<P2pManager>.
struct GpuP2pManagerResource {
  static constexpr char id[] = "gpu_p2p_manager";

  using Resource = std::shared_ptr<P2pManager>;
};

}  // namespace internal_gpu
}  // namespace tensorstore

#endif  // TENSORSTORE_INTERNAL_GPU_GPU_RESOURCE_H_
