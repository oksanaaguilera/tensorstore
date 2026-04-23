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

#include "tensorstore/internal/gpu/gpu_resource.h"

#include <memory>

#include <nlohmann/json.hpp>
#include "tensorstore/context.h"
#include "tensorstore/context_resource_provider.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/internal/gpu/p2p_manager.h"
#include "tensorstore/internal/json_binding/bindable.h"
#include "tensorstore/internal/json_binding/json_binding.h"
#include "tensorstore/util/result.h"

namespace tensorstore {
namespace internal_gpu {
namespace {

namespace jb = tensorstore::internal_json_binding;

// ---------------------------------------------------------------------------
// GpuDeviceResourceTraits
// ---------------------------------------------------------------------------

struct GpuDeviceSpec {
  int ordinal = 0;
};

struct GpuDeviceResourceTraits
    : public internal::ContextResourceTraits<GpuDeviceResource> {
  using Spec = GpuDeviceSpec;
  using Resource = GpuDeviceResource::Resource;

  static constexpr Spec Default() { return {}; }

  static constexpr auto JsonBinder() {
    return jb::Object(
        jb::Member("ordinal",
                   jb::Projection(&Spec::ordinal,
                                  jb::DefaultValue([](auto* v) { *v = 0; }))));
  }

  static Result<Resource> Create(const Spec& spec,
                                 ContextResourceCreationContext /*ctx*/) {
    return DeviceId{spec.ordinal};
  }

  static Spec GetSpec(const Resource& resource,
                      const ContextSpecBuilder& /*builder*/) {
    return GpuDeviceSpec{resource.ordinal};
  }
};

const ContextResourceRegistration<GpuDeviceResourceTraits>
    gpu_device_registration;

// ---------------------------------------------------------------------------
// GpuP2pManagerResourceTraits
// ---------------------------------------------------------------------------

struct GpuP2pManagerSpec {
  size_t max_cached_bytes = 0;
};

struct GpuP2pManagerResourceTraits
    : public internal::ContextResourceTraits<GpuP2pManagerResource> {
  using Spec = GpuP2pManagerSpec;
  using Resource = GpuP2pManagerResource::Resource;

  static constexpr Spec Default() { return {}; }

  static constexpr auto JsonBinder() {
    return jb::Object(
        jb::Member("max_cached_bytes",
                   jb::Projection(&Spec::max_cached_bytes,
                                  jb::DefaultValue([](auto* v) { *v = 0; }))));
  }

  static Result<Resource> Create(const Spec& spec,
                                 ContextResourceCreationContext /*ctx*/) {
    P2pManager::Config cfg;
    cfg.max_cached_bytes = spec.max_cached_bytes;
    return std::make_shared<P2pManager>(cfg);
  }

  static Spec GetSpec(const Resource& /*resource*/,
                      const ContextSpecBuilder& /*builder*/) {
    // P2pManager does not expose its config after construction; return default.
    return {};
  }
};

const ContextResourceRegistration<GpuP2pManagerResourceTraits>
    gpu_p2p_manager_registration;

}  // namespace
}  // namespace internal_gpu
}  // namespace tensorstore
