load("@bazel_skylib//rules:common_settings.bzl", "bool_flag")
load("//bazel:tensorstore.bzl", "tensorstore_cc_library", "tensorstore_cc_test")

package(default_visibility = ["//tensorstore:internal_packages"])

licenses(["notice"])

# Build flag: enable CUDA support.
#
#   bazel build --//tensorstore/internal/gpu:enable_cuda //...
#
bool_flag(
    name = "enable_cuda",
    build_setting_default = False,
)

config_setting(
    name = "cuda_enabled",
    flag_values = {":enable_cuda": "True"},
    visibility = ["//visibility:private"],
)

# ---------------------------------------------------------------------------
# gpu_memory: GpuBuffer, PinnedHostBuffer, P2P copy helpers
# ---------------------------------------------------------------------------

tensorstore_cc_library(
    name = "gpu_memory",
    srcs = ["gpu_memory.cc"],
    hdrs = ["gpu_memory.h"],
    defines = select({
        ":cuda_enabled": ["TENSORSTORE_HAVE_CUDA"],
        "//conditions:default": [],
    }),
    deps = [
        "//tensorstore/kvstore:generation",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:str_format",
    ] + select({
        # Add your workspace's CUDA runtime target here, e.g.:
        #   ":cuda_enabled": ["@cuda//:cuda_runtime"],
        ":cuda_enabled": [],
        "//conditions:default": [],
    }),
)

# ---------------------------------------------------------------------------
# p2p_manager: P2pManager — cross-device buffer registry and P2P transfers
# ---------------------------------------------------------------------------

tensorstore_cc_library(
    name = "p2p_manager",
    srcs = ["p2p_manager.cc"],
    hdrs = ["p2p_manager.h"],
    deps = [
        ":gpu_memory",
        "//tensorstore/kvstore:generation",
        "//tensorstore/util:future",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/container:flat_hash_map",
        "@abseil-cpp//absl/hash",
        "@abseil-cpp//absl/log:absl_log",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/synchronization",
    ],
)

# ---------------------------------------------------------------------------
# gpu_resource: Context resources for GPU device and P2P manager
# ---------------------------------------------------------------------------

tensorstore_cc_library(
    name = "gpu_resource",
    srcs = ["gpu_resource.cc"],
    hdrs = ["gpu_resource.h"],
    deps = [
        ":gpu_memory",
        ":p2p_manager",
        "//tensorstore:context",
        "//tensorstore/context_resource_provider.h",
        "//tensorstore/internal/json_binding",
        "//tensorstore/internal/json_binding:bindable",
        "//tensorstore/util:result",
        "@nlohmann_json//:json",
    ],
    # Required so that static ContextResourceRegistration objects are linked
    # even if this target is not directly referenced (same pattern as
    # cache_pool_resource).
    alwayslink = 1,
)

# ---------------------------------------------------------------------------
# gpu_chunk_cache: GpuChunkCache (lives in internal/cache/ but built here)
# ---------------------------------------------------------------------------

tensorstore_cc_library(
    name = "gpu_chunk_cache",
    srcs = ["//tensorstore/internal/cache:gpu_chunk_cache.cc"],
    hdrs = ["//tensorstore/internal/cache:gpu_chunk_cache.h"],
    defines = select({
        ":cuda_enabled": ["TENSORSTORE_HAVE_CUDA"],
        "//conditions:default": [],
    }),
    deps = [
        ":gpu_memory",
        ":gpu_resource",
        ":p2p_manager",
        "//tensorstore:array",
        "//tensorstore/internal/cache:async_cache",
        "//tensorstore/internal/cache:cache",
        "//tensorstore/internal/cache:chunk_cache",
        "//tensorstore/internal/cache:kvs_backed_cache",
        "//tensorstore/internal/cache:kvs_backed_chunk_cache",
        "//tensorstore/kvstore:driver",
        "//tensorstore/kvstore:generation",
        "//tensorstore/util:executor",
        "//tensorstore/util/execution",
        "@abseil-cpp//absl/base:core_headers",
        "@abseil-cpp//absl/log:absl_log",
        "@abseil-cpp//absl/status:statusor",
        "@abseil-cpp//absl/strings:cord",
        "@abseil-cpp//absl/synchronization",
    ] + select({
        ":cuda_enabled": [],
        "//conditions:default": [],
    }),
)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

tensorstore_cc_test(
    name = "gpu_memory_test",
    size = "small",
    srcs = ["gpu_memory_test.cc"],
    defines = select({
        ":cuda_enabled": ["TENSORSTORE_HAVE_CUDA"],
        "//conditions:default": [],
    }),
    deps = [
        ":gpu_memory",
        "//tensorstore/util:status_testutil",
        "@abseil-cpp//absl/status",
        "@googletest//:gtest_main",
    ],
)

tensorstore_cc_test(
    name = "p2p_manager_test",
    size = "small",
    srcs = ["p2p_manager_test.cc"],
    defines = select({
        ":cuda_enabled": ["TENSORSTORE_HAVE_CUDA"],
        "//conditions:default": [],
    }),
    deps = [
        ":gpu_memory",
        ":p2p_manager",
        "//tensorstore/kvstore:generation",
        "//tensorstore/util:status_testutil",
        "@abseil-cpp//absl/status",
        "@googletest//:gtest_main",
    ],
)

tensorstore_cc_test(
    name = "gpu_chunk_cache_test",
    size = "small",
    srcs = ["//tensorstore/internal/cache:gpu_chunk_cache_test.cc"],
    defines = select({
        ":cuda_enabled": ["TENSORSTORE_HAVE_CUDA"],
        "//conditions:default": [],
    }),
    deps = [
        ":gpu_memory",
        ":gpu_chunk_cache",
        ":p2p_manager",
        "//tensorstore:array",
        "//tensorstore/internal/cache:async_cache",
        "//tensorstore/internal/cache:cache",
        "//tensorstore/internal/cache:chunk_cache",
        "//tensorstore/internal/cache:kvs_backed_chunk_cache",
        "//tensorstore/internal:async_write_array",
        "//tensorstore/internal:chunk_grid_specification",
        "//tensorstore/internal:memory",
        "//tensorstore/internal/thread:thread_pool",
        "//tensorstore/kvstore:generation",
        "//tensorstore/kvstore/memory",
        "//tensorstore/util:executor",
        "//tensorstore/util:future",
        "//tensorstore/util:result",
        "//tensorstore/util:span",
        "//tensorstore/util:status_testutil",
        "@abseil-cpp//absl/container:inlined_vector",
        "@abseil-cpp//absl/status",
        "@abseil-cpp//absl/strings:cord",
        "@abseil-cpp//absl/time",
        "@googletest//:gtest_main",
    ],
)
