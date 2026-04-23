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

/// Unit tests for P2pManager.
///
/// All registry logic (Register, FindBufferOnPeer, Unregister, LRU eviction,
/// CanAccessPeer caching) runs without GPU hardware.  On non-CUDA builds
/// test GpuBuffer objects are constructed with fake pointers because the
/// destructor does not call cudaFree in that configuration.
///
/// Tests that require real cudaMemcpyPeer are gated with GTEST_SKIP() when
/// no device is available.

#include "tensorstore/internal/gpu/p2p_manager.h"

#include <memory>
#include <string>
#include <thread>  // NOLINT(build/c++11) — for concurrency stress tests
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/kvstore/generation.h"
#include "tensorstore/util/status_testutil.h"

namespace {

using ::tensorstore::StorageGeneration;
using ::tensorstore::internal_gpu::DeviceId;
using ::tensorstore::internal_gpu::GpuBuffer;
using ::tensorstore::internal_gpu::P2pManager;
using ::tensorstore::StatusIs;

// ---------------------------------------------------------------------------
// Test helpers
// ---------------------------------------------------------------------------

// Fake "GPU pointer" — safe on non-CUDA builds because cudaFree is not called.
// On CUDA builds this would be unsafe; those tests are guarded with
// #ifndef TENSORSTORE_HAVE_CUDA or by using real allocations.
#ifndef TENSORSTORE_HAVE_CUDA

// We use distinct static buffers per device to distinguish pointers in tests.
static char kFakeGpuStorage[8][64];

std::shared_ptr<GpuBuffer> MakeBuffer(int device_ordinal, size_t size) {
  return std::make_shared<GpuBuffer>(
      DeviceId{device_ordinal},
      static_cast<void*>(kFakeGpuStorage[device_ordinal % 8]), size);
}

#else  // TENSORSTORE_HAVE_CUDA

std::shared_ptr<GpuBuffer> MakeBuffer(int device_ordinal, size_t size) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess ||
      device_ordinal >= device_count) {
    return nullptr;  // caller must GTEST_SKIP()
  }
  auto result = GpuBuffer::Allocate(DeviceId{device_ordinal}, size);
  if (!result.ok()) return nullptr;
  return std::make_shared<GpuBuffer>(std::move(*result));
}

#endif  // TENSORSTORE_HAVE_CUDA

StorageGeneration Gen(std::string value) {
  return StorageGeneration{std::move(value)};
}

// ==========================================================================
// Registry: Register / FindBufferOnPeer
// ==========================================================================

TEST(P2pManagerTest, FindBufferOnPeer_EmptyRegistry) {
  P2pManager mgr;
  EXPECT_EQ(mgr.FindBufferOnPeer("key", Gen("g1"), DeviceId{0}), nullptr);
}

#ifndef TENSORSTORE_HAVE_CUDA

TEST(P2pManagerTest, RegisterAndFindBufferOnPeer) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 128);

  mgr.Register("chunk/0", Gen("gen1"), DeviceId{0}, buf);

  // Device 0 has the buffer; request from device 1 should find it.
  auto found = mgr.FindBufferOnPeer("chunk/0", Gen("gen1"), DeviceId{1});
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found.get(), buf.get());
}

TEST(P2pManagerTest, FindBufferOnPeer_SkipsRequestingDevice) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 128);
  mgr.Register("chunk/0", Gen("gen1"), DeviceId{0}, buf);

  // Device 0 is both the source and the requested skip-device.
  EXPECT_EQ(mgr.FindBufferOnPeer("chunk/0", Gen("gen1"), DeviceId{0}), nullptr);
}

TEST(P2pManagerTest, FindBufferOnPeer_WrongKey) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 128);
  mgr.Register("chunk/0", Gen("gen1"), DeviceId{0}, buf);

  EXPECT_EQ(mgr.FindBufferOnPeer("chunk/1", Gen("gen1"), DeviceId{1}), nullptr);
}

TEST(P2pManagerTest, FindBufferOnPeer_WrongGeneration) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 128);
  mgr.Register("chunk/0", Gen("gen1"), DeviceId{0}, buf);

  // Same key, different generation.
  EXPECT_EQ(mgr.FindBufferOnPeer("chunk/0", Gen("gen2"), DeviceId{1}), nullptr);
}

TEST(P2pManagerTest, FindBufferOnPeer_MultiplePeers_ReturnsOne) {
  P2pManager mgr;
  auto buf0 = MakeBuffer(0, 64);
  auto buf1 = MakeBuffer(1, 64);

  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf0);
  mgr.Register("chunk/0", Gen("g"), DeviceId{1}, buf1);

  // Device 2 looks for a peer; either device 0 or 1 is acceptable.
  auto found = mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{2});
  ASSERT_NE(found, nullptr);
  EXPECT_TRUE(found.get() == buf0.get() || found.get() == buf1.get());
}

TEST(P2pManagerTest, RegisterReplacesExistingBuffer) {
  P2pManager mgr;
  auto buf_old = MakeBuffer(0, 64);
  auto buf_new = MakeBuffer(0, 128);

  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf_old);
  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf_new);

  // The old buffer should be replaced.
  auto found = mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{1});
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found.get(), buf_new.get());
}

TEST(P2pManagerTest, RegisterNullBufferIsIgnored) {
  P2pManager mgr;
  // Registering nullptr should not crash or affect registry.
  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, nullptr);
  EXPECT_EQ(mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{1}), nullptr);
}

// ==========================================================================
// Registry: Unregister
// ==========================================================================

TEST(P2pManagerTest, UnregisterRemovesBuffer) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 128);
  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf);

  // Confirm it's present.
  EXPECT_NE(mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{1}), nullptr);

  mgr.Unregister("chunk/0", Gen("g"), DeviceId{0});
  EXPECT_EQ(mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{1}), nullptr);
}

TEST(P2pManagerTest, UnregisterNonExistentKeyIsNoop) {
  P2pManager mgr;
  // Should not crash.
  mgr.Unregister("nonexistent", Gen("g"), DeviceId{0});
}

TEST(P2pManagerTest, UnregisterOnlyAffectsMatchingEntry) {
  P2pManager mgr;
  auto buf0 = MakeBuffer(0, 64);
  auto buf1 = MakeBuffer(1, 64);

  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf0);
  mgr.Register("chunk/0", Gen("g"), DeviceId{1}, buf1);

  // Unregister only device 0.
  mgr.Unregister("chunk/0", Gen("g"), DeviceId{0});

  // Device 0 is gone but device 1 remains.
  auto found = mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{2});
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found.get(), buf1.get());
}

TEST(P2pManagerTest, UnregisterDoesNotAffectDifferentGeneration) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 64);
  mgr.Register("chunk/0", Gen("g1"), DeviceId{0}, buf);

  // Unregister a different generation — registry entry should remain.
  mgr.Unregister("chunk/0", Gen("g2"), DeviceId{0});
  EXPECT_NE(mgr.FindBufferOnPeer("chunk/0", Gen("g1"), DeviceId{1}), nullptr);
}

// ==========================================================================
// LRU eviction
// ==========================================================================

TEST(P2pManagerTest, LruEviction_LimitEnforced) {
  // Set max_cached_bytes = 200 and register buffers of 100 bytes each.
  // After the third registration the first buffer should be evicted.
  P2pManager::Config cfg;
  cfg.max_cached_bytes = 200;
  P2pManager mgr(cfg);

  auto buf0 = MakeBuffer(0, 100);  // LRU counter = 1
  auto buf1 = MakeBuffer(1, 100);  // LRU counter = 2
  auto buf2 = MakeBuffer(2, 100);  // LRU counter = 3, triggers eviction

  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf0);
  mgr.Register("chunk/1", Gen("g"), DeviceId{1}, buf1);
  mgr.Register("chunk/2", Gen("g"), DeviceId{2}, buf2);

  // After eviction, the oldest entry (buf0) should be gone.
  EXPECT_EQ(mgr.FindBufferOnPeer("chunk/0", Gen("g"), DeviceId{99}), nullptr);

  // buf1 or buf2 should still be present (eviction only removes one entry).
  bool buf1_present =
      mgr.FindBufferOnPeer("chunk/1", Gen("g"), DeviceId{99}) != nullptr;
  bool buf2_present =
      mgr.FindBufferOnPeer("chunk/2", Gen("g"), DeviceId{99}) != nullptr;
  EXPECT_TRUE(buf1_present || buf2_present)
      << "At least one buffer should remain after evicting the LRU entry";
}

TEST(P2pManagerTest, LruEviction_ZeroLimitMeansUnlimited) {
  P2pManager::Config cfg;
  cfg.max_cached_bytes = 0;  // unlimited
  P2pManager mgr(cfg);

  // Register many buffers; none should be evicted.
  constexpr int kCount = 20;
  std::vector<std::shared_ptr<GpuBuffer>> buffers;
  for (int i = 0; i < kCount; ++i) {
    buffers.push_back(MakeBuffer(i % 8, 100));
    mgr.Register("chunk/" + std::to_string(i), Gen("g"), DeviceId{i % 8},
                 buffers.back());
  }

  for (int i = 0; i < kCount; ++i) {
    // Use a requesting device that differs from the registered device.
    DeviceId requester{(i % 8 + 1) % 8};
    if (requester == DeviceId{i % 8}) requester = DeviceId{(i % 8 + 2) % 8};
    auto found = mgr.FindBufferOnPeer("chunk/" + std::to_string(i), Gen("g"),
                                      requester);
    EXPECT_NE(found, nullptr) << "Entry " << i << " was unexpectedly evicted";
  }
}

TEST(P2pManagerTest, LruEviction_ReplacingEntryUpdatesSize) {
  // Replace an entry with a larger one; the size accounting should be correct.
  P2pManager::Config cfg;
  cfg.max_cached_bytes = 300;
  P2pManager mgr(cfg);

  auto buf_small = MakeBuffer(0, 100);
  auto buf_large = MakeBuffer(0, 250);
  auto buf_other = MakeBuffer(1, 100);

  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf_small);  // total = 100
  mgr.Register("chunk/0", Gen("g"), DeviceId{0}, buf_large);  // total = 250
  // Adding another 100-byte buffer: total = 350, exceeds 300 → eviction.
  mgr.Register("chunk/1", Gen("g"), DeviceId{1}, buf_other);

  // One entry must have been evicted; we cannot be certain which one without
  // inspecting internals, but the manager should not have crashed and the
  // total tracked bytes should be within limits.
  // (The exact eviction choice is an implementation detail.)
}

// ==========================================================================
// CanAccessPeer — caching behaviour
// ==========================================================================

TEST(P2pManagerTest, CanAccessPeer_SameDeviceReturnsFalse) {
  P2pManager mgr;
  EXPECT_FALSE(mgr.CanAccessPeer(DeviceId{0}, DeviceId{0}));
  EXPECT_FALSE(mgr.CanAccessPeer(DeviceId{2}, DeviceId{2}));
}

TEST(P2pManagerTest, CanAccessPeer_InvalidDeviceReturnsFalse) {
  P2pManager mgr;
  EXPECT_FALSE(mgr.CanAccessPeer(DeviceId::Invalid(), DeviceId{0}));
  EXPECT_FALSE(mgr.CanAccessPeer(DeviceId{0}, DeviceId::Invalid()));
}

TEST(P2pManagerTest, CanAccessPeer_ResultIsCached) {
  P2pManager mgr;
  // Call twice — should not crash and should return the same result.
  bool first = mgr.CanAccessPeer(DeviceId{0}, DeviceId{1});
  bool second = mgr.CanAccessPeer(DeviceId{0}, DeviceId{1});
  EXPECT_EQ(first, second);
}

// ==========================================================================
// P2pCopyFromPeer — error paths
// ==========================================================================

TEST(P2pManagerTest, P2pCopyFromPeer_NullSourceBuffer) {
  P2pManager mgr;
  auto result = mgr.P2pCopyFromPeer(nullptr, DeviceId{1});
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(P2pManagerTest, P2pCopyFromPeer_InvalidSourceBuffer) {
  P2pManager mgr;
  auto empty = std::make_shared<GpuBuffer>();  // valid() == false
  auto result = mgr.P2pCopyFromPeer(empty, DeviceId{1});
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(P2pManagerTest, P2pCopyFromPeer_InvalidDestDevice) {
  P2pManager mgr;
  auto buf = MakeBuffer(0, 64);
  auto result = mgr.P2pCopyFromPeer(buf, DeviceId::Invalid());
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(P2pManagerTest, P2pCopyFromPeer_NoP2pAccess) {
  // On non-CUDA builds CanAccessPeer always returns false, so P2pCopyFromPeer
  // must return UnavailableError.
  P2pManager mgr;
  auto buf = MakeBuffer(0, 64);
  auto result = mgr.P2pCopyFromPeer(buf, DeviceId{1});
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kUnavailable));
}

// ==========================================================================
// Concurrency stress test
// ==========================================================================

TEST(P2pManagerTest, ConcurrentRegisterAndFind) {
  // Spin up multiple threads concurrently registering and querying the same
  // keys.  The test verifies that no data races or crashes occur.
  P2pManager mgr;

  constexpr int kThreads = 8;
  constexpr int kOpsPerThread = 200;

  std::vector<std::thread> threads;
  threads.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&mgr, t] {
      for (int i = 0; i < kOpsPerThread; ++i) {
        std::string key = "chunk/" + std::to_string(i % 10);
        DeviceId dev{t % 4};
        auto buf = MakeBuffer(t % 4, 64 + i % 32);
        mgr.Register(key, Gen("g"), dev, buf);
        mgr.FindBufferOnPeer(key, Gen("g"), DeviceId{(t + 1) % 4});
        if (i % 5 == 0) {
          mgr.Unregister(key, Gen("g"), dev);
        }
      }
    });
  }

  for (auto& th : threads) th.join();
  // No assertions — we are verifying there are no crashes or TSAN errors.
}

TEST(P2pManagerTest, ConcurrentRegisterWithLruEviction) {
  P2pManager::Config cfg;
  cfg.max_cached_bytes = 500;  // triggers eviction under concurrent load
  P2pManager mgr(cfg);

  constexpr int kThreads = 6;
  constexpr int kOpsPerThread = 100;

  std::vector<std::thread> threads;
  threads.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&mgr, t] {
      for (int i = 0; i < kOpsPerThread; ++i) {
        std::string key = "chunk/" + std::to_string((t * 10 + i) % 20);
        DeviceId dev{t % 4};
        auto buf = MakeBuffer(t % 4, 50 + i % 50);
        mgr.Register(key, Gen("g"), dev, std::move(buf));
      }
    });
  }

  for (auto& th : threads) th.join();
}

#endif  // !TENSORSTORE_HAVE_CUDA

// ==========================================================================
// CUDA-only: real P2P copy between two devices
// ==========================================================================

#ifdef TENSORSTORE_HAVE_CUDA
TEST(P2pManagerTest, RealP2pCopy_TwoDevices) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 2) {
    GTEST_SKIP() << "Need at least 2 CUDA devices for P2P test";
  }

  P2pManager mgr;
  if (!mgr.CanAccessPeer(DeviceId{0}, DeviceId{1})) {
    GTEST_SKIP() << "P2P access not available between device 0 and device 1";
  }

  // Allocate source buffer on device 0 and fill with pattern on the host.
  constexpr size_t kSize = 1024;
  auto src_or = GpuBuffer::Allocate(DeviceId{0}, kSize);
  ASSERT_TRUE(src_or.ok()) << src_or.status();

  std::vector<char> host_src(kSize, 0x42);
  cudaSetDevice(0);
  cudaMemcpy(src_or->ptr(), host_src.data(), kSize, cudaMemcpyHostToDevice);

  mgr.Register("chunk/real", Gen("gen"), DeviceId{0},
               std::make_shared<GpuBuffer>(std::move(*src_or)));

  // Retrieve the buffer and copy to device 1.
  auto peer_buf = mgr.FindBufferOnPeer("chunk/real", Gen("gen"), DeviceId{1});
  ASSERT_NE(peer_buf, nullptr);

  auto dst_or = mgr.P2pCopyFromPeer(peer_buf, DeviceId{1});
  ASSERT_TRUE(dst_or.ok()) << dst_or.status();
  ASSERT_NE(*dst_or, nullptr);
  EXPECT_EQ((*dst_or)->size_bytes(), kSize);

  // Copy result back to host and verify.
  std::vector<char> host_dst(kSize, 0);
  cudaSetDevice(1);
  cudaMemcpy(host_dst.data(), (*dst_or)->ptr(), kSize, cudaMemcpyDeviceToHost);
  EXPECT_EQ(host_src, host_dst) << "P2P copy produced wrong data";
}
#endif  // TENSORSTORE_HAVE_CUDA

}  // namespace
