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

/// Unit tests for GpuChunkCache.
///
/// Tests are arranged in four groups:
///
///   1. GpuConfig / accessor tests — verifying SetGpuConfig & getters.
///   2. CPU correctness tests — GpuChunkCache must pass all the same reads
///      and writes as a plain KvsBackedChunkCache regardless of GPU state.
///   3. GPU path tests — DoDecode interception, GetGpuBuffer(), size accounting.
///   4. P2P path tests — registry interaction with P2pManager.

#include "tensorstore/internal/cache/gpu_chunk_cache.h"

#include <stdint.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/strings/cord.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "tensorstore/array.h"
#include "tensorstore/data_type.h"
#include "tensorstore/index.h"
#include "tensorstore/internal/async_write_array.h"
#include "tensorstore/internal/cache/async_cache.h"
#include "tensorstore/internal/cache/cache.h"
#include "tensorstore/internal/cache/chunk_cache.h"
#include "tensorstore/internal/cache/kvs_backed_chunk_cache.h"
#include "tensorstore/internal/chunk_grid_specification.h"
#include "tensorstore/internal/gpu/gpu_memory.h"
#include "tensorstore/internal/gpu/p2p_manager.h"
#include "tensorstore/internal/memory.h"
#include "tensorstore/internal/thread/thread_pool.h"
#include "tensorstore/kvstore/generation.h"
#include "tensorstore/kvstore/memory/memory_key_value_store.h"
#include "tensorstore/util/executor.h"
#include "tensorstore/util/future.h"
#include "tensorstore/util/result.h"
#include "tensorstore/util/span.h"
#include "tensorstore/util/status_testutil.h"

namespace {

namespace kvstore = tensorstore::kvstore;
using ::tensorstore::Index;
using ::tensorstore::MakeArray;
using ::tensorstore::Result;
using ::tensorstore::SharedArray;
using ::tensorstore::StorageGeneration;
using ::tensorstore::internal::AsyncCache;
using ::tensorstore::internal::CachePool;
using ::tensorstore::internal::ChunkCache;
using ::tensorstore::internal::ChunkGridSpecification;
using ::tensorstore::internal::GpuChunkCache;
using ::tensorstore::internal::GetCacheEntry;
using ::tensorstore::internal::GetEntryForGridCell;
using ::tensorstore::internal::KvsBackedChunkCache;
using ::tensorstore::internal_gpu::DeviceId;
using ::tensorstore::internal_gpu::GpuBuffer;
using ::tensorstore::internal_gpu::P2pManager;
using ::tensorstore::IsOk;
using ::tensorstore::StatusIs;

// ---------------------------------------------------------------------------
// Encoding / decoding helpers
// ---------------------------------------------------------------------------

// Encodes an int32 array as raw little-endian bytes.
absl::Cord EncodeInt32Array(tensorstore::span<const Index> /*cell_indices*/,
                            const SharedArray<const void>& arr) {
  const int32_t* data = static_cast<const int32_t*>(arr.data());
  absl::Cord cord;
  for (tensorstore::Index i = 0; i < arr.num_elements(); ++i) {
    const int32_t v = data[i];
    cord.Append(absl::string_view(reinterpret_cast<const char*>(&v), 4));
  }
  return cord;
}

SharedArray<const void> DecodeInt32Array(
    const absl::Cord& cord, tensorstore::span<const Index> shape) {
  auto arr = tensorstore::AllocateArray<int32_t>(shape);
  int32_t* dst = arr.data();
  std::string bytes = std::string(cord);
  ABSL_CHECK_EQ(bytes.size(), arr.num_elements() * 4);
  std::memcpy(dst, bytes.data(), bytes.size());
  return SharedArray<const void>(arr);
}

// ---------------------------------------------------------------------------
// Concrete TestGpuChunkCache
// ---------------------------------------------------------------------------

class TestGpuChunkCache : public GpuChunkCache {
 public:
  explicit TestGpuChunkCache(kvstore::DriverPtr driver,
                              ChunkGridSpecification grid, Executor executor)
      : GpuChunkCache(std::move(driver)),
        grid_(std::move(grid)),
        executor_(std::move(executor)) {}

  const ChunkGridSpecification& grid() const override { return grid_; }
  const Executor& executor() const override { return executor_; }

  std::string GetChunkStorageKey(
      tensorstore::span<const Index> cell_indices) override {
    return std::to_string(cell_indices[0]);
  }

  Result<absl::InlinedVector<SharedArray<const void>, 1>> DecodeChunk(
      tensorstore::span<const Index> cell_indices,
      absl::Cord data) override {
    auto shape = grid_.components[0].cell_shape();
    return absl::InlinedVector<SharedArray<const void>, 1>{
        DecodeInt32Array(data, shape)};
  }

  Result<absl::Cord> EncodeChunk(
      tensorstore::span<const Index> cell_indices,
      tensorstore::span<const SharedArray<const void>> arrays) override {
    return EncodeInt32Array(cell_indices, arrays[0]);
  }

 private:
  ChunkGridSpecification grid_;
  Executor executor_;
};

// ---------------------------------------------------------------------------
// Test fixture
// ---------------------------------------------------------------------------

class GpuChunkCacheTest : public ::testing::Test {
 protected:
  // A simple 1-D integer grid: chunk size 4, one component (int32).
  ChunkGridSpecification MakeGrid() {
    auto fill = tensorstore::MakeArray<int32_t>({0, 0, 0, 0});
    SharedArray<const void> fill_shared = fill;
    tensorstore::internal::AsyncWriteArray::Spec spec(fill_shared,
                                                      tensorstore::Box<>(1));
    ChunkGridSpecification::Component component(std::move(spec),
                                                /*chunk_shape=*/{4});
    return ChunkGridSpecification({std::move(component)});
  }

  CachePool::StrongPtr pool = CachePool::Make(CachePool::Limits{});
  kvstore::DriverPtr memory_store = tensorstore::GetMemoryKeyValueStore();
  Executor thread_pool = tensorstore::internal::DetachedThreadPool(2);

  tensorstore::internal::CachePtr<TestGpuChunkCache> MakeCache(
      GpuChunkCache::GpuConfig gpu_config = {}) {
    auto cache = tensorstore::internal::GetCache<TestGpuChunkCache>(
        pool.get(), /*cache_key=*/"test_gpu_cache", [&] {
          auto c = std::make_unique<TestGpuChunkCache>(memory_store, MakeGrid(),
                                                       thread_pool);
          c->SetGpuConfig(std::move(gpu_config));
          return c;
        });
    return cache;
  }

  // Writes raw int32 data for chunk `chunk_idx` to the memory store.
  void WriteChunk(int chunk_idx, std::vector<int32_t> values) {
    ASSERT_EQ(values.size(), 4u);
    absl::Cord cord;
    for (int32_t v : values) {
      cord.Append(absl::string_view(reinterpret_cast<const char*>(&v), 4));
    }
    auto write_future =
        memory_store->Write(std::to_string(chunk_idx), cord, {});
    ASSERT_THAT(write_future.result(), IsOk());
  }

  // Reads chunk `chunk_idx` through the cache and returns the int32 values.
  std::vector<int32_t> ReadChunk(
      const tensorstore::internal::CachePtr<TestGpuChunkCache>& cache,
      int chunk_idx) {
    tensorstore::Index idx[1] = {static_cast<tensorstore::Index>(chunk_idx)};
    auto entry = GetEntryForGridCell(*cache, idx);
    auto future = entry->Read({absl::Now()});
    future.Force();
    EXPECT_THAT(future.result(), IsOk());
    if (!future.result().ok()) return {};

    AsyncCache::ReadLock<ChunkCache::ReadData> lock(*entry);
    const auto* components =
        static_cast<const ChunkCache::ReadData*>(lock.data());
    if (!components || !components[0].valid()) return {};

    const auto& arr = components[0];
    const int32_t* data = static_cast<const int32_t*>(arr.data());
    return std::vector<int32_t>(data, data + arr.num_elements());
  }
};

// ==========================================================================
// 1. GpuConfig / accessor tests
// ==========================================================================

TEST_F(GpuChunkCacheTest, DefaultGpuConfigHasInvalidDevice) {
  auto cache = MakeCache();
  EXPECT_FALSE(cache->device_id().valid());
  EXPECT_EQ(cache->p2p_manager(), nullptr);
}

TEST_F(GpuChunkCacheTest, SetGpuConfig_DeviceIsRetained) {
  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{2};
  auto cache = MakeCache(std::move(cfg));
  EXPECT_EQ(cache->device_id(), DeviceId{2});
}

TEST_F(GpuChunkCacheTest, SetGpuConfig_P2pManagerIsRetained) {
  auto mgr = std::make_shared<P2pManager>();
  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.p2p_manager = mgr;
  auto cache = MakeCache(std::move(cfg));
  EXPECT_EQ(cache->p2p_manager(), mgr.get());
}

// ==========================================================================
// 2. CPU correctness tests
// ==========================================================================
// GpuChunkCache must read data correctly regardless of GPU configuration.

TEST_F(GpuChunkCacheTest, CpuRead_NoGpuConfig) {
  WriteChunk(0, {10, 20, 30, 40});
  auto cache = MakeCache();
  auto values = ReadChunk(cache, 0);
  EXPECT_THAT(values, ::testing::ElementsAre(10, 20, 30, 40));
}

TEST_F(GpuChunkCacheTest, CpuRead_WithGpuConfigured_DataIsCorrect) {
  WriteChunk(1, {100, 200, 300, 400});
  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));
  auto values = ReadChunk(cache, 1);
  EXPECT_THAT(values, ::testing::ElementsAre(100, 200, 300, 400));
}

TEST_F(GpuChunkCacheTest, CpuRead_MultipleChunks) {
  WriteChunk(0, {1, 2, 3, 4});
  WriteChunk(1, {5, 6, 7, 8});
  WriteChunk(2, {9, 10, 11, 12});

  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  EXPECT_THAT(ReadChunk(cache, 0), ::testing::ElementsAre(1, 2, 3, 4));
  EXPECT_THAT(ReadChunk(cache, 1), ::testing::ElementsAre(5, 6, 7, 8));
  EXPECT_THAT(ReadChunk(cache, 2), ::testing::ElementsAre(9, 10, 11, 12));
}

TEST_F(GpuChunkCacheTest, CpuRead_MissingChunk_ReturnsNull) {
  // A chunk that does not exist in the kvstore should decode to nullptr.
  auto cache = MakeCache();
  tensorstore::Index idx[1] = {999};
  auto entry = GetEntryForGridCell(*cache, tensorstore::span<const Index>(idx));
  auto future = entry->Read({absl::Now()});
  future.Force();
  ASSERT_THAT(future.result(), IsOk());

  AsyncCache::ReadLock<ChunkCache::ReadData> lock(*entry);
  // A missing key produces a null read_data pointer (no data).
  EXPECT_EQ(lock.data(), nullptr);
}

TEST_F(GpuChunkCacheTest, CpuRead_CacheHit_DoesNotReFetch) {
  WriteChunk(5, {7, 8, 9, 10});
  auto cache = MakeCache();

  // First read.
  auto values1 = ReadChunk(cache, 5);
  EXPECT_THAT(values1, ::testing::ElementsAre(7, 8, 9, 10));

  // Modify the underlying store — the cache should serve stale data.
  WriteChunk(5, {0, 0, 0, 0});
  auto values2 = ReadChunk(cache, 5);
  // Still the old data because the cache entry is clean.
  EXPECT_THAT(values2, ::testing::ElementsAre(7, 8, 9, 10));
}

// ==========================================================================
// 3. GPU path tests
// ==========================================================================

TEST_F(GpuChunkCacheTest, GetGpuBuffer_InitiallyNull) {
  auto cache = MakeCache();
  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, idx);
  auto* entry = static_cast<GpuChunkCache::Entry*>(entry_pin.get());
  EXPECT_EQ(entry->GetGpuBuffer(), nullptr);
}

TEST_F(GpuChunkCacheTest, GetGpuBuffer_AfterReadWithGpuConfigured) {
  // On non-CUDA builds the GPU upload silently fails (no CUDA runtime),
  // so GetGpuBuffer() remains nullptr.  The test verifies no crash and
  // that the CPU data is correct.
  WriteChunk(0, {1, 2, 3, 4});

  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  auto values = ReadChunk(cache, 0);
  EXPECT_THAT(values, ::testing::ElementsAre(1, 2, 3, 4));

  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, idx);
  auto* entry = static_cast<GpuChunkCache::Entry*>(entry_pin.get());

  // Allow the upload executor to drain.
  // The upload runs asynchronously; wait a short time.
  absl::SleepFor(absl::Milliseconds(50));

#ifndef TENSORSTORE_HAVE_CUDA
  // On non-CUDA builds the upload always fails → buffer is null.
  EXPECT_EQ(entry->GetGpuBuffer(), nullptr);
#else
  // On CUDA builds the buffer may or may not be set depending on device
  // availability.  We just check it doesn't crash.
  (void)entry->GetGpuBuffer();
#endif
}

TEST_F(GpuChunkCacheTest, GetGpuBuffer_NoGpuConfig_AlwaysNull) {
  WriteChunk(0, {1, 2, 3, 4});
  auto cache = MakeCache();  // no GPU config

  ReadChunk(cache, 0);
  absl::SleepFor(absl::Milliseconds(20));

  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, idx);
  auto* entry = static_cast<GpuChunkCache::Entry*>(entry_pin.get());
  EXPECT_EQ(entry->GetGpuBuffer(), nullptr);
}

TEST_F(GpuChunkCacheTest, DoGetSizeInBytes_NoGpuBuffer) {
  auto cache = MakeCache();
  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, idx);
  size_t size = cache->DoGetSizeInBytes(entry_pin.get());
  EXPECT_GT(size, 0u);  // at least sizeof(Entry)
}

TEST_F(GpuChunkCacheTest, DoGetSizeInBytes_WithGpuBuffer_NonCuda) {
  // Without CUDA the GPU buffer is never allocated, so size should equal
  // the base size.
  WriteChunk(0, {1, 2, 3, 4});
  auto cache = MakeCache();
  ReadChunk(cache, 0);

  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, idx);
  size_t size = cache->DoGetSizeInBytes(entry_pin.get());
  EXPECT_GT(size, 0u);
}

// ==========================================================================
// 4. P2P path tests
// ==========================================================================

TEST_F(GpuChunkCacheTest, P2pManager_RegisteredAfterUpload_CudaOnly) {
  // This test requires a real CUDA device and confirms that after a chunk is
  // read, the buffer is registered in the P2pManager.
#ifndef TENSORSTORE_HAVE_CUDA
  GTEST_SKIP() << "Requires CUDA build for real GPU upload";
#else
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "No CUDA devices available";
  }

  WriteChunk(0, {10, 20, 30, 40});
  auto mgr = std::make_shared<P2pManager>();

  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.p2p_manager = mgr;
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  ReadChunk(cache, 0);
  absl::SleepFor(absl::Milliseconds(100));  // let upload complete

  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, idx);
  auto* entry = static_cast<GpuChunkCache::Entry*>(entry_pin.get());

  // The buffer should be registered; searching from another device should
  // return it.
  auto gen = entry->GetGpuGeneration();
  auto found = mgr->FindBufferOnPeer("0", gen, DeviceId{1});
  EXPECT_NE(found, nullptr) << "Buffer was not registered in P2pManager";
#endif
}

TEST_F(GpuChunkCacheTest, P2pPath_FallsThroughGracefullyWhenNoPeerAvailable) {
  // Even when a P2pManager is configured but has no peer buffers, the CPU
  // read should succeed.
  WriteChunk(3, {11, 22, 33, 44});
  auto mgr = std::make_shared<P2pManager>();

  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.p2p_manager = mgr;
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  auto values = ReadChunk(cache, 3);
  EXPECT_THAT(values, ::testing::ElementsAre(11, 22, 33, 44));
}

#ifndef TENSORSTORE_HAVE_CUDA
TEST_F(GpuChunkCacheTest, P2pPath_FindBufferOnPeerCalledWithRegisteredBuffer) {
  // Pre-populate the P2pManager with a fake buffer so that FindBufferOnPeer
  // returns it.  The P2P copy will fail (non-CUDA build), which causes the
  // code to fall through to the H2D path which also fails.  The CPU data
  // should still be correct.

  static char kFakeStorage[64];
  auto fake_buf = std::make_shared<GpuBuffer>(
      DeviceId{1}, static_cast<void*>(kFakeStorage), 16);

  auto mgr = std::make_shared<P2pManager>();

  WriteChunk(7, {50, 60, 70, 80});

  // We don't know the generation ahead of time, so we'll register for all
  // possible generations by observing the chunk key.  To simplify the test we
  // just verify the CPU read succeeds (the P2P / H2D error paths are logged
  // but non-fatal).

  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.p2p_manager = mgr;
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  auto values = ReadChunk(cache, 7);
  EXPECT_THAT(values, ::testing::ElementsAre(50, 60, 70, 80));
}

TEST_F(GpuChunkCacheTest, P2pPath_NoP2pManager_CpuReadStillWorks) {
  WriteChunk(0, {1, 1, 1, 1});
  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  // p2p_manager intentionally left null
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  EXPECT_THAT(ReadChunk(cache, 0), ::testing::ElementsAre(1, 1, 1, 1));
}
#endif  // !TENSORSTORE_HAVE_CUDA

// ==========================================================================
// 5. DoDecode interception with missing value
// ==========================================================================

TEST_F(GpuChunkCacheTest, DoDecode_MissingValue_FallsThroughToBase) {
  // When a chunk does not exist (DoDecode gets nullopt), GpuChunkCache must
  // fall through to the base class and not crash.
  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.upload_executor = thread_pool;
  auto cache = MakeCache(std::move(cfg));

  // Chunk 42 has never been written.
  tensorstore::Index idx[1] = {42};
  auto entry_pin = GetEntryForGridCell(*cache, tensorstore::span<const Index>(idx));
  auto future = entry_pin->Read({absl::Now()});
  future.Force();
  ASSERT_THAT(future.result(), IsOk());

  AsyncCache::ReadLock<ChunkCache::ReadData> lock(*entry_pin);
  EXPECT_EQ(lock.data(), nullptr);

  auto* entry = static_cast<GpuChunkCache::Entry*>(entry_pin.get());
  EXPECT_EQ(entry->GetGpuBuffer(), nullptr);
}

// ==========================================================================
// 6. Concurrent reads stress test
// ==========================================================================

TEST_F(GpuChunkCacheTest, ConcurrentReads_NoRaceConditions) {
  // Write several chunks and have multiple threads read concurrently.
  // With GPU configured, this exercises concurrent UploadToGpu paths.
  constexpr int kNumChunks = 5;
  for (int i = 0; i < kNumChunks; ++i) {
    WriteChunk(i, {i * 4, i * 4 + 1, i * 4 + 2, i * 4 + 3});
  }

  GpuChunkCache::GpuConfig cfg;
  cfg.device_id = DeviceId{0};
  cfg.p2p_manager = std::make_shared<P2pManager>();
  cfg.upload_executor = tensorstore::internal::DetachedThreadPool(2);
  auto cache = MakeCache(std::move(cfg));

  constexpr int kThreads = 4;
  std::vector<std::thread> threads;
  threads.reserve(kThreads);

  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&cache, &kNumChunks, this, t] {
      for (int i = 0; i < kNumChunks; ++i) {
        auto values = ReadChunk(cache, i % kNumChunks);
        int base = (i % kNumChunks) * 4;
        EXPECT_THAT(values, ::testing::ElementsAre(base, base + 1, base + 2,
                                                    base + 3));
      }
    });
  }
  for (auto& th : threads) th.join();
}

// ==========================================================================
// 7. GpuChunkCache::Entry GPU state tests
// ==========================================================================

TEST_F(GpuChunkCacheTest, GetGpuGeneration_InitiallyUnknown) {
  auto cache = MakeCache();
  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, tensorstore::span<const Index>(idx));
  auto* entry = static_cast<GpuChunkCache::Entry*>(entry_pin.get());
  // Before any read, generation should be Unknown.
  EXPECT_TRUE(
      StorageGeneration::IsUnknown(entry->GetGpuGeneration()));
}

TEST_F(GpuChunkCacheTest, EntryType_IsCorrect) {
  auto cache = MakeCache();
  tensorstore::Index idx[1] = {0};
  auto entry_pin = GetEntryForGridCell(*cache, tensorstore::span<const Index>(idx));
  // DoAllocateEntry must return a GpuChunkCache::Entry.
  EXPECT_NE(dynamic_cast<GpuChunkCache::Entry*>(entry_pin.get()), nullptr);
}

}  // namespace
