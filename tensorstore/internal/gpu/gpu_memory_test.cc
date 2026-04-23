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

/// Unit tests for gpu_memory.h / gpu_memory.cc.
///
/// Tests are structured so that:
///   - All tests compile on both CUDA and non-CUDA builds.
///   - Tests that require real GPU hardware are gated with
///     GTEST_SKIP() / #ifdef TENSORSTORE_HAVE_CUDA.
///   - The non-CUDA fallback paths (UnimplementedError, valid()==false) are
///     always verified.

#include "tensorstore/internal/gpu/gpu_memory.h"

#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "tensorstore/util/status_testutil.h"

namespace {

using ::tensorstore::internal_gpu::CanAccessPeer;
using ::tensorstore::internal_gpu::DeviceId;
using ::tensorstore::internal_gpu::GpuBuffer;
using ::tensorstore::internal_gpu::P2pCopy;
using ::tensorstore::internal_gpu::PinnedHostBuffer;
using ::tensorstore::StatusIs;

// ==========================================================================
// DeviceId
// ==========================================================================

TEST(DeviceIdTest, DefaultIsInvalid) {
  DeviceId d;
  EXPECT_FALSE(d.valid());
  EXPECT_EQ(d.ordinal, -1);
}

TEST(DeviceIdTest, InvalidFactory) {
  EXPECT_FALSE(DeviceId::Invalid().valid());
  EXPECT_EQ(DeviceId::Invalid().ordinal, -1);
}

TEST(DeviceIdTest, PositiveOrdinalIsValid) {
  EXPECT_TRUE(DeviceId{0}.valid());
  EXPECT_TRUE(DeviceId{1}.valid());
  EXPECT_TRUE(DeviceId{7}.valid());
}

TEST(DeviceIdTest, Equality) {
  EXPECT_EQ(DeviceId{0}, DeviceId{0});
  EXPECT_EQ(DeviceId{3}, DeviceId{3});
  EXPECT_NE(DeviceId{0}, DeviceId{1});
  EXPECT_NE(DeviceId{0}, DeviceId::Invalid());
  EXPECT_EQ(DeviceId::Invalid(), DeviceId::Invalid());
}

// ==========================================================================
// GpuBuffer — default construction
// ==========================================================================

TEST(GpuBufferTest, DefaultConstruction) {
  GpuBuffer buf;
  EXPECT_FALSE(buf.valid());
  EXPECT_EQ(buf.ptr(), nullptr);
  EXPECT_EQ(buf.size_bytes(), 0u);
  EXPECT_FALSE(buf.device_id().valid());
}

// ==========================================================================
// GpuBuffer — move semantics
// ==========================================================================

#ifndef TENSORSTORE_HAVE_CUDA
// On non-CUDA builds it is safe to construct a GpuBuffer with a fake
// pointer because the destructor does not call cudaFree.

static char kFakeGpuStorage[256];  // fake "device memory" for testing

GpuBuffer MakeTestGpuBuffer(DeviceId dev, size_t size) {
  return GpuBuffer(dev, static_cast<void*>(kFakeGpuStorage), size);
}

TEST(GpuBufferTest, ConstructWithPointer_NonCuda) {
  GpuBuffer buf(DeviceId{0}, static_cast<void*>(kFakeGpuStorage), 128);
  EXPECT_TRUE(buf.valid());
  EXPECT_EQ(buf.ptr(), static_cast<void*>(kFakeGpuStorage));
  EXPECT_EQ(buf.size_bytes(), 128u);
  EXPECT_EQ(buf.device_id(), DeviceId{0});
}

TEST(GpuBufferTest, MoveConstruction_NonCuda) {
  GpuBuffer src(DeviceId{1}, static_cast<void*>(kFakeGpuStorage), 64);
  GpuBuffer dst(std::move(src));

  EXPECT_TRUE(dst.valid());
  EXPECT_EQ(dst.device_id(), DeviceId{1});
  EXPECT_EQ(dst.size_bytes(), 64u);

  // Source must be emptied.
  EXPECT_FALSE(src.valid());  // NOLINT(bugprone-use-after-move)
  EXPECT_EQ(src.ptr(), nullptr);
  EXPECT_EQ(src.size_bytes(), 0u);
  EXPECT_FALSE(src.device_id().valid());
}

TEST(GpuBufferTest, MoveAssignment_NonCuda) {
  GpuBuffer src(DeviceId{2}, static_cast<void*>(kFakeGpuStorage), 32);
  GpuBuffer dst;
  dst = std::move(src);

  EXPECT_TRUE(dst.valid());
  EXPECT_EQ(dst.device_id(), DeviceId{2});
  EXPECT_EQ(dst.size_bytes(), 32u);
  EXPECT_FALSE(src.valid());  // NOLINT(bugprone-use-after-move)
}

TEST(GpuBufferTest, SelfMoveAssignment_NonCuda) {
  GpuBuffer buf(DeviceId{0}, static_cast<void*>(kFakeGpuStorage), 16);
  GpuBuffer* p = &buf;
  buf = std::move(*p);  // self-move should be a no-op
  // After a self-move-assign, the object should remain in a defined state.
  // (Either valid or not, but not crashing.)
}

#endif  // !TENSORSTORE_HAVE_CUDA

// ==========================================================================
// GpuBuffer::Allocate
// ==========================================================================

TEST(GpuBufferTest, AllocateZeroBytes) {
  auto result = GpuBuffer::Allocate(DeviceId{0}, 0);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(GpuBufferTest, AllocateInvalidDevice) {
  auto result = GpuBuffer::Allocate(DeviceId::Invalid(), 100);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

#ifndef TENSORSTORE_HAVE_CUDA
TEST(GpuBufferTest, AllocateReturnsUnimplementedWithoutCuda) {
  auto result = GpuBuffer::Allocate(DeviceId{0}, 1024);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kUnimplemented));
}
#else
TEST(GpuBufferTest, AllocateSucceedsOnCudaBuildWithDevice) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "No CUDA devices available";
  }
  auto result = GpuBuffer::Allocate(DeviceId{0}, 1024);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_TRUE(result->valid());
  EXPECT_NE(result->ptr(), nullptr);
  EXPECT_EQ(result->size_bytes(), 1024u);
  EXPECT_EQ(result->device_id(), DeviceId{0});
}

TEST(GpuBufferTest, AllocateMovedBufferIsFreedOnDestruct) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "No CUDA devices available";
  }
  void* raw_ptr = nullptr;
  {
    auto result = GpuBuffer::Allocate(DeviceId{0}, 512);
    ASSERT_TRUE(result.ok());
    raw_ptr = result->ptr();
  }
  // After the GpuBuffer is destroyed the device memory should be freed.
  // We can't directly verify this without additional CUDA APIs, but the
  // destructor path is exercised here.
  (void)raw_ptr;
}
#endif  // TENSORSTORE_HAVE_CUDA

// ==========================================================================
// PinnedHostBuffer — default construction
// ==========================================================================

TEST(PinnedHostBufferTest, DefaultConstruction) {
  PinnedHostBuffer buf;
  EXPECT_FALSE(buf.valid());
  EXPECT_EQ(buf.ptr(), nullptr);
  EXPECT_EQ(buf.size_bytes(), 0u);
}

// ==========================================================================
// PinnedHostBuffer — move semantics (non-CUDA builds use heap memory)
// ==========================================================================

#ifndef TENSORSTORE_HAVE_CUDA
TEST(PinnedHostBufferTest, MoveConstruction_NonCuda) {
  // On non-CUDA builds the destructor does not call cudaFreeHost.
  static char fake_pinned[64];
  PinnedHostBuffer src(static_cast<void*>(fake_pinned), 64);
  PinnedHostBuffer dst(std::move(src));

  EXPECT_TRUE(dst.valid());
  EXPECT_EQ(dst.ptr(), static_cast<void*>(fake_pinned));
  EXPECT_EQ(dst.size_bytes(), 64u);
  EXPECT_FALSE(src.valid());  // NOLINT(bugprone-use-after-move)
}

TEST(PinnedHostBufferTest, MoveAssignment_NonCuda) {
  static char fake_pinned[64];
  PinnedHostBuffer src(static_cast<void*>(fake_pinned), 32);
  PinnedHostBuffer dst;
  dst = std::move(src);

  EXPECT_TRUE(dst.valid());
  EXPECT_EQ(dst.size_bytes(), 32u);
  EXPECT_FALSE(src.valid());  // NOLINT(bugprone-use-after-move)
}
#endif  // !TENSORSTORE_HAVE_CUDA

// ==========================================================================
// PinnedHostBuffer::Allocate
// ==========================================================================

TEST(PinnedHostBufferTest, AllocateZeroBytes) {
  auto result = PinnedHostBuffer::Allocate(0);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

#ifndef TENSORSTORE_HAVE_CUDA
TEST(PinnedHostBufferTest, AllocateReturnsUnimplementedWithoutCuda) {
  auto result = PinnedHostBuffer::Allocate(512);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kUnimplemented));
}
#else
TEST(PinnedHostBufferTest, AllocateSucceedsOnCudaBuildWithDevice) {
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
    GTEST_SKIP() << "No CUDA devices available";
  }
  auto result = PinnedHostBuffer::Allocate(4096);
  ASSERT_TRUE(result.ok()) << result.status();
  EXPECT_TRUE(result->valid());
  EXPECT_NE(result->ptr(), nullptr);
  EXPECT_EQ(result->size_bytes(), 4096u);
  // Ensure we can write to the pinned memory.
  std::memset(result->ptr(), 0xAB, 4096);
}
#endif  // TENSORSTORE_HAVE_CUDA

// ==========================================================================
// CanAccessPeer
// ==========================================================================

TEST(CanAccessPeerTest, InvalidDeviceReturnsFalse) {
  EXPECT_FALSE(CanAccessPeer(DeviceId::Invalid(), DeviceId{0}));
  EXPECT_FALSE(CanAccessPeer(DeviceId{0}, DeviceId::Invalid()));
  EXPECT_FALSE(CanAccessPeer(DeviceId::Invalid(), DeviceId::Invalid()));
}

TEST(CanAccessPeerTest, SameDeviceReturnsFalse) {
  EXPECT_FALSE(CanAccessPeer(DeviceId{0}, DeviceId{0}));
  EXPECT_FALSE(CanAccessPeer(DeviceId{1}, DeviceId{1}));
}

#ifndef TENSORSTORE_HAVE_CUDA
TEST(CanAccessPeerTest, AlwaysFalseWithoutCuda) {
  EXPECT_FALSE(CanAccessPeer(DeviceId{0}, DeviceId{1}));
  EXPECT_FALSE(CanAccessPeer(DeviceId{1}, DeviceId{0}));
}
#endif  // !TENSORSTORE_HAVE_CUDA

// ==========================================================================
// P2pCopy
// ==========================================================================

TEST(P2pCopyTest, InvalidSourceDeviceReturnsError) {
  char buf[8];
  EXPECT_THAT(P2pCopy(buf, DeviceId{0}, buf, DeviceId::Invalid(), 8),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(P2pCopyTest, InvalidDestDeviceReturnsError) {
  char buf[8];
  EXPECT_THAT(P2pCopy(buf, DeviceId::Invalid(), buf, DeviceId{0}, 8),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

#ifndef TENSORSTORE_HAVE_CUDA
TEST(P2pCopyTest, ReturnsUnimplementedWithoutCuda) {
  char src[8] = {}, dst[8] = {};
  EXPECT_THAT(P2pCopy(dst, DeviceId{0}, src, DeviceId{1}, 8),
              StatusIs(absl::StatusCode::kUnimplemented));
}
#endif  // !TENSORSTORE_HAVE_CUDA

}  // namespace
