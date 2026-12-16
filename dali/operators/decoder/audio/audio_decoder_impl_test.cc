// Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <utility>
#include "dali/operators/decoder/audio/audio_decoder_impl.h"

namespace dali {
namespace test {

TEST(AudioDecoderImpl, ProcessOffsetAndLength) {
  int64_t start = 0;
  int64_t total_length = static_cast<int64_t>(3.4 * 16000);
  AudioMetadata meta{total_length, 16000, 1};  // 3.40s at 16kHz
  {
    int64_t offset = static_cast<int64_t>(0.5 * meta.sample_rate);
    int64_t length = static_cast<int64_t>(1.0 * meta.sample_rate);
    ASSERT_EQ(std::make_pair(offset, length), ProcessOffsetAndLength(meta, 0.5, 1.0));
  }
  {
    ASSERT_EQ(std::make_pair(start, total_length), ProcessOffsetAndLength(meta, -1.0, 5.0));
    ASSERT_EQ(std::make_pair(start, total_length), ProcessOffsetAndLength(meta, -1.0, -1.0));
  }

  {
    int64_t offset = static_cast<int64_t>(2.0 * meta.sample_rate);
    int64_t duration = total_length - offset;
    ASSERT_EQ(std::make_pair(offset, duration), ProcessOffsetAndLength(meta, 2.0, 3.4));
  }

  {
    int64_t offset = 0;
    int64_t duration = static_cast<int64_t>(2.4 * meta.sample_rate);
    ASSERT_EQ(std::make_pair(offset, duration), ProcessOffsetAndLength(meta, -1.0, 2.4));
  }

  {
    int64_t offset = static_cast<int64_t>(0.45 * meta.sample_rate);
    int64_t duration = total_length - offset;
    ASSERT_EQ(std::make_pair(offset, duration), ProcessOffsetAndLength(meta, 0.45, -1.0));
  }
}

TEST(AudioDecoderImplTest, RejectInvalidOffsetAndLength) {
  AudioMetadata meta{8000, 16000, 1};
  for (double offset : {1.0, std::numeric_limits<double>::max()}) {
    for (double length : {-1.0, 0.0, 0.25, 10.0}) {
      SCOPED_TRACE(::testing::Message() << "offset=" << offset << ", length=" << length);
      EXPECT_THROW(ProcessOffsetAndLength(meta, offset, length), std::out_of_range);
    }
  }
  for (double value : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity(),
                       -std::numeric_limits<double>::infinity()}) {
    EXPECT_THROW(ProcessOffsetAndLength(meta, value, -1.0), std::invalid_argument);
    EXPECT_THROW(ProcessOffsetAndLength(meta, 0.0, value), std::invalid_argument);
  }
  AudioMetadata large_meta{(int64_t{1} << 62) - 1, 1, 1};
  EXPECT_THROW(ProcessOffsetAndLength(large_meta, 0x1p62, -1.0), std::out_of_range);
  large_meta.length = std::numeric_limits<int64_t>::max();
  EXPECT_THROW(ProcessOffsetAndLength(large_meta, 0x1p63, -1.0), std::out_of_range);
}

TEST(AudioDecoderImplTest, ClipOffsetAndLength) {
  AudioMetadata meta{8000, 16000, 1};
  EXPECT_EQ(std::make_pair(8000L, 0L), ProcessOffsetAndLength(meta, 0.5, -1.0));
  EXPECT_EQ(std::make_pair(0L, 0L), ProcessOffsetAndLength(meta, 0.0, 0.0));
  EXPECT_EQ(std::make_pair(0L, 8000L), ProcessOffsetAndLength(meta, -1.0, -1.0));
  EXPECT_EQ(std::make_pair(4000L, 4000L), ProcessOffsetAndLength(meta, 0.25, 1.0));
  EXPECT_EQ(std::make_pair(4000L, 4000L),
            ProcessOffsetAndLength(meta, 0.25, std::numeric_limits<double>::max()));
  // Both operands fit in int64_t, but their sum would overflow.
  AudioMetadata long_meta{int64_t{1} << 62, 1, 1};
  EXPECT_EQ(std::make_pair(int64_t{1} << 61, int64_t{1} << 61),
            ProcessOffsetAndLength(long_meta, 0x1p61, 0x1p63 - 1024));

  // The available sample count rounds down to the requested count as a double.
  constexpr int64_t requested_samples = int64_t{1} << 53;
  AudioMetadata precise_meta{requested_samples + 1, 1, 1};
  EXPECT_EQ(std::make_pair(int64_t{0}, requested_samples),
            ProcessOffsetAndLength(precise_meta, 0.0, 0x1p53));
}

}  // namespace test
}  // namespace dali
