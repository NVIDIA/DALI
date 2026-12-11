// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <string_view>

#include "dali/operators/reader/parser/caffe_parser.h"

namespace dali {

TEST(CaffeRawImageSizeTest, RejectsNegativeDimensions) {
  EXPECT_THROW(detail::ValidateCaffeRawImageSize(-1, 0, 1, 0, ""), std::runtime_error);
  EXPECT_THROW(detail::ValidateCaffeRawImageSize(0, -1, 1, 0, ""), std::runtime_error);
  EXPECT_THROW(detail::ValidateCaffeRawImageSize(1, 0, -1, 0, ""), std::runtime_error);
}

TEST(CaffeRawImageSizeTest, ComputesSizeAboveInt32Range) {
  constexpr int extent = std::numeric_limits<int>::max();
  constexpr uint64_t expected = 3ULL * extent;
  EXPECT_NO_THROW(detail::ValidateCaffeRawImageSize(extent, 3, 1, expected, ""));
  EXPECT_THROW(detail::ValidateCaffeRawImageSize(extent, 3, 1, 1, ""), std::runtime_error);
}

TEST(CaffeRawImageSizeTest, RejectsSizeAboveIndexRange) {
  constexpr int extent = std::numeric_limits<int>::max();
  constexpr std::string_view source_info = "images.lmdb at key 00000000";
  try {
    detail::ValidateCaffeRawImageSize(extent, extent, extent, 1, source_info);
    FAIL() << "Expected an overflow error";
  } catch (const std::runtime_error &e) {
    std::string_view message = e.what();
    EXPECT_NE(message.find("require more than"), std::string_view::npos) << message;
    EXPECT_NE(message.find(source_info), std::string_view::npos) << message;
  }
}

}  // namespace dali
