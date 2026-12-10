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

#ifdef DALI_BUILD_PROTO3

#include <gtest/gtest.h>
#include <stdexcept>

#include "dali/operators/reader/parser/tfrecord_string_feature.h"

namespace dali {

TEST(TFRecordStringFeatureTest, RejectsEmptyBytesList) {
  try {
    detail::ValidateTFRecordStringFeature(nullptr, 0, "image/encoded", "input.tfrecord");
    FAIL() << "Expected an error for an empty bytes list.";
  } catch (const std::runtime_error &error) {
    EXPECT_STREQ(error.what(),
                 "TFRecord string feature \"image/encoded\" in input.tfrecord: "
                 "expected at least one bytes value, got 0.");
  }
}

TEST(TFRecordStringFeatureTest, RejectsDifferentFeatureKind) {
  for (const char *kind : {"an int64 list", "a float list", "no kind set"}) {
    SCOPED_TRACE(kind);
    try {
      detail::ValidateTFRecordStringFeature(kind, 0, "image/encoded", "input.tfrecord");
      FAIL() << "Expected an error for a different feature kind.";
    } catch (const std::runtime_error &error) {
      EXPECT_EQ(error.what(), make_string("TFRecord string feature \"image/encoded\" in "
                                         "input.tfrecord: expected a bytes list, got ", kind, "."));
    }
  }
}

}  // namespace dali

#endif  // DALI_BUILD_PROTO3
