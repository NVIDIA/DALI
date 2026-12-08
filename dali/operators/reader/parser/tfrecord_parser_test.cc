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
#include <string>
#include <vector>

#include "dali/operators/reader/parser/tfrecord_parser.h"

namespace dali {

class TFRecordStringFeatureTest : public ::testing::Test {
 protected:
  void ExpectRejected(const tensorflow::Features &features, const char *expected_error) {
    OpSpec spec("readers___TFRecord");
    spec.AddArg("feature_names", std::vector<std::string>{"image/encoded"});
    spec.AddArg("features", std::vector<TFUtil::Feature>{
                               TFUtil::Feature({}, TFUtil::string, {})});
    TFRecordParser parser(spec);
    Tensor<CPUBackend> output;
    SampleWorkspace ws;
    ws.AddOutput(&output);

    try {
      parser.ParseFeatures(features, "input.tfrecord", &ws);
      FAIL() << "Expected invalid string feature to be rejected.";
    } catch (const std::runtime_error &error) {
      EXPECT_STREQ(error.what(), expected_error);
    }
  }
};

TEST_F(TFRecordStringFeatureTest, RejectsEmptyBytesList) {
  tensorflow::Features features;
  (*features.mutable_feature())["image/encoded"].mutable_bytes_list();
  ExpectRejected(features, "TFRecord string feature \"image/encoded\" in input.tfrecord "
                           "must contain a bytes value.");
}

TEST_F(TFRecordStringFeatureTest, RejectsDifferentFeatureKind) {
  tensorflow::Features features;
  (*features.mutable_feature())["image/encoded"].mutable_int64_list();
  ExpectRejected(features, "TFRecord string feature \"image/encoded\" in input.tfrecord "
                           "must be stored as a bytes list.");
}

}  // namespace dali

#endif  // DALI_BUILD_PROTO3
