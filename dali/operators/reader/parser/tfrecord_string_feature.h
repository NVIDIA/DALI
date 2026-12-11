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

#ifndef DALI_OPERATORS_READER_PARSER_TFRECORD_STRING_FEATURE_H_
#define DALI_OPERATORS_READER_PARSER_TFRECORD_STRING_FEATURE_H_

#include <stdexcept>
#include <string>

#include "dali/core/format.h"

namespace dali {

namespace detail {

inline void ValidateTFRecordStringFeature(const char *unexpected_kind, int value_count,
                                         const std::string &name, const std::string &source) {
  if (unexpected_kind != nullptr) {
    throw std::runtime_error(make_string("TFRecord string feature \"", name, "\" in ", source,
                                         ": expected a bytes list, got ", unexpected_kind, "."));
  }
  if (value_count == 0) {
    throw std::runtime_error(
        make_string("TFRecord string feature \"", name, "\" in ", source,
                    ": expected at least one bytes value, got ", value_count, "."));
  }
}

}  // namespace detail

}  // namespace dali

#endif  // DALI_OPERATORS_READER_PARSER_TFRECORD_STRING_FEATURE_H_
