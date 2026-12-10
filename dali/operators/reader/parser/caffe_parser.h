// Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef DALI_OPERATORS_READER_PARSER_CAFFE_PARSER_H_
#define DALI_OPERATORS_READER_PARSER_CAFFE_PARSER_H_

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string_view>

#include "dali/core/math_util.h"
#include "dali/core/tensor_shape_print.h"
#include "dali/pipeline/operator/op_spec.h"
#include "dali/operators/reader/parser/parser.h"
#include "dali/operators/reader/parser/caffe.pb.h"

namespace dali {

namespace detail {

inline void ValidateCaffeRawImageSize(int height, int width, int channels,
                                     uint64_t data_size, std::string_view source_info) {
  const TensorShape<3> shape{height, width, channels};
  if (height < 0 || width < 0 || channels < 0) {
    throw std::runtime_error(make_string("Caffe raw image dimensions must be non-negative, got [",
                                         shape, "] (height, width, channels). Record: ",
                                         source_info, "."));
  }
  // The product of two 32-bit dimensions fits in Index.
  Index image_size = 0;
  if (mul_overflow(image_size, static_cast<Index>(height) * width, channels)) {
    throw std::runtime_error(make_string("Caffe raw image dimensions [", shape, "] require more ",
                                         "than ", std::numeric_limits<Index>::max(), " bytes, ",
                                         "and the payload contains ", data_size, " bytes. Record: ",
                                         source_info, "."));
  }
  if (static_cast<uint64_t>(image_size) != data_size) {
    throw std::runtime_error(make_string("Caffe raw image dimensions [", shape, "] require ",
                                         image_size, " bytes, got ", data_size, " bytes. Record: ",
                                         source_info, "."));
  }
}

}  // namespace detail

class CaffeParser : public Parser<Tensor<CPUBackend>> {
 public:
  explicit CaffeParser(const OpSpec& spec) :
    Parser(spec),
    image_available_(spec.GetArgument<bool>("image_available")),
    label_available_(spec.GetArgument<bool>("label_available")) {}

  void Parse(const Tensor<CPUBackend>& data, SampleWorkspace* ws) override {
    caffe::Datum datum;
    int out_tensors = 0;
    DALI_ENFORCE(datum.ParseFromArray(data.raw_data(), data.size()),
      make_string("Error while parsing Caffe file: ", data.GetSourceInfo(),
                  " (raw data length: ", data.size(), " bytes)."));

    if (image_available_) {
      const bool encoded_data = !datum.has_encoded() || datum.encoded();
      const auto &image_data = datum.data();
      const size_t data_size = image_data.size();
      const auto source_info = data.GetSourceInfo();
      auto& image = ws->Output<CPUBackend>(out_tensors);
      if (encoded_data) {
        image.Resize({static_cast<Index>(data_size)}, DALI_UINT8);
      } else {
        const auto height = datum.height();
        const auto width = datum.width();
        const auto channels = datum.channels();
        detail::ValidateCaffeRawImageSize(height, width, channels, data_size, source_info);
        image.Resize({height, width, channels}, DALI_UINT8);
      }
      if (data_size > 0) {
        std::memcpy(image.mutable_data<uint8_t>(), image_data.data(), data_size);
      }
      image.SetSourceInfo(source_info);
      out_tensors++;
    }

    if (label_available_) {
      auto& label = ws->Output<CPUBackend>(out_tensors);
      if (datum.has_label()) {
        // copy label
        label.Resize({1}, DALI_INT32);
        label.mutable_data<int>()[0] = datum.label();
      } else {
        label.Resize({0}, DALI_INT32);
      }
      out_tensors++;
    }
  }

 private:
  bool image_available_;
  bool label_available_;
};

};  // namespace dali

#endif  // DALI_OPERATORS_READER_PARSER_CAFFE_PARSER_H_
