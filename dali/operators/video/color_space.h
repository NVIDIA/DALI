// Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#ifndef DALI_OPERATORS_VIDEO_COLOR_SPACE_H_
#define DALI_OPERATORS_VIDEO_COLOR_SPACE_H_

#include <cuda_runtime_api.h>
#include <stdint.h>
#include "dali/core/api_helper.h"
#include "dali/core/span.h"

namespace dali {

enum VideoColorSpaceConversionType {
    // ITU-R BT.601 matrix, limited range
    VIDEO_COLOR_SPACE_CONVERSION_TYPE_YUV_TO_RGB,
    // ITU-R BT.601 matrix, full range
    VIDEO_COLOR_SPACE_CONVERSION_TYPE_YUV_TO_RGB_FULL_RANGE,
    VIDEO_COLOR_SPACE_CONVERSION_TYPE_YUV_UPSAMPLE,
    // ITU-R BT.709 matrix, limited range
    VIDEO_COLOR_SPACE_CONVERSION_TYPE_YUV_TO_RGB_BT709,
    // ITU-R BT.709 matrix, full range
    VIDEO_COLOR_SPACE_CONVERSION_TYPE_YUV_TO_RGB_BT709_FULL_RANGE,
};

/**
 * @brief An NV12 frame to convert, and where to: its planes are found by the caller (on the host).
 *
 * The luma plane has a byte per pixel, and the chroma plane the interleaved Cb and Cr of 2x2
 * pixels, ceil(height / 2) rows of ceil(width / 2) pairs. Both planes have rows `pitch` bytes apart.
 */
template <typename Out>
struct NV12Frame {
  Out *out;               ///< height x width x 3 values, with rows `out_pitch` values apart
  const uint8_t *luma;    ///< the top-left pixel of the luma plane
  const uint8_t *chroma;  ///< the top-left pixel of the chroma plane
  int pitch;              ///< the distance between the rows of both planes, in bytes
};

/**
 * @brief Converts `height` x `width` pixels of each of `frames`.
 *
 * The frames are converted with as few kernel launches as possible (one for up to 32 frames), so
 * that the launches of a frame each do not cost more than the conversion itself, for small frames.
 * The outputs of the frames must not overlap.
 */
DLL_PUBLIC void ConvertVideoColorSpace(span<const NV12Frame<uint8_t>> frames, int out_pitch,
                                       int height, int width,
                                       VideoColorSpaceConversionType conversion_type,
                                       bool normalized_range, cudaStream_t stream);

DLL_PUBLIC void ConvertVideoColorSpace(span<const NV12Frame<float>> frames, int out_pitch,
                                       int height, int width,
                                       VideoColorSpaceConversionType conversion_type,
                                       bool normalized_range, cudaStream_t stream);

/**
 * Converts `height` x `width` pixels of an NV12 surface, from its top-left corner. The chroma plane
 * starts after the `surface_height` rows of luma, rounded up to even; 0 means `height`.
 */
DLL_PUBLIC void ConvertVideoColorSpace(uint8_t *out, int out_pitch, const uint8_t* yuv, int yuv_pitch, int height, int width,
                                       VideoColorSpaceConversionType conversion_type,
                                       bool normalized_range, cudaStream_t stream,
                                       int surface_height = 0);

DLL_PUBLIC void ConvertVideoColorSpace(float *out, int out_pitch, const uint8_t* yuv, int yuv_pitch, int height, int width,
                                       VideoColorSpaceConversionType conversion_type,
                                       bool normalized_range, cudaStream_t stream,
                                       int surface_height = 0);

}  // namespace dali

#endif  // DALI_OPERATORS_VIDEO_COLOR_SPACE_H_
