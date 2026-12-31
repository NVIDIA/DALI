// Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include <dirent.h>
#include <errno.h>
#include <fitsio.h>
#include <cstdlib>
#include <memory>
#include <string>
#include <stdexcept>

#include "dali/core/common.h"
#include "dali/core/format.h"
#include "dali/operators/reader/loader/fits_loader_gpu.h"
#include "dali/operators/reader/loader/utils.h"
#include "dali/pipeline/data/types.h"
#include "dali/util/file.h"
#include "dali/util/fits.h"

namespace dali {

namespace {

/** @brief Returns the ZCMPTYPE name of a cfitsio compression type code. */
std::string CompressionTypeName(int compress_type) {
  switch (compress_type) {
    case RICE_1:
      return "RICE_1";
    case GZIP_1:
      return "GZIP_1";
    case GZIP_2:
      return "GZIP_2";
    case PLIO_1:
      return "PLIO_1";
    case HCOMPRESS_1:
      return "HCOMPRESS_1";
    case BZIP2_1:
      return "BZIP2_1";
    case NOCOMPRESS:
      return "NOCOMPRESS";
    default:
      return make_string("unknown (", compress_type, ")");
  }
}

}  // namespace

void FitsLoaderGPU::ReadDataFromHDU(const fits::FitsHandle& current_file,
                                    const fits::HeaderData& header, FitsFileWrapperGPU& target,
                                    size_t output_idx) {
  int status = 0, anynul = 0, nulval = 0;
  Index nelem = header.size();

  if (header.compressed) {
    fitsfile *fptr = current_file;
    if (fptr->Fptr->compress_type != RICE_1)
      throw std::invalid_argument(make_string(
          "GPU FITS reader supports only RICE_1 compression, got ZCMPTYPE = ",
          CompressionTypeName(fptr->Fptr->compress_type), " in ", target.filename,
          ". Use device=\"cpu\" to read this file."));
    int64_t elem_size = header.type_info->size();
    // Quantized floating-point images (negative ZBITPIX) and integer images whose BSCALE/BZERO
    // make the output type wider or floating-point are valid but not decoded on the GPU.
    if (header.zbitpix <= 0 || header.zbitpix != 8 * elem_size)
      throw std::invalid_argument(make_string(
          "GPU FITS reader supports only unscaled integer RICE_1 images, got ZBITPIX = ",
          header.zbitpix, " with ", header.type(), " output in ", target.filename,
          ". Use device=\"cpu\" to read this file."));
    if ((header.bytepix != 1 && header.bytepix != 2 && header.bytepix != 4) ||
        header.bytepix != elem_size || header.zbitpix != 8 * header.bytepix)
      throw std::invalid_argument(make_string(
          "Invalid FITS Rice BYTEPIX in ", target.filename, ": got BYTEPIX = ",
          header.bytepix, ", expected it to match the output element size (", elem_size,
          " bytes) and ZBITPIX / 8 (ZBITPIX = ", header.zbitpix, ")."));
    if (header.blocksize <= 0)
      throw std::invalid_argument(make_string("FITS Rice BLOCKSIZE in ", target.filename,
                                              " must be positive, got ", header.blocksize, "."));
    vector<uint8_t> raw_data;
    dali::TensorShape<-1> shape;

    fits::ExtractUndecodedData(current_file, raw_data, target.tile_offset[output_idx],
                               target.tile_size[output_idx], header.rows, &status);

    // The kernel places tile t at t * maxtilelen in the output tensor.
    if (header.maxtilelen <= 0)
      throw std::invalid_argument(make_string("Invalid FITS Rice tile length in ",
                                              target.filename, ": got ", header.maxtilelen,
                                              ", expected a positive value."));
    for (int64_t tile = 0; tile < header.rows; ++tile) {
      auto tile_size = target.tile_size[output_idx][tile];
      if (tile_size <= 0 || tile_size > header.maxtilelen || tile_size > nelem ||
          tile > (nelem - tile_size) / header.maxtilelen)
        throw std::invalid_argument(make_string(
            "FITS Rice tile exceeds the output image bounds in ", target.filename,
            ": tile ", tile, " has ", tile_size, " pixels at offset ", tile * header.maxtilelen,
            ", while the image has ", nelem, " pixels and the maximum tile length is ",
            header.maxtilelen, "."));
    }

    shape.shape.push_back(raw_data.size());
    target.data[output_idx].Resize(shape, DALI_UINT8);
    memcpy(static_cast<uint8_t*>(target.data[output_idx].raw_mutable_data()), raw_data.data(),
           raw_data.size());
  } else {
    target.data[output_idx].Resize(header.shape, header.type());

    // copy the image to host memory
    FITS_CALL(fits_read_img(current_file, header.datatype_code, 1, nelem, &nulval,
                                  static_cast<uint8_t*>(target.data[output_idx].raw_mutable_data()),
                                  &anynul, &status));
  }
}

void FitsLoaderGPU::ResizeTarget(FitsFileWrapperGPU& target, size_t new_size) {
  target.data.resize(new_size);
  target.header.resize(new_size);
  target.tile_offset.resize(new_size);
  target.tile_size.resize(new_size);
}

}  // namespace dali
