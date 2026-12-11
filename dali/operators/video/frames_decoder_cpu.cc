// Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "dali/operators/video/frames_decoder_cpu.h"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "dali/core/error_handling.h"
#include "dali/core/util.h"
#include "dali/operators/video/video_utils.h"

namespace dali {

FramesDecoderCpu::FramesDecoderCpu(const std::string &filename, DALIImageType image_type)
    : FramesDecoderBase(filename, image_type) {
  is_valid_ = is_valid_ && SelectVideoStream();
}

FramesDecoderCpu::FramesDecoderCpu(const char *memory_file, size_t memory_file_size, std::string_view source_info, DALIImageType image_type)
  : FramesDecoderBase(memory_file, memory_file_size, source_info, image_type) {
  is_valid_ = is_valid_ && SelectVideoStream();
}

FramesDecoderCpu::FramesDecoderCpu(std::unique_ptr<InputStream> stream,
                                   std::string_view source_info, DALIImageType image_type)
  : FramesDecoderBase(std::move(stream), source_info, image_type) {
  is_valid_ = is_valid_ && SelectVideoStream();
}

void FramesDecoderCpu::CopyFrame(uint8_t *dst, const uint8_t *src) {
  std::memcpy(dst, src, FrameSize());
}

void FramesDecoderCpu::Flush() {
  LOG_LINE << "FramesDecoderCpu::Flush" << std::endl;
  avcodec_flush_buffers(codec_ctx_);
  if (flush_state_) {
    LOG_LINE << "Flushing frames" << std::endl;
    while (ReadFlushFrame(nullptr)) {}
    flush_state_ = false;
  }
  // the frames decoded before do not belong to the position that the decoding goes on from
  if (last_frame_)
    av_frame_unref(last_frame_);
}

bool FramesDecoderCpu::ReadNextFrame(uint8_t *data) {
  LOG_LINE << "FramesDecoderCpu::ReadNextFrame: next_frame_idx_=" << next_frame_idx_ << std::endl;
  if (next_frame_idx_ == 0) {
    // call NumFrames() to populate the index before any frames are read
    NumFrames();
  }
  // No more frames in the file
  if (next_frame_idx_ == -1) {
    return false;
  }

  if (!flush_state_) {
    if (ReadRegularFrame(data)) {
      return true;
    }
  }
  if (ReadFlushFrame(data)) {
    return true;
  }
  return RepeatLastFrame(data);
}

void FramesDecoderCpu::KeepAsLastFrame() {
  av_frame_unref(last_frame_);
  int ret = av_frame_ref(last_frame_, frame_);
  DALI_ENFORCE(ret >= 0, make_string("Could not reference the decoded frame: ",
                                     av_error_string(ret)));
}

bool FramesDecoderCpu::RepeatLastFrame(uint8_t *data) {
  // libavcodec is drained, but the frame count (without an index, the one from the container
  // header) has more frames: the frames past the last picture (e.g. a truncated file, or a
  // trailing not-coded VOP) repeat the last decoded one
  if (!last_frame_->buf[0]) {
    next_frame_idx_ = -1;
    return false;
  }
  av_frame_unref(frame_);
  int ret = av_frame_ref(frame_, last_frame_);
  DALI_ENFORCE(ret >= 0, make_string("Could not reference the last decoded frame: ",
                                     av_error_string(ret)));
  LOG_LINE << (data ? "Read" : "Skip") << " frame (repeat of the last decoded one), index "
           << next_frame_idx_ << std::endl;
  if (data) {
    CopyToOutput(data);
  }
  ++next_frame_idx_;
  if (next_frame_idx_ >= NumFrames()) {
    next_frame_idx_ = -1;
  }
  return true;
}


void PlanarToInterleaved(uint8_t *output, const uint8_t *input, int64_t height, int64_t width,
                         int64_t row_stride) {
  const int64_t plane_stride = height * row_stride;
  for (int64_t y = 0; y < height; y++) {
    const uint8_t *p0 = input + y * row_stride;
    const uint8_t *p1 = p0 + plane_stride;
    const uint8_t *p2 = p1 + plane_stride;
    uint8_t *dst = output + y * width * 3;
    for (int64_t x = 0; x < width; x++) {
      dst[3 * x + 0] = p0[x];
      dst[3 * x + 1] = p1[x];
      dst[3 * x + 2] = p2[x];
    }
  }
}

void FramesDecoderCpu::CopyToOutput(uint8_t *data) {
  // The output buffer and conversion context use the dimensions from the container.
  // Decoded frames must agree with them before we convert or write any pixels.
  if (frame_->width != Width() || frame_->height != Height()) {
    throw std::runtime_error(
        make_string("Decoded frame dimensions (", frame_->width, "x", frame_->height,
                    ") do not match the video dimensions (", Width(), "x", Height(),
                    ") in ", Filename(), "."));
  }
  uint8_t *sws_output_data = data;
  AVPixelFormat sws_output_format = AV_PIX_FMT_RGB24;
  int row_stride = Width() * Channels();
  int64_t plane_stride = 0;
  if (image_type_ == DALI_YCbCr) {
    sws_output_format = AV_PIX_FMT_YUV444P;
    row_stride = align_up(Width(), 32);
    plane_stride = static_cast<int64_t>(row_stride) * Height();
  }
  if (image_type_ == DALI_YCbCr || Width() % 32) {
    // in some cases, when Width() % 32, sws_scale go past the provided memory for
    // conversion output, so we need the memory allocated with extra padding
    auto extra_padding = 32;
    auto buffer_size = image_type_ == DALI_YCbCr ? plane_stride * Channels() : FrameSize();
    tmp_buffer_.resize(buffer_size + extra_padding);
    sws_output_data = tmp_buffer_.data();
  }
  if (!sws_ctx_) {
    sws_ctx_ = std::unique_ptr<SwsContext, decltype(&sws_freeContext)>(
      sws_getContext(
        Width(),
        Height(),
        codec_ctx_->pix_fmt,
        Width(),
        Height(),
        sws_output_format,
        SWS_BILINEAR|SWS_FULL_CHR_H_INT|SWS_ACCURATE_RND,
        nullptr,
        nullptr,
        nullptr),
      sws_freeContext);
    DALI_ENFORCE(sws_ctx_, "Could not create sw context");
  }
  bool src_full_range = frame_->color_range == AVCOL_RANGE_JPEG ||
                        (frame_->color_range == AVCOL_RANGE_UNSPECIFIED &&
                         codec_params_->color_range == AVCOL_RANGE_JPEG);
  // The matrix that the stream says it uses (BT.709 for most HD video); otherwise, BT.601.
  // It matters only when converting to RGB: YCbCr output is a copy of the decoded planes, which
  // must not be converted to another matrix (the destination one is BT.601).
  AVColorSpace src_colorspace = frame_->colorspace != AVCOL_SPC_UNSPECIFIED
                                    ? frame_->colorspace
                                    : codec_params_->color_space;
  int sws_colorspace = (image_type_ == DALI_RGB && src_colorspace == AVCOL_SPC_BT709)
                           ? SWS_CS_ITU709
                           : SWS_CS_DEFAULT;
  // RGB output is conventionally full-range (0-255). YCbCr output keeps the source's range
  // (limited/"TV" sources stay limited, full-range sources stay full), like the GPU backend,
  // which only upsamples chroma for YCbCr (YUV_UPSAMPLE), and the legacy reader. Forcing either
  // range here would systematically shift YCbCr values relative to both (DALI-4916).
  bool dst_full_range = image_type_ == DALI_YCbCr ? src_full_range : true;
  if (sws_src_full_range_ != src_full_range || sws_src_colorspace_ != sws_colorspace) {
    int ret = sws_setColorspaceDetails(
      sws_ctx_.get(),
      sws_getCoefficients(sws_colorspace),
      src_full_range,
      sws_getCoefficients(SWS_CS_DEFAULT),
      dst_full_range,
      0,
      1 << 16,
      1 << 16);
    DALI_ENFORCE(ret >= 0,
                 make_string("Could not set color space conversion details: ",
                             av_error_string(ret)));
    sws_src_full_range_ = src_full_range;
    sws_src_colorspace_ = sws_colorspace;
  }

  uint8_t *dest[4] = {sws_output_data, nullptr, nullptr, nullptr};
  int dest_linesize[4] = {row_stride, 0, 0, 0};
  if (image_type_ == DALI_YCbCr) {
    // YUV444P writes three separately padded planes before interleaving them.
    dest[1] = sws_output_data + plane_stride;
    dest[2] = sws_output_data + 2 * plane_stride;
    dest_linesize[1] = dest_linesize[2] = row_stride;
  }

  LOG_LINE << "Converting frame data to format " << (sws_output_format == AV_PIX_FMT_RGB24 ? "RGB" : "YUV") << std::endl;
  int ret = sws_scale(
    sws_ctx_.get(),
    frame_->data,
    frame_->linesize,
    0,
    frame_->height,
    dest,
    dest_linesize);

  DALI_ENFORCE(ret >= 0,
               make_string("Could not convert frame data: ", av_error_string(ret)));

  if (image_type_ == DALI_YCbCr) {
    LOG_LINE << "Converting planar YUV to interleaved" << std::endl;
    PlanarToInterleaved(data, sws_output_data, Height(), Width(), row_stride);
  } else if (Width() % 32) {
    std::copy(sws_output_data, sws_output_data + FrameSize(), data);
  }
}

bool FramesDecoderCpu::ReadRegularFrame(uint8_t *data) {
  int ret = -1;
  bool copy_to_output = data != nullptr;
  while (true) {
    ret = av_read_frame(ctx_, packet_);
    auto packet = AVPacketScope(packet_, av_packet_unref);
    if (ret != 0) {
      break;  // End of file
    }

    if (packet->stream_index != stream_id_) {
      continue;
    }
    ret = avcodec_send_packet(codec_ctx_, packet.get());
    DALI_ENFORCE(ret >= 0,
                 make_string("Failed to send packet to decoder: ", av_error_string(ret)));
    decoded_pictures_++;

    ret = avcodec_receive_frame(codec_ctx_, frame_);
    if (ret == AVERROR(EAGAIN)) {
      continue;
    }

    if (ret == AVERROR_EOF) {
      break;
    }
    DALI_ENFORCE(ret >= 0,
                 make_string("Failed to receive frame from decoder: ", av_error_string(ret)));
    KeepAsLastFrame();

    LOG_LINE << (copy_to_output ? "Read" : "Skip") << " frame (ReadRegularFrame), index "
             << next_frame_idx_ << ", timestamp " << std::setw(5) << frame_->pts
             << std::endl;
    if (copy_to_output) {
      CopyToOutput(data);
    }
    ++next_frame_idx_;
    if (next_frame_idx_ >= NumFrames()) {
      next_frame_idx_ = -1;
      LOG_LINE << "Next frame index out of bounds (regular), setting to -1" << std::endl;
    }
    return true;
  }

  ret = avcodec_send_packet(codec_ctx_, nullptr);
  // the decoder has already drained — no more packets to send
  DALI_ENFORCE(ret >= 0 || ret == AVERROR_EOF,
               make_string("avcodec_send_packet failed: ", av_error_string(ret)));
  flush_state_ = true;

  return false;
}

bool FramesDecoderCpu::ReadFlushFrame(uint8_t *data) {
  bool copy_to_output = data != nullptr;
  if (avcodec_receive_frame(codec_ctx_, frame_) < 0) {
    // The caller decides what the frames that the decoder did not return are (see RepeatLastFrame)
    flush_state_ = false;
    return false;
  }
  KeepAsLastFrame();

  if (copy_to_output) {
    CopyToOutput(data);
  }

  LOG_LINE << (copy_to_output ? "Read" : "Skip") << "frame (ReadFlushFrame), index "
           << next_frame_idx_ << " timestamp " << std::setw(5) << frame_->pts
           << ", copy_to_output=" << copy_to_output << std::endl;
  ++next_frame_idx_;

  // TODO(awolant): Figure out how to handle this during index building
  // Or when NumFrames in unavailable
  if (next_frame_idx_ >= NumFrames()) {
    next_frame_idx_ = -1;
    LOG_LINE << "Next frame index out of bounds, setting to -1" << std::endl;
  }

  return true;
}

void FramesDecoderCpu::Reset() {
  LOG_LINE << "Resetting decoder" << std::endl;
  FramesDecoderBase::Reset();
  flush_state_ = false;
}

namespace {

constexpr std::array<AVCodecID, 3> kCpuCodecs = {
  AVCodecID::AV_CODEC_ID_VP8,
  AVCodecID::AV_CODEC_ID_VP9,
  AVCodecID::AV_CODEC_ID_MJPEG,
  // Those are not supported by our compiled version of libavcodec,
  // AVCodecID::AV_CODEC_ID_AV1,
  // AVCodecID::AV_CODEC_ID_MPEG4,
  // AVCodecID::AV_CODEC_ID_H264,
  // AVCodecID::AV_CODEC_ID_HEVC,
};

}  // namespace

bool FramesDecoderCpu::IsCodecSupported(AVCodecID codec_id, bool warn) {
  if (std::find(kCpuCodecs.begin(), kCpuCodecs.end(), codec_id) == kCpuCodecs.end()) {
    if (warn)
      DALI_WARN(make_string("Codec ", codec_id, " (", avcodec_get_name(codec_id),
                            ") is not supported by the CPU variant of this operator."));
    return false;
  }

  return avcodec_find_decoder(codec_id) != nullptr;
}

std::vector<AVCodecID> FramesDecoderCpu::SupportedCodecs() {
  std::vector<AVCodecID> supported;
  for (AVCodecID codec_id : kCpuCodecs) {
    if (IsCodecSupported(codec_id, false))
      supported.push_back(codec_id);
  }
  return supported;
}

bool FramesDecoderCpu::SelectVideoStream(int stream_id) {
  if (!FramesDecoderBase::SelectVideoStream(stream_id)) {
    return false;
  }

  assert(stream_id_ >= 0 && stream_id_ < static_cast<int>(ctx_->nb_streams));
  assert(codec_params_);
  if (!IsCodecSupported(codec_params_->codec_id)) {
    LOG_LINE << "Codec " << avcodec_get_name(codec_params_->codec_id)
             << " (codec_id=" << codec_params_->codec_id << ") cannot be decoded" << std::endl;
    return false;
  }
  codec_ = avcodec_find_decoder(codec_params_->codec_id);

  codec_ctx_.reset(avcodec_alloc_context3(codec_));
  DALI_ENFORCE(codec_ctx_, "Could not alloc av codec context");

  int ret = avcodec_parameters_to_context(codec_ctx_, codec_params_);
  DALI_ENFORCE(ret >= 0, make_string("Could not fill the codec based on parameters: ",
                                     av_error_string(ret)));

  ret = avcodec_open2(codec_ctx_, codec_, nullptr);
  if (ret != 0) {
    DALI_WARN(make_string("Could not initialize codec context: ", av_error_string(ret)));
    return false;
  }

  frame_.reset(av_frame_alloc());
  last_frame_.reset(av_frame_alloc());
  if (!frame_ || !last_frame_) {
    DALI_WARN("Could not allocate the av frame");
    return false;
  }

  return true;
}

}  // namespace dali
