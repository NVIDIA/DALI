// Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

#include "dali/operators/video/frames_decoder_base.h"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#include "dali/core/error_handling.h"
#include "dali/core/small_vector.h"
#include "dali/operators/video/video_utils.h"
#include "dali/util/file.h"
#include "dali/util/uri.h"

namespace dali {

namespace {

// FFmpeg's log level is a plain global (av_log_set_level only stores it). It is set once, while the
// library is loaded and before any decoder exists, rather than by every decoder: decoders are
// created on several threads
const bool av_log_level_set = [] {
  av_log_set_level(AV_LOG_ERROR);
  return true;
}();

}  // namespace

int MemoryVideoFile::Read(unsigned char *buffer, int buffer_size) {
  if (position_ >= size_) {
    return AVERROR_EOF;
  }

  const int to_read = std::min<int64_t>(size_ - position_, buffer_size);
  std::copy(data_ + position_, data_ + position_ + to_read, buffer);
  position_ += to_read;
  return to_read;
}

/**
 * @brief Method for seeking the memory video. It sets position according to provided arguments.
 *
 * @param new_position Requested new_position.
 * @param mode Chosen method of seeking. This argument changes how new_position is interpreted and
 * how seeking is performed.
 * @return int64_t actual new position in the file.
 */
int64_t MemoryVideoFile::Seek(int64_t new_position, int mode) {
  switch (mode) {
    case SEEK_SET:
      position_ = new_position;
      break;
    case AVSEEK_SIZE:
      return size_;

    default:
      DALI_FAIL(make_string(
          "Unsupported seeking method in FramesDecoderBase from memory file. Seeking method: ",
          mode));
  }

  return position_;
}

namespace detail {

int read_memory_video_file(void *data_ptr, uint8_t *av_io_buffer, int av_io_buffer_size) {
  MemoryVideoFile *memory_video_file = static_cast<MemoryVideoFile *>(data_ptr);
  return memory_video_file->Read(av_io_buffer, av_io_buffer_size);
}

int64_t seek_memory_video_file(void *data_ptr, int64_t new_position, int origin) {
  MemoryVideoFile *memory_video_file = static_cast<MemoryVideoFile *>(data_ptr);
  return memory_video_file->Seek(new_position, origin);
}

// The callbacks below are called from libavformat (C code) - exceptions must not escape them.

int read_input_stream(void *data_ptr, uint8_t *av_io_buffer, int av_io_buffer_size) {
  InputStream *stream = static_cast<InputStream *>(data_ptr);
  try {
    // Some streams (e.g. S3) fail when asked to read past the end, so we check it here.
    ssize_t left = stream->SSize() - stream->TellRead();
    if (left <= 0)
      return AVERROR_EOF;
    size_t n = stream->Read(av_io_buffer, std::min<ssize_t>(left, av_io_buffer_size));
    if (n == 0) {
      // Reported as the end of the file, this would silently truncate the video.
      DALI_WARN("Error while reading video data: the stream ended before its reported size.");
      return AVERROR(EIO);
    }
    return static_cast<int>(n);
  } catch (const std::exception &e) {
    DALI_WARN(make_string("Error while reading video data: ", e.what()));
    return AVERROR(EIO);
  }
}

int64_t seek_input_stream(void *data_ptr, int64_t new_position, int origin) {
  InputStream *stream = static_cast<InputStream *>(data_ptr);
  try {
    origin &= ~AVSEEK_FORCE;
    switch (origin) {
      case AVSEEK_SIZE:
        return stream->Size();
      case SEEK_SET:
      case SEEK_CUR:
      case SEEK_END:
        stream->SeekRead(new_position, origin);
        return stream->TellRead();
      default:
        return AVERROR(EINVAL);
    }
  } catch (const std::out_of_range &) {
    return AVERROR(EINVAL);
  } catch (const std::exception &e) {
    DALI_WARN(make_string("Error while seeking in video data: ", e.what()));
    return AVERROR(EIO);
  }
}

}  // namespace detail

namespace {

/**
 * @brief Checks whether the path should be opened with FileStream::Open instead of libavformat.
 *
 * libavformat is built only with the "file" protocol, so any other scheme (e.g. s3://, gs://)
 * is handled by DALI's FileStream.
 */
bool IsRemotePath(const std::string &path) {
  auto uri = URI::Parse(path, URI::ParseOpts::AllowNonEscaped);
  return uri.valid() && uri.scheme() != "file";
}

void ValidateImageType(DALIImageType image_type) {
  DALI_ENFORCE(image_type == DALI_YCbCr || image_type == DALI_RGB,
               make_string("Unsupported `image_type`: ", to_string(image_type),
                           ". Supported values are DALI_RGB and DALI_YCbCr."));
}

}  // namespace

int FramesDecoderBase::OpenFile(const std::string& filename) {
  LOG_LINE << "Opening file " << filename << std::endl;
  ctx_.reset(avformat_alloc_context());
  DALI_ENFORCE(ctx_, "Could not alloc avformat context");

  int ret = avformat_open_input(&ctx_, filename.c_str(), nullptr, nullptr);
  if (ret < 0) {
    ctx_.reset();
  }
  return ret;
}

int FramesDecoderBase::OpenMemoryFile(MemoryVideoFile &memory_video_file) {
  LOG_LINE << "Opening memory file" << std::endl;
  static constexpr int DEFAULT_AV_BUFFER_SIZE = (1 << 15);
  return OpenCustomIO(&memory_video_file,
                      detail::read_memory_video_file,
                      detail::seek_memory_video_file,
                      DEFAULT_AV_BUFFER_SIZE);
}

int FramesDecoderBase::OpenInputStream(InputStream &stream) {
  LOG_LINE << "Opening input stream" << std::endl;
  // libavformat assumes that the stream starts at the current position
  stream.SeekRead(0, SEEK_SET);
  // Each read may result in a separate request to a remote storage, so we use a larger buffer.
  static constexpr int INPUT_STREAM_AV_BUFFER_SIZE = (1 << 20);
  return OpenCustomIO(&stream,
                      detail::read_input_stream,
                      detail::seek_input_stream,
                      INPUT_STREAM_AV_BUFFER_SIZE);
}

int FramesDecoderBase::OpenCustomIO(void *opaque,
                                    int (*read_packet)(void *opaque, uint8_t *buf, int buf_size),
                                    int64_t (*seek)(void *opaque, int64_t offset, int whence),
                                    int buffer_size) {
  ctx_.reset(avformat_alloc_context());
  DALI_ENFORCE(ctx_, "Could not alloc avformat context");

  uint8_t* buffer = static_cast<uint8_t*>(av_malloc(buffer_size));
  DALI_ENFORCE(buffer, "Could not alloc avio context buffer");

  auto avio_ctx = avio_alloc_context(
    buffer,
    buffer_size,
    0,
    opaque,
    read_packet,
    nullptr,
    seek);

  if (!avio_ctx) {
    av_freep(&buffer);
    DALI_FAIL("Could not alloc avio context");
  }

  ctx_->pb = avio_ctx;

  int ret = avformat_open_input(&ctx_, "", nullptr, nullptr);
  if (ret < 0) {
    DestroyAvObject(&avio_ctx);
    ctx_.reset();
  }
  return ret;
}

int64_t FramesDecoderBase::NumFrames() {
  if (num_frames_ >= 0) {
    return num_frames_;
  }

  if (ctx_->streams[stream_id_]->nb_frames > 0) {
    num_frames_ = ctx_->streams[stream_id_]->nb_frames;
    return num_frames_;
  }

  ParseNumFrames();
  return num_frames_;
}

std::string FramesDecoderBase::GetAllStreamInfo() const {
  std::stringstream ss;
  ss << "Number of streams: " << ctx_->nb_streams << std::endl;
  for (size_t i = 0; i < ctx_->nb_streams; ++i) {
    ss << "Stream " << i << ": " << ctx_->streams[i]->codecpar->codec_type << std::endl;
    ss << "  Codec ID: " << ctx_->streams[i]->codecpar->codec_id << " ("
       << avcodec_get_name(ctx_->streams[i]->codecpar->codec_id) << ")" << std::endl;
    ss << "  Codec Type: " << ctx_->streams[i]->codecpar->codec_type << std::endl;
    ss << "  Format: " << ctx_->streams[i]->codecpar->format << std::endl;
    ss << "  Width: " << ctx_->streams[i]->codecpar->width << std::endl;
    ss << "  Height: " << ctx_->streams[i]->codecpar->height << std::endl;
    ss << "  Sample Rate: " << ctx_->streams[i]->codecpar->sample_rate << std::endl;
    ss << "  Bit Rate: " << ctx_->streams[i]->codecpar->bit_rate << std::endl;
  }
  return ss.str();
}

bool FramesDecoderBase::SelectVideoStream(int stream_id) {
  // The packets of MPEG program streams do not have the timestamps that the index and the seeks
  // need (they are only stamped on some of them, and a seek does not land on keyframes), so the
  // files are rejected with a message that says why, rather than as having no video stream.
  if (ctx_->iformat && std::strcmp(ctx_->iformat->name, "mpeg") == 0) {
    DALI_WARN(make_string(
        Filename(), ": MPEG-PS (MPEG program stream, .mpg, .vob) is not supported: many of its "
        "packets have no timestamp, and seeks do not land on keyframes. Remux it, for example to "
        "MP4 or MKV: `ffmpeg -i in.mpg -c copy out.mp4`."));
    return false;
  }
  if (stream_id < 0) {
    LOG_LINE << "Finding video stream" << std::endl;
    stream_id = av_find_best_stream(ctx_, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream_id == AVERROR_STREAM_NOT_FOUND) {
      DALI_WARN(make_string("Could not find a valid video stream in a file in ", Filename()));
      return false;
    }
  }
  if (stream_id < 0 || stream_id >= static_cast<int>(ctx_->nb_streams)) {
    LOG_LINE << "Invalid stream id: " << stream_id << std::endl;
    return false;
  }
  stream_id_ = stream_id;
  codec_params_ = ctx_->streams[stream_id_]->codecpar;
  LOG_LINE << "Selecting stream " << stream_id_
           << " (codec_id=" << codec_params_->codec_id
           << ", codec_type=" << codec_params_->codec_type
           << ", format=" << codec_params_->format
           << ", width=" << codec_params_->width
           << ", height=" << codec_params_->height
           << ", sample_rate=" << codec_params_->sample_rate
           << ", bit_rate=" << codec_params_->bit_rate << ")" << std::endl;

  assert(codec_params_->codec_type != AVMEDIA_TYPE_NB);
  switch (codec_params_->codec_type) {
    case AVMEDIA_TYPE_UNKNOWN:  // if unknown, we can't determine if it's a video stream
    case AVMEDIA_TYPE_VIDEO:
      break;
    case AVMEDIA_TYPE_AUDIO:  // fall through
    case AVMEDIA_TYPE_DATA:   // fall through
    case AVMEDIA_TYPE_SUBTITLE:  // fall through
    case AVMEDIA_TYPE_ATTACHMENT:  // fall through
    default:
      LOG_LINE << "Stream " << stream_id << " is not a video stream" << std::endl;
      codec_params_ = nullptr;
      stream_id_ = -1;
      return false;
  }
  LOG_LINE << "Selected stream " << stream_id << " with codec "
           << avcodec_get_name(codec_params_->codec_id) << " ("
           << codec_params_->codec_id << ")" << std::endl;
  if (!CheckDimensions())
    return false;

  next_frame_idx_ = 0;
  can_seek_ = true;
  return true;
}

bool FramesDecoderBase::CheckDimensions() {
  if (Height() == 0 || Width() == 0) {
    if (avformat_find_stream_info(ctx_, nullptr) < 0) {
      DALI_WARN(make_string("Could not find stream information in ", Filename()));
      return false;
    }
    if (Height() == 0 || Width() == 0) {
      DALI_WARN("Couldn't load video size info.");
      return false;
    }
  }
  return true;
}

FramesDecoderBase::FramesDecoderBase(const std::string &filename, DALIImageType image_type) {
  filename_ = filename;
  ValidateImageType(image_type);
  image_type_ = image_type;
  int ret = -1;
  if (IsRemotePath(filename)) {
    input_stream_ = FileStream::Open(filename);
    ret = OpenInputStream(*input_stream_);
  } else {
    ret = OpenFile(filename);
  }
  if (ret < 0) {
    DALI_WARN(make_string("Failed to open video file \"", Filename(), "\", due to ",
                          av_error_string(ret)));
    return;
  }

  packet_.reset(av_packet_alloc());
  DALI_ENFORCE(packet_, "Could not allocate av packet");

  is_valid_ = true;
  can_seek_ = true;
  next_frame_idx_ = 0;
}

FramesDecoderBase::FramesDecoderBase(const char *memory_file, size_t memory_file_size, std::string_view source_info, DALIImageType image_type) {
  filename_ = source_info;
  ValidateImageType(image_type);
  image_type_ = image_type;
  memory_video_file_ = std::make_unique<MemoryVideoFile>(memory_file, memory_file_size);
  int ret = OpenMemoryFile(*memory_video_file_);
  if (ret < 0) {
    DALI_WARN(make_string("Failed to open video file from memory buffer due to: ",
                          av_error_string(ret)));
    return;
  }

  packet_.reset(av_packet_alloc());
  DALI_ENFORCE(packet_, "Could not allocate av packet");

  is_valid_ = true;
  can_seek_ = true;
  next_frame_idx_ = 0;
}

FramesDecoderBase::FramesDecoderBase(std::unique_ptr<InputStream> stream,
                                     std::string_view source_info, DALIImageType image_type) {
  filename_ = source_info;
  DALI_ENFORCE(stream, "The `stream` argument must not be null.");
  ValidateImageType(image_type);
  image_type_ = image_type;
  input_stream_ = std::move(stream);
  int ret = OpenInputStream(*input_stream_);
  if (ret < 0) {
    DALI_WARN(make_string("Failed to open video file \"", Filename(), "\" due to: ",
                          av_error_string(ret), "."));
    return;
  }

  packet_.reset(av_packet_alloc());
  DALI_ENFORCE(packet_, "Could not allocate an AVPacket.");

  is_valid_ = true;
  can_seek_ = true;
  next_frame_idx_ = 0;
}

int FramesDecoderBase::ReadFrameError(int ret) const {
  if (ret != AVERROR_EOF)
    return ret;
  // A failed read also sets the end-of-file flag of the I/O context, and some demuxers check
  // only that flag - the error is still recorded in the context, though.
  if (ctx_->pb && ctx_->pb->error < 0)
    return ctx_->pb->error;
  return 0;
}

FramesIndexer::FramesIndexer(const std::string &filename, DALIImageType image_type)
    : FramesDecoderBase(filename, image_type) {
  is_valid_ = is_valid_ && SelectVideoStream();
}

bool FramesIndexer::ReadNextFrame(uint8_t *data) {
  throw std::logic_error("FramesIndexer does not decode the frames of a video.");
}

void FramesIndexer::CopyFrame(uint8_t *dst, const uint8_t *src) {
  throw std::logic_error("FramesIndexer does not decode the frames of a video.");
}

void FramesDecoderBase::ParseNumFrames() {
  num_frames_ = 0;
  while (true) {
    int ret = av_read_frame(ctx_, packet_);
    auto packet = AVPacketScope(packet_, av_packet_unref);
    if (ret != 0) {
      if (int err = ReadFrameError(ret)) {
        num_frames_ = -1;
        DALI_FAIL(make_string("Failed to read video file \"", Filename(),
                              "\" while counting its frames: ", av_error_string(err), "."));
      }
      break;  // End of file
    }

    if (packet->stream_index != stream_id_) {
      continue;
    }
    ++num_frames_;
  }
  Reset();
}

namespace detail {

/**
 * @brief The size of the length that precedes each NAL (Network Abstraction Layer) unit in the
 * packets of an H.264 or HEVC stream, or 0 if start codes precede them.
 *
 * MP4 and Matroska store the NAL units after their length, whose size the avcC/hvcC extradata
 * gives. MPEG-TS and raw streams store them in the Annex B format, after a start code (00 00 01, or
 * 00 00 00 01), and their extradata, if any, starts with one. This is how FFmpeg's
 * h264_mp4toannexb and hevc_mp4toannexb tell them apart.
 *
 * Extradata that starts with no start code but is shorter than the minimum avcC/hvcC header (7
 * bytes for H.264, 23 for HEVC) is malformed. The packets still come from a container that stores
 * lengths, so they are taken to have the usual 4-byte lengths.
 */
int NalLengthSize(const AVCodecParameters &par) {
  const uint8_t *extradata = par.extradata;
  int size = extradata ? par.extradata_size : 0;
  if (size <= 0)
    return 0;  // the parameter sets are in the stream, after start codes
  bool annex_b = (size >= 3 && extradata[0] == 0 && extradata[1] == 0 && extradata[2] == 1) ||
                 (size >= 4 && extradata[0] == 0 && extradata[1] == 0 && extradata[2] == 0 &&
                  extradata[3] == 1);
  if (annex_b)
    return 0;
  if (par.codec_id == AV_CODEC_ID_H264 && size >= 7)
    return (extradata[4] & 3) + 1;  // avcC: lengthSizeMinusOne
  if (par.codec_id == AV_CODEC_ID_HEVC && size >= 23)
    return (extradata[21] & 3) + 1;  // hvcC: lengthSizeMinusOne
  // Too short for avcC/hvcC
  return 4;
}

/**
 * @brief Whether a NAL unit, by its header (first byte), has a picture that decoding can start
 * from: an IDR picture in H.264, an IRAP picture (IDR, CRA or BLA) in HEVC.
 */
bool IsKeyframeNal(AVCodecID codec_id, uint8_t header) {
  if (codec_id == AV_CODEC_ID_H264)
    return (header & 0x1F) == 5;
  int type = (header >> 1) & 0x3F;
  return type >= 16 && type <= 21;
}

/**
 * @brief Whether a packet of an H.264 or HEVC stream has a NAL unit that decoding can start from
 * (IsKeyframeNal).
 *
 * @param length_size The size of the length before each NAL unit, or 0 for start codes (see
 *        NalLengthSize)
 * @param nal_type If there is one, set to the type of the first such NAL unit (in H.264 5, an IDR
 *        picture; in HEVC 16 to 21, an IRAP picture, 20 is IDR_N_LP)
 */
bool HasKeyframeNal(const AVPacket &packet, AVCodecID codec_id, int length_size, int *nal_type) {
  auto type_of = [&](uint8_t header) {
    return codec_id == AV_CODEC_ID_H264 ? (header & 0x1F) : ((header >> 1) & 0x3F);
  };
  const uint8_t *end = packet.data + packet.size;
  if (length_size == 0) {
    // A start code does not occur inside a NAL unit (emulation prevention)
    for (const uint8_t *p = packet.data; end - p > 3; p++) {
      if (p[0] == 0 && p[1] == 0 && p[2] == 1) {
        if (IsKeyframeNal(codec_id, p[3])) {
          *nal_type = type_of(p[3]);
          return true;
        }
        p += 2;
      }
    }
    return false;
  }
  const uint8_t *nal = packet.data;
  while (end - nal > length_size) {
    uint32_t nal_size = 0;
    for (int i = 0; i < length_size; i++)
      nal_size = nal_size << 8 | nal[i];
    nal += length_size;
    if (nal_size > static_cast<size_t>(end - nal))
      break;
    if (nal_size > 0 && IsKeyframeNal(codec_id, nal[0])) {
      *nal_type = type_of(nal[0]);
      return true;
    }
    nal += nal_size;
  }
  return false;
}

namespace {

/**
 * @brief Calls `fn(nal, size)` for each NAL unit of an H.264 or HEVC packet, until it returns
 * false.
 *
 * @param length_size The size of the length before each NAL unit, or 0 for start codes (see
 *        NalLengthSize)
 */
template <typename Fn>
void ForEachNal(const AVPacket &packet, int length_size, Fn &&fn) {
  const uint8_t *end = packet.data + packet.size;
  if (length_size == 0) {
    // A start code does not occur inside a NAL unit (emulation prevention)
    const uint8_t *nal = nullptr;
    for (const uint8_t *p = packet.data; end - p >= 3; p++) {
      if (p[0] == 0 && p[1] == 0 && p[2] == 1) {
        if (nal && !fn(nal, static_cast<int>(p - nal)))
          return;
        nal = p + 3;
        p += 2;
      }
    }
    if (nal && end > nal)
      fn(nal, static_cast<int>(end - nal));
    return;
  }
  const uint8_t *nal = packet.data;
  while (end - nal > length_size) {
    uint32_t nal_size = 0;
    for (int i = 0; i < length_size; i++)
      nal_size = nal_size << 8 | nal[i];
    nal += length_size;
    if (nal_size > static_cast<size_t>(end - nal))
      return;
    if (nal_size > 0 && !fn(nal, static_cast<int>(nal_size)))
      return;
    nal += nal_size;
  }
}

// Reads the payload of a NAL unit (its RBSP: without the emulation prevention bytes), most
// significant bit first; zeros past the end
class RbspReader {
 public:
  RbspReader(const uint8_t *data, int size) : data_(data), size_(size) {}

  unsigned Byte() {
    unsigned value = 0;
    for (int i = 0; i < 8; i++)
      value = value << 1 | Bit();
    return value;
  }

  unsigned Bit() {
    if (bit_ == 0) {
      // 00 00 03: the 03 is an emulation prevention byte
      if (pos_ < size_ && data_[pos_] == 3 && zeros_ >= 2) {
        pos_++;
        zeros_ = 0;
      }
      cur_ = pos_ < size_ ? data_[pos_] : 0;
      zeros_ = cur_ == 0 ? zeros_ + 1 : 0;
      pos_++;
    }
    unsigned bit = (cur_ >> (7 - bit_)) & 1;
    bit_ = (bit_ + 1) & 7;
    return bit;
  }

  // Exp-Golomb code, ue(v); past the end if it does not fit 32 bits (e.g. zeros)
  unsigned Ue() {
    int zeros = 0;
    while (!Bit() && zeros < 32)
      zeros++;
    if (zeros >= 32) {
      pos_ = size_ + 1;
      return 0;
    }
    unsigned value = 0;
    for (int i = 0; i < zeros; i++)
      value = value << 1 | Bit();
    return (1u << zeros) - 1 + value;
  }

  // u(n), n <= 32
  unsigned Bits(int n) {
    unsigned value = 0;
    for (int i = 0; i < n; i++)
      value = value << 1 | Bit();
    return value;
  }

  // Signed Exp-Golomb code, se(v)
  int Se() {
    unsigned k = Ue();
    return k & 1 ? static_cast<int>((k + 1) / 2) : -static_cast<int>(k / 2);
  }

  bool IsWithinBounds() const { return pos_ <= size_; }

 private:
  const uint8_t *data_;
  int size_;
  int pos_ = 0;
  int bit_ = 0;
  int zeros_ = 0;
  unsigned cur_ = 0;
};

// The recovery_frame_cnt of the recovery point SEI message of an H.264 SEI NAL unit (without its
// header); -1 without one
int RecoveryPointSei(const uint8_t *payload, int size) {
  constexpr unsigned kRecoveryPoint = 6;
  RbspReader r(payload, size);
  while (r.IsWithinBounds()) {
    unsigned type = 0, byte;
    while ((byte = r.Byte()) == 0xFF && r.IsWithinBounds())
      type += byte;
    type += byte;
    unsigned message_size = 0;
    while ((byte = r.Byte()) == 0xFF && r.IsWithinBounds())
      message_size += byte;
    message_size += byte;
    if (!r.IsWithinBounds())
      return -1;
    if (type == kRecoveryPoint) {
      RbspReader message = r;
      unsigned recovery_frame_cnt = message.Ue();
      // at most MaxFrameNum - 1 (65535)
      return message.IsWithinBounds() && recovery_frame_cnt < 65536 ?
             static_cast<int>(recovery_frame_cnt) : -1;
    }
    for (unsigned i = 0; i < message_size && r.IsWithinBounds(); i++)
      r.Byte();
    // rbsp_trailing_bits (or zeros past the end) next: no more messages
    RbspReader next = r;
    if (next.Byte() == 0x80 || !next.IsWithinBounds())
      return -1;
  }
  return -1;
}

// Skips a scaling_list() of an SPS or PPS
void SkipScalingList(RbspReader &r, int size) {
  int last = 8, next = 8;
  for (int j = 0; j < size; j++) {
    if (next != 0) {
      next = (last + r.Se() + 256) % 256;
      if (!r.IsWithinBounds())
        return;
    }
    last = next == 0 ? last : next;
  }
}

}  // namespace

void H264ParameterSets::Read(const uint8_t *nal, int size) {
  if (size < 2)
    return;
  int type = nal[0] & 0x1F;
  RbspReader r(nal + 1, size - 1);
  if (type == 7) {  // SPS
    Sps sps;
    unsigned profile_idc = r.Bits(8);
    r.Bits(16);  // constraint flags, level_idc
    unsigned id = r.Ue();
    switch (profile_idc) {
      case 100: case 110: case 122: case 244: case 44: case 83: case 86: case 118: case 128:
      case 138: case 139: case 134: case 135: {
        unsigned chroma_format_idc = r.Ue();
        if (chroma_format_idc == 3)
          sps.separate_colour_plane = r.Bit();
        r.Ue();   // bit_depth_luma_minus8
        r.Ue();   // bit_depth_chroma_minus8
        r.Bit();  // qpprime_y_zero_transform_bypass_flag
        if (r.Bit()) {  // seq_scaling_matrix_present_flag
          for (int i = 0; i < (chroma_format_idc != 3 ? 8 : 12); i++) {
            if (r.Bit())
              SkipScalingList(r, i < 6 ? 16 : 64);
          }
        }
        break;
      }
      default:
        break;
    }
    unsigned log2_max_frame_num = r.Ue() + 4;
    unsigned poc_type = r.Ue();
    unsigned log2_max_poc_lsb = 0;
    if (poc_type == 0) {
      log2_max_poc_lsb = r.Ue() + 4;
    } else if (poc_type == 1) {
      r.Bit();  // delta_pic_order_always_zero_flag
      r.Se();   // offset_for_non_ref_pic
      r.Se();   // offset_for_top_to_bottom_field
      unsigned cycle = r.Ue();
      for (unsigned i = 0; i < cycle && i < 256 && r.IsWithinBounds(); i++)
        r.Se();
    }
    r.Ue();   // max_num_ref_frames
    r.Bit();  // gaps_in_frame_num_value_allowed_flag
    r.Ue();   // pic_width_in_mbs_minus1
    r.Ue();   // pic_height_in_map_units_minus1
    sps.frame_mbs_only = r.Bit();
    if (!r.IsWithinBounds() || id > 31 || log2_max_frame_num > 16 || poc_type > 2 ||
        log2_max_poc_lsb > 16)
      return;
    sps.log2_max_frame_num = log2_max_frame_num;
    sps.poc_type = poc_type;
    sps.log2_max_poc_lsb = log2_max_poc_lsb;
    sps_[id] = sps;
  } else if (type == 8) {  // PPS
    unsigned id = r.Ue();
    unsigned sps_id = r.Ue();
    if (r.IsWithinBounds() && id < 256 && sps_id < 32)
      pps_[id] = sps_id;
  }
}

void H264ParameterSets::ReadExtradata(const AVCodecParameters &par) {
  std::vector<uint8_t> annex_b;
  const uint8_t *data = par.extradata;
  int size = par.extradata ? par.extradata_size : 0;
  if (NalLengthSize(par) != 0) {
    annex_b = ExtradataParameterSets(par);
    data = annex_b.data();
    size = annex_b.size();
  }
  AVPacket packet = {};
  packet.data = const_cast<uint8_t *>(data);  // only read
  packet.size = size;
  ForEachNal(packet, 0, [&](const uint8_t *nal, int nal_size) {
    Read(nal, nal_size);
    return true;
  });
}

const H264ParameterSets::Sps *H264ParameterSets::SpsOfPps(unsigned pps_id) const {
  auto pps = pps_.find(pps_id);
  if (pps == pps_.end())
    return nullptr;
  auto sps = sps_.find(pps->second);
  return sps != sps_.end() ? &sps->second : nullptr;
}

int RecoveryFrameNum(const PacketPicture &picture, bool &valid_recovery_point) {
  if (picture.recovery_frame_cnt < 0 || picture.frame_num < 0)
    return -1;
  // as h264_field_start in libavcodec/h264_slice.c
  if (picture.frame_num != picture.recovery_frame_cnt || !picture.intra)
    valid_recovery_point = true;
  if (!valid_recovery_point)
    return picture.frame_num;
  return (picture.frame_num + picture.recovery_frame_cnt) % picture.max_frame_num;
}

PacketPicture ReadPacketPicture(const AVPacket &packet, AVCodecID codec_id, int length_size,
                                H264ParameterSets *parameter_sets) {
  PacketPicture picture;
  if (codec_id == AV_CODEC_ID_HEVC) {
    ForEachNal(packet, length_size, [&](const uint8_t *nal, int size) {
      int type = (nal[0] >> 1) & 0x3F;
      if (type < 32) {  // a slice (VCL NAL unit)
        picture.nal_type = type;
        return false;
      }
      return true;
    });
    return picture;
  }
  assert(codec_id == AV_CODEC_ID_H264);
  bool all_intra = true;
  ForEachNal(packet, length_size, [&](const uint8_t *nal, int size) {
    int type = nal[0] & 0x1F;
    if (type == 6) {  // SEI
      if (picture.recovery_frame_cnt < 0)
        picture.recovery_frame_cnt = RecoveryPointSei(nal + 1, size - 1);
    } else if ((type == 7 || type == 8) && parameter_sets) {
      parameter_sets->Read(nal, size);
    } else if (type >= 1 && type <= 5) {  // a slice, or a partition of one
      bool first = picture.nal_type < 0;
      if (first) {
        picture.nal_type = type;
        picture.nal_ref_idc = (nal[0] >> 5) & 3;
      }
      bool intra = false;
      if (type == 1 || type == 5) {
        RbspReader r(nal + 1, size - 1);
        r.Ue();  // first_mb_in_slice
        unsigned slice_type = r.Ue() % 5;
        intra = r.IsWithinBounds() && (slice_type == 2 || slice_type == 4);  // I, SI
        unsigned pps_id = r.Ue();
        const H264ParameterSets::Sps *sps =
            first && parameter_sets && r.IsWithinBounds() ? parameter_sets->SpsOfPps(pps_id)
                                                          : nullptr;
        if (sps) {
          if (sps->separate_colour_plane)
            r.Bits(2);  // colour_plane_id
          int frame_num = r.Bits(sps->log2_max_frame_num);
          bool field = !sps->frame_mbs_only && r.Bit();  // field_pic_flag
          if (field)
            r.Bit();  // bottom_field_flag
          if (type == 5)
            r.Ue();  // idr_pic_id
          int poc_lsb = sps->poc_type == 0 ? r.Bits(sps->log2_max_poc_lsb) : -1;
          if (r.IsWithinBounds()) {
            picture.frame_num = frame_num;
            picture.max_frame_num = 1 << sps->log2_max_frame_num;
            if (poc_lsb >= 0 && !field) {
              picture.poc_lsb = poc_lsb;
              picture.max_poc_lsb = 1 << sps->log2_max_poc_lsb;
            }
          }
        }
      }
      all_intra = all_intra && intra;
    }
    return true;
  });
  picture.intra = picture.nal_type >= 0 && all_intra;
  return picture;
}

bool DecodingStart(const PacketPicture &picture, AVCodecID codec_id, bool intra_start) {
  if (codec_id == AV_CODEC_ID_HEVC)
    return picture.nal_type >= 16 && picture.nal_type <= 21;  // IRAP
  return picture.nal_type == 5 || (picture.nal_type >= 0 && picture.recovery_frame_cnt >= 0) ||
         (intra_start && picture.intra);
}

std::vector<uint8_t> ExtradataParameterSets(const AVCodecParameters &par) {
  std::vector<uint8_t> out;
  const uint8_t *data = par.extradata;
  int size = data ? par.extradata_size : 0;
  if (NalLengthSize(par) == 0)
    return out;  // not avcC/hvcC
  int pos;
  // Appends `count` NAL units, each after its 16-bit length, if `wanted`
  auto append = [&](int count, bool wanted) {
    for (int i = 0; i < count; i++) {
      if (pos + 2 > size)
        return false;
      int length = data[pos] << 8 | data[pos + 1];
      pos += 2;
      if (pos + length > size)
        return false;
      if (wanted && length > 0) {
        static const uint8_t start_code[] = {0, 0, 0, 1};
        out.insert(out.end(), std::begin(start_code), std::end(start_code));
        out.insert(out.end(), data + pos, data + pos + length);
      }
      pos += length;
    }
    return true;
  };
  if (par.codec_id == AV_CODEC_ID_H264 && size >= 7) {
    pos = 6;  // after numOfSequenceParameterSets
    if (append(data[5] & 0x1F, true) && pos < size) {
      int pps = data[pos++];  // numOfPictureParameterSets
      append(pps, true);
    }
  } else if (par.codec_id == AV_CODEC_ID_HEVC && size >= 23) {
    int arrays = data[22];  // numOfArrays
    pos = 23;
    for (int a = 0; a < arrays && pos + 3 <= size; a++) {
      int type = data[pos] & 0x3F;
      int count = data[pos + 1] << 8 | data[pos + 2];
      pos += 3;
      if (!append(count, type >= 32 && type <= 34))  // VPS, SPS, PPS
        break;
    }
  }
  return out;
}

std::vector<uint8_t> ParameterSets(const AVPacket &packet, AVCodecID codec_id, int length_size) {
  std::vector<uint8_t> out;
  ForEachNal(packet, length_size, [&](const uint8_t *nal, int size) {
    bool parameter_set;
    if (codec_id == AV_CODEC_ID_HEVC) {
      int type = (nal[0] >> 1) & 0x3F;
      parameter_set = type >= 32 && type <= 34;  // VPS, SPS, PPS
    } else {
      int type = nal[0] & 0x1F;
      parameter_set = type == 7 || type == 8;  // SPS, PPS
    }
    if (parameter_set) {
      // without trailing zero bytes (e.g. the first one of a 4-byte start code after it): a
      // parameter set ends with its RBSP stop bit
      while (size > 0 && nal[size - 1] == 0)
        size--;
      static const uint8_t start_code[] = {0, 0, 0, 1};
      out.insert(out.end(), std::begin(start_code), std::end(start_code));
      out.insert(out.end(), nal, nal + size);
    }
    return true;
  });
  return out;
}

/**
 * @brief Whether av_seek_frame takes a presentation timestamp (pts) for this demuxer, rather than a
 * decoding timestamp (dts).
 *
 * The MP4 demuxer (and the others with AVFMT_SEEK_TO_PTS) and the Matroska one search the keyframes
 * by pts. The others search by dts: the MPEG-TS and MPEG-PS demuxers bisect the file on the dts of
 * any packet, so that a seek to a keyframe's pts lands after the keyframe when its dts is lower
 * (B-frames), and the AVI and FLV demuxers search an index of dts.
 */
bool SeeksByPts(const AVInputFormat &format) {
  return (format.flags & AVFMT_SEEK_TO_PTS) || std::strcmp(format.name, "matroska,webm") == 0;
}

}  // namespace detail

namespace {

/**
 * @brief Identifies a packet of the stream when it is read again (e.g. after a seek): by its
 * position in the file or, if unknown, by its timestamp.
 *
 * The kind of the value (true: position) is part of the key, so that a timestamp never matches
 * the position of another packet.
 */
using PacketKeyType = std::pair<bool, int64_t>;

inline PacketKeyType PacketKey(const AVPacket &packet) {
  if (packet.pos >= 0)
    return {true, packet.pos};
  return {false, packet.dts != AV_NOPTS_VALUE ? packet.dts : packet.pts};
}

constexpr int kMpeg4IVop = 0;
constexpr int kMpeg4BVop = 2;

// Reads the bits of an MPEG-4 Part 2 header, most significant first; zeros past the end
class Mpeg4BitReader {
 public:
  Mpeg4BitReader(const uint8_t *data, int size) : data_(data), bits_(int64_t{size} * 8) {}

  unsigned Get(int n) {
    unsigned value = 0;
    for (int i = 0; i < n; i++, pos_++) {
      unsigned bit = pos_ < bits_ ? (data_[pos_ >> 3] >> (7 - (pos_ & 7))) & 1 : 0;
      value = (value << 1) | bit;
    }
    return value;
  }

  void Skip(int n) { pos_ += n; }

  // Whether no bit was read past the end
  bool IsWithinBounds() const { return pos_ <= bits_; }

 private:
  const uint8_t *data_;
  int64_t bits_;
  int64_t pos_ = 0;
};

// The start codes of MPEG-4 Part 2: 00 00 01 and the code
inline bool IsMpeg4StartCode(const uint8_t *p) {
  return p[0] == 0 && p[1] == 0 && p[2] == 1;
}

/**
 * @brief Reads the length of vop_time_increment from a video object layer header (ISO/IEC
 * 14496-2, 6.2.3), which starts after its start code. Returns -1 if the header is cut short.
 */
int Mpeg4TimeIncrementBits(Mpeg4BitReader r) {
  r.Skip(1 + 8);  // random_accessible_vol, video_object_type_indication
  int verid = 1;
  if (r.Get(1)) {  // is_object_layer_identifier
    verid = r.Get(4);
    r.Skip(3);  // video_object_layer_priority
  }
  if (r.Get(4) == 0xF)  // aspect_ratio_info: extended PAR
    r.Skip(8 + 8);
  if (r.Get(1)) {  // vol_control_parameters
    r.Skip(2 + 1);  // chroma_format, low_delay
    if (r.Get(1))   // vbv_parameters: bit rate, buffer size and occupancy, with their markers
      r.Skip(15 + 1 + 15 + 1 + 15 + 1 + 3 + 11 + 1 + 15 + 1);
  }
  int shape = r.Get(2);
  if (shape == 3 && verid != 1)  // grayscale
    r.Skip(4);  // video_object_layer_shape_extension
  r.Skip(1);  // marker_bit
  unsigned resolution = r.Get(16);  // vop_time_increment_resolution
  if (!r.IsWithinBounds() || resolution == 0)
    return -1;
  int bits = 1;  // as many as resolution - 1 takes, and at least 1
  while ((1u << bits) < resolution)
    bits++;
  return bits;
}

struct Mpeg4Vop {
  int type;    // vop_coding_type: I, P, B or S
  bool coded;  // vop_coded: a not-coded VOP repeats the previous one (e.g. a DivX placeholder)
};

/**
 * @brief The VOPs of an MPEG-4 Part 2 packet, in order: two for a DivX packed packet (a P- or
 * I-VOP and the B-VOP shown before it).
 *
 * A video object layer header in the packet sets `time_increment_bits`, which is needed to read
 * vop_coded. While it is unknown (-1), the VOPs are taken as coded.
 */
SmallVector<Mpeg4Vop, 2> Mpeg4Vops(const uint8_t *data, int size, int &time_increment_bits) {
  SmallVector<Mpeg4Vop, 2> vops;
  for (int i = 0; i + 4 < size; i++) {
    if (!IsMpeg4StartCode(data + i))
      continue;
    uint8_t code = data[i + 3];
    Mpeg4BitReader r(data + i + 4, size - i - 4);
    if ((code & 0xF0) == 0x20) {  // video_object_layer_start_code
      int bits = Mpeg4TimeIncrementBits(r);
      if (bits > 0)
        time_increment_bits = bits;
    } else if (code == 0xB6) {  // vop_start_code
      Mpeg4Vop vop = {static_cast<int>(r.Get(2)), true};
      if (time_increment_bits > 0) {
        while (r.Get(1) && r.IsWithinBounds()) {}  // modulo_time_base
        r.Skip(1 + time_increment_bits + 1);  // marker_bit, vop_time_increment, marker_bit
        unsigned coded = r.Get(1);
        vop.coded = coded || !r.IsWithinBounds();  // cut short: taken as coded
      }
      vops.push_back(vop);
    }
    i += 3;
  }
  return vops;
}

// A packet where a seek can land: a key packet, or the first packet of the stream
struct SyncPacket {
  PacketKeyType key;
  int decode_idx;  // its position in decoding order
};

/**
 * @brief Records IndexEntry::seek_decode_idx for the frames that SeekFrame seeks to.
 *
 * A seek to the keyframe's seek timestamp (FrameIndex::SeekTimestamp) lands on the keyframe itself,
 * or at the start of the stream for a target that is not a keyframe (frame 0 before the first
 * keyframe). With hidden packets (e.g. an edit list), the demuxer is asked instead, as its rule is
 * not exposed: mov, for one, can land a whole GOP or a hidden lead-in before the keyframe.
 * All-intra streams are not asked: a seek lands on the keyframe there, and asking would read the
 * whole file again.
 *
 * Leaves the demuxer at an arbitrary position: the caller resets it.
 */
void RecordSeekLandings(AVFormatContext *ctx, int stream_id, AVPacket *packet_buf,
                        FrameIndex &index, bool has_hidden_packets,
                        std::vector<SyncPacket> sync_packets) {
  bool all_keyframes = std::all_of(index.index.begin(), index.index.end(),
                                   [](const IndexEntry &e) { return e.is_keyframe; });
  bool ask_demuxer = has_hidden_packets && !all_keyframes;
  // Sorted by key, keeping the decoding order of packets with the same key: the first one wins
  if (ask_demuxer)
    std::stable_sort(sync_packets.begin(), sync_packets.end(),
                     [](const SyncPacket &a, const SyncPacket &b) { return a.key < b.key; });
  int prev_target = -1;
  for (size_t i = 0; i < index.size(); i++) {
    int target = index[i].last_keyframe_id;
    if (target == prev_target)
      continue;  // last_keyframe_id does not decrease
    prev_target = target;
    auto &entry = index[target];
    entry.seek_decode_idx = entry.is_keyframe ? entry.decode_idx : 0;
    if (!ask_demuxer)
      continue;
    if (av_seek_frame(ctx, stream_id, index.SeekTimestamp(target), AVSEEK_FLAG_BACKWARD) < 0) {
      LOG_LINE << "Not seekable: seeks are assumed to land on their keyframes" << std::endl;
      ask_demuxer = false;
      continue;
    }
    int ret;
    while ((ret = av_read_frame(ctx, packet_buf)) == 0) {
      auto packet = AVPacketScope(packet_buf, av_packet_unref);
      if (packet->stream_index != stream_id)
        continue;
      auto key = PacketKey(*packet);
      auto landing = std::lower_bound(
          sync_packets.begin(), sync_packets.end(), key,
          [](const SyncPacket &s, const PacketKeyType &k) { return s.key < k; });
      if (landing != sync_packets.end() && landing->key == key)
        entry.seek_decode_idx = landing->decode_idx;
      else
        LOG_LINE << "A seek to frame " << target << " landed on an unknown packet: assumed to "
                 << "land on decoding position " << entry.seek_decode_idx << std::endl;
      break;
    }
    if (ret != 0)
      LOG_LINE << "No packet read after a seek to frame " << target << ": "
               << av_error_string(ret) << std::endl;
  }
}

}  // namespace

void FramesDecoderBase::BuildIndex() {
  if (HasIndex()) {
    return;
  }

  // Initialize frame index
  index_.index.clear();
  index_.end_pts = AV_NOPTS_VALUE;
  index_.filename = Filename();
  index_.timebase = ctx_->streams[stream_id_]->time_base;
  index_.decode_order_timestamps = HasDecodeOrderTimestamps();
  index_.may_have_frames_without_pictures = false;
  index_.first_decode_idx = 0;
  index_.intra_start = false;

  // Track the position of the last keyframe seen
  int last_keyframe = -1;
  int frame_count = 0;
  num_frames_ = 0;
  int decode_idx = 0;  // packets of the stream so far, in decoding order
  // Where a seek can land, in decoding order (see RecordSeekLandings)
  std::vector<SyncPacket> sync_packets;
  // Packets decoded but not shown (e.g. hidden by an edit list): marked as discarded by the
  // demuxer, or with negative timestamps
  bool has_hidden_packets = false;
  const AVCodecParameters &codecpar = *ctx_->streams[stream_id_]->codecpar;
  int nal_length_size = detail::NalLengthSize(codecpar);
  bool seeks_by_pts = detail::SeeksByPts(*ctx_->iformat);
  // MPEG-4 Part 2 with timestamps in decoding order (AVI): the VOPs tell where a seek can start,
  // and the B-VOPs right after an I-VOP in decoding order, which are shown before it: its leading
  // pictures
  bool read_vops = index_.decode_order_timestamps && codecpar.codec_id == AV_CODEC_ID_MPEG4;
  int time_increment_bits = -1;  // from the video object layer header, to read the VOP headers
  int leading_of = -1;  // the keyframe whose leading B-VOPs the next packets may hold
  if (read_vops)
    Mpeg4Vops(codecpar.extradata, codecpar.extradata_size, time_increment_bits);
  // H.264 and HEVC: only the frames that a decoder starting at the beginning of the stream outputs
  // are indexed. The packets before the first picture that decoding can start from (see
  // detail::DecodingStart) refer to pictures that are not in the stream (e.g. a capture that starts
  // in the middle of a GOP), and so do that picture's leading pictures (shown before it, decoded
  // after it) other than the RADL pictures of HEVC. libavcodec does not output them, and NVDEC
  // does not output the RASL pictures. Like hidden packets, they keep their place in the decoding
  // order (IndexEntry::decode_idx): the decoder skips the lead-in (FrameIndex::first_decode_idx)
  // and decodes the leading pictures without showing them.
  AVCodecID codec_id = codecpar.codec_id;
  bool find_start = codec_id == AV_CODEC_ID_H264 || codec_id == AV_CODEC_ID_HEVC;
  bool started = !find_start;
  // The packets until a picture that decoding can start from. If there is none, an H.264 stream
  // starts at its first intra picture, and one without that is indexed whole, as decoding may still
  // output its pictures (see detail::DecodingStart).
  struct HeldPacket {
    IndexEntry entry;
    int64_t duration;
    bool has_picture;
    int poc_lsb, max_poc_lsb;  // see detail::PacketPicture
  };
  std::vector<HeldPacket> lead_in;
  int first_intra = -1;  // the first intra picture of the lead-in
  int64_t start_pts = AV_NOPTS_VALUE;
  // HEVC: the RASL pictures of a CRA or BLA picture that decoding starts from, before the next IRAP
  // picture, refer to the pictures before it
  bool skip_rasl = false;
  // H.264: the frame_num of the recovery point of a start picture with a recovery point SEI
  // message (see detail::RecoveryFrameNum), until it is reached; -1 otherwise. The frames before
  // it are not output: those decoded before it are held until then, and those shown before it
  // are left out.
  int recovery_frame = -1;
  bool valid_recovery_point = false;
  std::vector<HeldPacket> before_recovery;
  detail::H264ParameterSets h264_parameter_sets;
  if (codec_id == AV_CODEC_ID_H264)
    h264_parameter_sets.ReadExtradata(codecpar);
  // H.264: the pictures after the picture that the frames are shown from (the start, or its
  // recovery point), if it is not an IDR picture (e.g. the I-picture of an open GOP with a
  // recovery point SEI), and shown before it refer to the pictures before the start. With
  // timestamps, until the next picture that decoding can start from (after which they may wrap
  // around); in decoding order (AVI), by pic_order_cnt_lsb, until the first picture after it in
  // display order.
  bool skip_shown_before_start = false;
  int start_poc_lsb = -1, max_poc_lsb = -1;
  bool poc_order = index_.decode_order_timestamps;
  // The frames are shown from this picture on (see skip_shown_before_start)
  auto show_from = [&](int64_t pts, const detail::PacketPicture &picture) {
    start_pts = pts;
    if (picture.nal_type == 5)
      return;
    if (!poc_order) {
      skip_shown_before_start = true;
    } else if (picture.poc_lsb >= 0) {
      start_poc_lsb = picture.poc_lsb;
      max_poc_lsb = picture.max_poc_lsb;
    }
  };

  // Adds a frame to the index, and the end of its packet to the stream end (FrameIndex::end_pts)
  auto add_frame = [&](const IndexEntry &frame, int64_t duration) {
    if (duration > 0)
      index_.end_pts = std::max<int64_t>(index_.end_pts, frame.pts + duration);
    index_.index.push_back(frame);
    ++num_frames_;
  };
  // Adds a held H.264 packet (the keyframes are found after the sort)
  auto add_held = [&](const HeldPacket &p) {
    if (p.entry.pts < 0) {
      has_hidden_packets = true;
      return;
    }
    add_frame(p.entry, p.duration);
    if (!p.has_picture)
      index_.may_have_frames_without_pictures = true;
  };

  while (true) {
    // Read the next frame from the video
    int ret = av_read_frame(ctx_, packet_);
    auto packet = AVPacketScope(packet_, av_packet_unref);
    if (ret != 0) {
      if (int err = ReadFrameError(ret)) {
        // Only the whole file makes a valid index - a partial one would drop the remaining frames.
        index_.index.clear();
        num_frames_ = -1;
        DALI_FAIL(make_string("Failed to read video file \"", Filename(),
                              "\" while building its frame index: ", av_error_string(err), "."));
      }
      LOG_LINE << "End of file reached after " << frame_count << " frames" << std::endl;
      break;  // Just break when we hit EOF instead of trying to seek back
    }

    frame_count++;

    // Skip packets from other streams (e.g. audio)
    if (packet->stream_index != stream_id_) {
      continue;
    }

    SmallVector<Mpeg4Vop, 2> vops;
    if (read_vops)
      vops = Mpeg4Vops(packet->data, packet->size, time_increment_bits);

    IndexEntry entry;
    entry.is_keyframe = false;  // Default to false, set true only if confirmed
    // Counted before the negative timestamps are skipped: hidden packets are decoded too
    entry.decode_idx = decode_idx++;
    // The first packet too: a demuxer can fall back to the start of the stream
    if ((packet->flags & AV_PKT_FLAG_KEY) || entry.decode_idx == 0)
      sync_packets.push_back({PacketKey(*packet), entry.decode_idx});
    // An empty edit shifts the timeline, so hidden packets can have non-negative timestamps too
    if (packet->flags & AV_PKT_FLAG_DISCARD)
      has_hidden_packets = true;

    // Check if this packet contains a keyframe
    if (packet->flags & AV_PKT_FLAG_KEY) {
      LOG_LINE << "Found potential keyframe at frame " << index_.size() << std::endl;

      // In H.264 and HEVC, verify that the packet has a picture that decoding can start from
      auto codec_id = codecpar.codec_id;
      if (codec_id == AV_CODEC_ID_H264 || codec_id == AV_CODEC_ID_HEVC) {
        int nal_type = 0;
        entry.is_keyframe =
            detail::HasKeyframeNal(*packet, codec_id, nal_length_size, &nal_type);
        // No picture after an H.264 IDR picture or an HEVC IDR_N_LP picture is shown before it; the
        // other HEVC IRAP pictures may have leading pictures (RADL, RASL)
        if (entry.is_keyframe && (codec_id == AV_CODEC_ID_H264 || nal_type == 20))
          entry.leading_pictures = 0;
      } else if (read_vops) {
        // AVI key flags are not always on coded I-VOPs: e.g. a remux of a packed stream flags the
        // not-coded VOP (typed I) after a packed I+B packet. A seek must start at a coded I-VOP.
        entry.is_keyframe = !vops.empty() && vops[0].type == kMpeg4IVop && vops[0].coded;
      } else {
        // For other codecs, trust the AV_PKT_FLAG_KEY flag
        entry.is_keyframe = true;
      }
    }

    // Store presentation timestamp (pts) or decode timestamp (dts) if pts not available
    entry.pts = (packet->pts != AV_NOPTS_VALUE) ? packet->pts : packet->dts;
    if (entry.pts == AV_NOPTS_VALUE) {
      DALI_FAIL(make_string("Video file \"", Filename(), "\" has no valid timestamps"));
    }
    // What a seek to the frame takes (see FrameIndex::SeekTimestamp)
    entry.seek_timestamp = seeks_by_pts || packet->dts == AV_NOPTS_VALUE
                               ? entry.pts
                               : std::min(packet->dts, entry.pts);

    // Regular frame, not a flush frame
    entry.is_flush_frame = false;

    if (!started || skip_rasl || skip_shown_before_start || recovery_frame >= 0 ||
        start_poc_lsb >= 0) {
      auto picture = detail::ReadPacketPicture(
          *packet, codec_id, nal_length_size,
          codec_id == AV_CODEC_ID_H264 ? &h264_parameter_sets : nullptr);
      HeldPacket held = {entry, packet->duration, packet->size > 0, picture.poc_lsb,
                         picture.max_poc_lsb};
      // The next IDR picture or recovery point: the pictures after it do not refer to the pictures
      // before the start (and their timestamps may wrap around)
      if (started && skip_shown_before_start && detail::DecodingStart(picture, codec_id))
        skip_shown_before_start = false;
      if (!started) {
        if (!detail::DecodingStart(picture, codec_id)) {
          LOG_LINE << "Packet " << entry.decode_idx << " before the first picture that decoding "
                   << "can start from" << std::endl;
          held.entry.last_keyframe_id = -1;  // no keyframe before it: it is not one either
          if (picture.intra && first_intra < 0)
            first_intra = static_cast<int>(lead_in.size());
          lead_in.push_back(held);
          continue;
        }
        started = true;
        index_.first_decode_idx = entry.decode_idx;
        lead_in.clear();
        if (entry.decode_idx > 0)
          has_hidden_packets = true;  // the lead-in is not decoded, but a seek can land on it
        int type = picture.nal_type;
        skip_rasl = codec_id == AV_CODEC_ID_HEVC && (type <= 18 || type == 21);  // BLA or CRA
        if (codec_id == AV_CODEC_ID_H264)
          recovery_frame = detail::RecoveryFrameNum(picture, valid_recovery_point);
        if (recovery_frame < 0)
          show_from(entry.pts, picture);
      } else if (recovery_frame >= 0) {
        // Another recovery point, maybe an earlier one (as libavcodec takes it)
        if (picture.recovery_frame_cnt >= 0 && picture.frame_num >= 0) {
          int distance = (recovery_frame - picture.frame_num + picture.max_frame_num) %
                         picture.max_frame_num;
          int other = detail::RecoveryFrameNum(picture, valid_recovery_point);
          if (distance > picture.recovery_frame_cnt)
            recovery_frame = other;
        }
      } else if (start_poc_lsb >= 0) {
        // In display order, before the picture that the frames are shown from, or after it
        if (picture.poc_lsb >= 0 && picture.max_poc_lsb == max_poc_lsb) {
          int diff = detail::PocLsbDiff(picture.poc_lsb, start_poc_lsb, max_poc_lsb);
          if (diff < 0) {
            LOG_LINE << "Leading picture " << entry.decode_idx << " of the first picture, skipping"
                     << std::endl;
            has_hidden_packets = true;
            continue;
          }
          if (diff > 0)
            start_poc_lsb = -1;
        }
      } else if (!skip_rasl) {
        // H.264, the pictures shown before the start: below
      } else if (picture.nal_type >= 16 && picture.nal_type <= 21) {
        skip_rasl = false;  // the next IRAP picture
      } else if (picture.nal_type == 8 || picture.nal_type == 9) {
        LOG_LINE << "RASL picture " << entry.decode_idx << " of the first IRAP picture, skipping"
                 << std::endl;
        has_hidden_packets = true;
        continue;
      }
      if (recovery_frame >= 0) {
        // The recovery point: a reference picture with its frame_num, maybe the start itself
        if (picture.frame_num != recovery_frame || picture.nal_ref_idc <= 0) {
          LOG_LINE << "Packet " << entry.decode_idx << " before the recovery point" << std::endl;
          before_recovery.push_back(held);
          has_hidden_packets = true;
          continue;
        }
        recovery_frame = -1;
        show_from(entry.pts, picture);
        // Those decoded before it and shown after it (not with timestamps in decoding order)
        for (auto &p : before_recovery) {
          if (!poc_order && p.entry.pts >= start_pts)
            add_held(p);
        }
        before_recovery.clear();
      }
    }
    if (skip_shown_before_start && entry.pts < start_pts) {
      LOG_LINE << "Leading picture " << entry.decode_idx << " of the first picture, skipping"
               << std::endl;
      has_hidden_packets = true;
      continue;
    }

    if (entry.pts < 0) {
      LOG_LINE << "Negative timestamp: " << entry.pts << ", skipping" << std::endl;
      has_hidden_packets = true;
      continue;
    }

    // Update last keyframe position if this is a keyframe
    if (entry.is_keyframe) {
      last_keyframe = index_.size();
    }
    entry.last_keyframe_id = last_keyframe;

    add_frame(entry, packet->duration);

    bool has_picture = packet->size > 0;
    if (read_vops) {
      // Unknown without the size of vop_time_increment (no video object layer header yet)
      auto is_coded = [](const auto &vop) { return vop.coded; };
      has_picture = time_increment_bits > 0 && std::any_of(vops.begin(), vops.end(), is_coded);
    }
    if (!has_picture)
      index_.may_have_frames_without_pictures = true;

    if (read_vops) {
      size_t first = 0;
      if (entry.is_keyframe) {
        leading_of = static_cast<int>(index_.size()) - 1;
        index_[leading_of].leading_pictures = 0;
        first = 1;  // after the I-VOP: a DivX packed packet holds the B-VOP shown before it
      }
      for (size_t v = first; leading_of >= 0 && v < vops.size(); v++) {
        if (vops[v].type == kMpeg4BVop)
          index_[leading_of].leading_pictures++;
        else
          leading_of = -1;  // the next reference picture: shown after the keyframe
      }
    }
  }

  // No picture that decoding can start from (an H.264 stream without IDR pictures and recovery
  // points): it starts at its first intra picture, without the pictures shown before it, as after
  // a start at a recovery point. Without an intra picture, all the frames are indexed.
  if (!started && !lead_in.empty()) {
    size_t first = 0;
    if (first_intra >= 0) {
      first = first_intra;
      index_.intra_start = true;
      index_.first_decode_idx = lead_in[first].entry.decode_idx;
      start_pts = lead_in[first].entry.pts;
      if (first > 0)
        has_hidden_packets = true;
    }
    // in decoding order (AVI): the pictures shown before it, by pic_order_cnt_lsb (see
    // skip_shown_before_start)
    const HeldPacket *by_poc = first_intra >= 0 && poc_order && lead_in[first].poc_lsb >= 0
                                   ? &lead_in[first] : nullptr;
    for (size_t i = first; i < lead_in.size(); i++) {
      const auto &p = lead_in[i];
      bool leading = false;
      if (first_intra >= 0 && i > first) {
        if (!poc_order) {
          leading = p.entry.pts < start_pts;
        } else if (by_poc && p.poc_lsb >= 0 && p.max_poc_lsb == by_poc->max_poc_lsb) {
          int diff = detail::PocLsbDiff(p.poc_lsb, by_poc->poc_lsb, by_poc->max_poc_lsb);
          leading = diff < 0;
          if (diff > 0)
            by_poc = nullptr;
        }
      }
      if (leading) {
        has_hidden_packets = true;
        continue;
      }
      add_held(p);
    }
  }

  LOG_LINE << "Index building complete. Total frames: " << index_.size() << std::endl;

  // A decoder that starts at a keyframe drops the leading pictures that need the pictures before it
  for (const auto &entry : index_.index) {
    if (entry.is_keyframe && entry.leading_pictures != 0)
      index_.may_have_frames_without_pictures = true;
  }

  DALI_ENFORCE(index_.index.size() > 0,
               make_string("No valid frames found in video file \"", Filename(), "\""));

  // Mark last frame as flush frame
  index_.index.back().is_flush_frame = true;

  // Sort frames by presentation timestamp
  // This is needed because frames may be stored out of order in the container. Frames that share
  // a timestamp keep their decoding order, so that their order does not depend on the sort.
  std::sort(index_.index.begin(), index_.index.end(),
            [](const IndexEntry &a, const IndexEntry &b) {
              return a.pts != b.pts ? a.pts < b.pts : a.decode_idx < b.decode_idx;
            });

  // An MP4/MOV edit list can end the stream inside its last frame, before the end of the last
  // packet. The demuxer gives the edited end as the stream's duration (the edits from 0, empty
  // ones included), which then caps the end.
  const AVStream *stream = ctx_->streams[stream_id_];
  bool mov = ctx_->iformat && std::string_view(ctx_->iformat->name).find("mov") == 0;
  if (mov && index_.end_pts != AV_NOPTS_VALUE && stream->duration != AV_NOPTS_VALUE) {
    int64_t edited_end = stream->duration;
    if (edited_end > index_.index.back().pts && edited_end < index_.end_pts)
      index_.end_pts = edited_end;
  }

  // After sorting, we need to update last_keyframe_id references
  std::vector<int> keyframe_positions;
  for (size_t i = 0; i < index_.size(); i++) {
    if (index_[i].is_keyframe) {
      keyframe_positions.push_back(i);
    }
  }

  if (keyframe_positions.empty()) {
    keyframe_positions.push_back(0);
  }

  // Update last_keyframe_id for each frame after sorting
  for (size_t i = 0; i < index_.size(); i++) {
    // Find the last keyframe that comes before or at this frame
    auto it = std::upper_bound(keyframe_positions.begin(), keyframe_positions.end(), i);
    if (it == keyframe_positions.begin()) {
      index_[i].last_keyframe_id = 0;  // First keyframe
    } else {
      index_[i].last_keyframe_id = *(--it);
    }
  }

  // A seek to frame 0 when it is not a keyframe (before the first one) is to land at the start of
  // the stream: on the packet with the lowest timestamp that a seek takes (with B-frames, the
  // first packet's dts can be lower than frame 0's)
  if (!index_[0].is_keyframe) {
    for (auto &entry : index_.index)
      index_[0].seek_timestamp = std::min(index_[0].seek_timestamp, entry.seek_timestamp);
  }

  // For estimating the decoding work; the Reset below restores the demuxer
  RecordSeekLandings(ctx_, stream_id_, packet_, index_, has_hidden_packets,
                     std::move(sync_packets));

  // Detect if video has variable frame rate (VFR)
  DetectVariableFrameRate();
  Reset();
}

void FramesDecoderBase::DetectVariableFrameRate() {
  is_vfr_ = false;
  if (index_.size() > 3) {
    int64_t pts_step = index_[1].pts - index_[0].pts;
    for (size_t i = 2; i < index_.size(); i++) {
      if (index_[i].pts - index_[i-1].pts != pts_step) {
        is_vfr_ = true;
        break;
      }
    }
  }
}

bool FramesDecoderBase::AvSeekFrame(int64_t timestamp, int frame_id) {
  if (!can_seek_) {
    LOG_LINE << "Not seekable, returning directly" << std::endl;
    return false;
  }

  can_seek_ =
      av_seek_frame(ctx_, stream_id_, timestamp, AVSEEK_FLAG_BACKWARD) >= 0;
  if (!can_seek_)
    return false;

  LOG_LINE << "Seeked to frame " << frame_id << std::endl;
  Flush();

  next_frame_idx_ = frame_id;
  return true;
}

void FramesDecoderBase::Reset() {
  LOG_LINE << "Reset: Reopening stream." << std::endl;
  int stream_id = stream_id_;

  int ret = -1;
  if (memory_video_file_) {
    memory_video_file_->Seek(0, SEEK_SET);
    ret = OpenMemoryFile(*memory_video_file_);
    DALI_ENFORCE(ret >= 0,
                 make_string("Could not open video file from memory buffer due to: ",
                             av_error_string(ret)));
  } else if (input_stream_) {
    ret = OpenInputStream(*input_stream_);
    DALI_ENFORCE(ret >= 0,
                 make_string("Could not open video file \"", Filename(),
                    "\" due to: ", av_error_string(ret)));
  } else {
    ret = OpenFile(Filename());
    DALI_ENFORCE(ret >= 0,
                 make_string("Could not open video file \"", Filename(),
                    "\" due to: ", av_error_string(ret)));
  }

  is_valid_ = true;
  can_seek_ = true;
  next_frame_idx_ = 0;
  reopens_++;

  SelectVideoStream(stream_id);
}

// The decision to seek is SeekTarget, shared with AddDecodeWork. Keep the rest (Reset at the end
// of the file, skipping to the frame) in sync with AddDecodeWork.
void FramesDecoderBase::SeekFrame(int frame_id) {
  LOG_LINE << "SeekFrame: Seeking to frame " << frame_id
            << " (current=" << next_frame_idx_ << ")" << std::endl;

  // TODO(awolant): Optimize seeking:
  //  - for CFR, when we know pts, but don't know keyframes
  DALI_ENFORCE(
      frame_id >= 0 && frame_id < NumFrames(),
      make_string("Invalid seek frame id. frame_id = ", frame_id, ", num_frames = ", NumFrames()));

  if (frame_id == next_frame_idx_) {
    LOG_LINE << "Already at requested frame" << std::endl;
    return;  // No need to seek
  }

  if (next_frame_idx_ < 0 || (HasIndex() && next_frame_idx_ >= NumFrames())) {
    LOG_LINE << "Resetting decoder because next_frame_idx_ is out of bounds" << std::endl;
    Reset();
  }
  assert(next_frame_idx_ >= 0);

  LOG_LINE << "SeekFrame: frame_id=" << frame_id << ", next_frame_idx=" << next_frame_idx_
           << std::endl;
  if (HasIndex()) {
    // Seek to the keyframe of the requested frame, unless decoding through is enough
    int keyframe_id = SeekTarget(index_, next_frame_idx_, frame_id);
    if (keyframe_id >= 0) {
      int64_t timestamp = index_.SeekTimestamp(keyframe_id);
      LOG_LINE << "Seeking to key frame " << keyframe_id << " timestamp " << timestamp
               << " for requested frame " << frame_id << std::endl;
      // With hidden packets the seek can land before the keyframe (see seek_decode_idx)
      if (!AvSeekFrame(timestamp, keyframe_id)) {
        LOG_LINE << "Failed to seek to keyframe " << keyframe_id << " timestamp " << timestamp
                 << ". Resetting decoder." << std::endl;
        Reset();
      }
    }
  } else if (frame_id < next_frame_idx_) {
    LOG_LINE << "No index & seeking backwards. Resetting decoder." << std::endl;
    Reset();
  }
  LOG_LINE << "After seeking: next_frame_idx_=" << next_frame_idx_ << ", frame_id=" << frame_id
           << std::endl;
  assert(next_frame_idx_ <= frame_id);
  // Unless DecodeFrames knows more, the requested frame is the next one read with its data
  FramesToReadScope frames_to_read(*this);
  frames_to_read.Declare(make_cspan(&frame_id, 1));
  // Skip all remaining frames until the requested frame
  LOG_LINE << "Skipping frames from " << next_frame_idx_ << " to " << frame_id << std::endl;
  for (int i = next_frame_idx_; i < frame_id; i++) {
    ReadNextFrame(nullptr);
  }
  LOG_LINE << "After skipping: next_frame_idx_=" << next_frame_idx_ << ", frame_id=" << frame_id
           << std::endl;
  assert(next_frame_idx_ == frame_id);
}

int FramesDecoderBase::SeekTarget(const FrameIndex &index, int next_frame, int frame) {
  assert(next_frame >= 0 && next_frame < static_cast<int>(index.size()));
  if (frame >= next_frame && frame <= next_frame + kMinimumSeekLeap)
    return -1;  // a short leap forward
  int keyframe = index[frame].last_keyframe_id;
  if (index.decode_order_timestamps && keyframe > 0) {
    // Maybe a leading picture of the keyframe: it needs the pictures before the keyframe
    int leading = index[keyframe].leading_pictures;
    if (frame - keyframe < (leading >= 0 ? leading : kMaxLeadingPictures))
      keyframe = index[keyframe - 1].last_keyframe_id;
  }
  if (frame > next_frame && index[next_frame].last_keyframe_id >= keyframe)
    return -1;  // further ahead, but past the keyframe that it would seek to
  return keyframe;
}

bool FramesDecoderBase::HasDecodeOrderTimestamps() const {
  if (!ctx_ || !ctx_->iformat || strcmp(ctx_->iformat->name, "avi") != 0)
    return false;
  switch (ctx_->streams[stream_id_]->codecpar->codec_id) {
    case AV_CODEC_ID_MPEG4:
    case AV_CODEC_ID_H264:
    case AV_CODEC_ID_HEVC:
      return true;
    default:
      return false;  // each packet shown in its own place (e.g. MJPEG, VP8, VP9)
  }
}

FramesDecoderBase::DecodePosition FramesDecoderBase::PositionAt(const FrameIndex &index,
                                                                int next_frame) {
  if (next_frame < 0 || next_frame >= static_cast<int>(index.size()))
    return {-1, -1};
  if (next_frame == 0)
    // the lead-in is skipped (by the GPU decoder; the CPU one, which would decode it, does not
    // accept H.264 or HEVC, the only codecs with a lead-in)
    return {0, index.first_decode_idx - 1};
  // It decoded the pictures of all the frames read. These are decoded after the keyframe of the
  // last frame read, or after the keyframe before it: the leading pictures of an open GOP are
  // shown before its keyframe, but decoded after it.
  int first = index[next_frame - 1].last_keyframe_id;
  if (first > 0)
    first = index[first - 1].last_keyframe_id;
  int decoded = -1;
  for (int i = first; i < next_frame; i++)
    decoded = std::max(decoded, index.DecodeIdx(i));
  return {next_frame, decoded};
}

void FramesDecoderBase::AddDecodeWork(const FrameIndex &index, DecodePosition &pos, int frame,
                                      DecodeWork &work) {
  int n = static_cast<int>(index.size());
  if (frame < 0 || frame >= n)
    return;  // not decoded: DecodeFramesImpl copies a constant frame
  if (frame != pos.next_frame) {
    if (pos.next_frame < 0 || pos.next_frame >= n) {  // Reset(): reopens the file
      pos = {0, index.first_decode_idx - 1};  // the lead-in is skipped
      work.reopens++;
    }
    int keyframe = SeekTarget(index, pos.next_frame, frame);
    if (keyframe >= 0) {
      // AvSeekFrame and Flush; a seek that lands in the lead-in skips it too
      int landing = std::max(index.SeekDecodeIdx(keyframe), index.first_decode_idx);
      pos = {keyframe, landing - 1};
    }
  }
  // A frame is returned once the pictures up to its own (in decoding order) are decoded, so the
  // decoder decodes up to the furthest picture of the frames it reads, skipped ones included
  int start = pos.decoded;
  for (int i = pos.next_frame; i <= frame; i++)
    pos.decoded = std::max(pos.decoded, index.DecodeIdx(i));
  work.pictures += pos.decoded - start;
  pos.next_frame = frame + 1 < n ? frame + 1 : -1;
}

int FramesDecoderBase::HandleBoundary(boundary::BoundaryType boundary_type, int frame_id,
                                      int roi_start, int roi_end) {
  DALI_ENFORCE(boundary_type == boundary::BoundaryType::CLAMP ||
                   boundary_type == boundary::BoundaryType::CONSTANT ||
                   boundary_type == boundary::BoundaryType::REFLECT_1001 ||
                   boundary_type == boundary::BoundaryType::REFLECT_101 ||
                   boundary_type == boundary::BoundaryType::ISOLATED,
               make_string("Invalid boundary type: ", boundary::to_string(boundary_type)));
  if (frame_id >= roi_start && frame_id < roi_end) {
    return frame_id;
  }
  switch (boundary_type) {
    case boundary::BoundaryType::CLAMP:
      return std::clamp(frame_id, roi_start, roi_end - 1);
    case boundary::BoundaryType::CONSTANT:
      return -1;
    // Reflect within [roi_start, roi_end), so that padded indices never leave the ROI
    case boundary::BoundaryType::REFLECT_1001:
      return boundary::idx_reflect_1001(frame_id, roi_start, roi_end);
    case boundary::BoundaryType::REFLECT_101:
      return boundary::idx_reflect_101(frame_id, roi_start, roi_end);
    case boundary::BoundaryType::ISOLATED:
    default:
      DALI_FAIL(make_string(
          "Unexpected out-of-bounds frame index ", frame_id,
          " for pad_mode = 'none' and a sample containing a ROI with ", roi_end - roi_start,
          " frames. Range of valid frame indices for this sample is [", roi_start, ", ", roi_end,
          "). Change `pad_mode` to other than 'none' "
          "for out-of-bounds sampling."));
  }
}

void FramesDecoderBase::DecodeFramesImpl(uint8_t *data,
                                         SmallVector<std::pair<int, int>, 32> frame_ids,
                                         boundary::BoundaryType boundary_type,
                                         const uint8_t *constant_frame,
                                         span<double> out_timestamps) {
  DALI_ENFORCE(constant_frame != nullptr || boundary_type != boundary::BoundaryType::CONSTANT,
               make_string("Constant frame must be provided if boundary type is CONSTANT"));

  // The frames read with their data, in order (see frames_to_read_)
  SmallVector<int, 32> to_read;
  for (auto &[frame_id, i] : frame_ids) {
    if (frame_id >= 0 && frame_id < NumFrames())
      to_read.push_back(frame_id);
  }
  FramesToReadScope frames_to_read(*this);
  int num_read = 0;

  uint8_t *last_out_frame_start = nullptr;
  for (auto &[frame_id, i] : frame_ids) {
    uint8_t* out_frame_start = data + ptrdiff_t(i) * FrameSize();
    assert(out_frame_start >= data);
    if (frame_id >= 0 && frame_id < NumFrames()) {
      LOG_LINE << "Decoding frame " << frame_id << " to position " << i << std::endl;
      frames_to_read.Declare(make_cspan(to_read.data() + num_read, to_read.size() - num_read));
      num_read++;
      SeekFrame(frame_id);
      ReadNextFrame(out_frame_start);
      last_out_frame_start = out_frame_start;
    } else if (frame_id < 0) {
      LOG_LINE << "Copying constant frame to position " << i << std::endl;
      CopyFrame(out_frame_start, constant_frame);
    } else {
      LOG_LINE << "Copying last decoded frame to position " << i << std::endl;
      CopyFrame(out_frame_start, last_out_frame_start);
    }
  }

  if (!out_timestamps.empty()) {
    LOG_LINE << "Computing timestamps for " << out_timestamps.size() << " frames" << std::endl;
    int64_t pts_0 = index_[0].pts;
    for (auto& [frame_idx, i] : frame_ids) {
      if (frame_idx >= 0) {
        out_timestamps[i] = TimestampToSeconds(GetTimebase(), index_[frame_idx].pts - pts_0);
      } else {
        out_timestamps[i] = -1.0f;
      }
    }
  }
}

void FramesDecoderBase::DecodeFrames(uint8_t *data, span<const int> frame_ids,
                                     boundary::BoundaryType boundary_type,
                                     const uint8_t *constant_frame,
                                     span<double> out_timestamps) {
  LOG_LINE << "DecodeFrames: " << frame_ids.size() << " frames, boundary_type="
           << boundary::to_string(boundary_type) << std::endl;

  SmallVector<std::pair<int, int>, 32> sorted_frame_ids;
  size_t num_frames = frame_ids.size();
  sorted_frame_ids.reserve(num_frames);
  for (int i = 0; i < static_cast<int>(frame_ids.size()); i++) {
    sorted_frame_ids.push_back({HandleBoundary(boundary_type, frame_ids[i], 0, NumFrames()), i});
  }
  std::sort(sorted_frame_ids.begin(), sorted_frame_ids.end());
  DecodeFramesImpl(data, sorted_frame_ids, boundary_type, constant_frame, out_timestamps);
}


void FramesDecoderBase::DecodeFrames(uint8_t *data, int start_frame, int end_frame, int stride,
                                     boundary::BoundaryType boundary_type,
                                     const uint8_t *constant_frame,
                                     span<double> out_timestamps) {
  LOG_LINE << "DecodeFrames: start=" << start_frame << ", end=" << end_frame
           << ", stride=" << stride << std::endl;

  SmallVector<std::pair<int, int>, 32> sorted_frame_ids;
  // 64-bit arithmetic: end_frame - start_frame + stride - 1 does not fit in int for large strides.
  int64_t num_frames = (static_cast<int64_t>(end_frame) - start_frame + stride - 1) / stride;
  sorted_frame_ids.reserve(num_frames);
  for (int64_t i = 0; i < num_frames; i++) {
    int64_t frame_id = start_frame + i * stride;
    // Frames of a range that is not past INT_MAX are < end_frame, so the index fits in int.
    sorted_frame_ids.push_back(
        {HandleBoundary(boundary_type, static_cast<int>(frame_id), 0, NumFrames()),
         static_cast<int>(i)});
  }
  std::sort(sorted_frame_ids.begin(), sorted_frame_ids.end());
  DecodeFramesImpl(data, sorted_frame_ids, boundary_type, constant_frame, out_timestamps);
}

}  // namespace dali
