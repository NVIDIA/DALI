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

#ifndef DALI_OPERATORS_VIDEO_FRAMES_DECODER_GPU_H_
#define DALI_OPERATORS_VIDEO_FRAMES_DECODER_GPU_H_

#include "dali/operators/video/frames_decoder_base.h"

extern "C" {
#include <libavcodec/bsf.h>
}

#include <exception>
#include <string>
#include <memory>
#include <queue>
#include <vector>
#include <utility>

#include "dali/operators/video/dynlink_nvcuvid/cuviddec.h"
#include "dali/operators/video/dynlink_nvcuvid/dynlink_nvcuvid.h"
#include "dali/core/unique_handle.h"

#include "dali/core/cuda_event.h"
#include "dali/core/dev_buffer.h"

namespace dali {

namespace frame_dec_gpu_impl {

struct CUvideoparserHandle : public UniqueHandle<CUvideoparser, CUvideoparserHandle> {
  DALI_INHERIT_UNIQUE_HANDLE(CUvideoparser, CUvideoparserHandle);

  CUvideoparserHandle() = default;

  explicit CUvideoparserHandle(CUVIDPARSERPARAMS &parser_info) {
    CUDA_CALL(cuvidCreateVideoParser(&handle_, &parser_info));
  }

  static constexpr CUvideoparser null_handle() { return nullptr; }

  static void DestroyHandle(CUvideoparser handle) {
    cuvidDestroyVideoParser(handle);
  }
};

struct DecInstance {
  CUvideodecoder decoder = {};
  cudaVideoCodec codec_type = {};
  cudaVideoChromaFormat chroma_format = {};
  // Size of the coded frame (CUVIDEOFORMAT::coded_*), which the decoder is created for. It is
  // aligned to the macroblock/CTB size, e.g. 1920x1088 for a 1920x1080 H.264 stream.
  unsigned coded_height = 0;
  unsigned coded_width = 0;
  // Output size and origin of the display area (CUVIDEOFORMAT::display_area), which the decoder
  // crops the coded frame to, e.g. 1920x1080 at (0, 0).
  unsigned height = 0;
  unsigned width = 0;
  int display_left = 0;
  int display_top = 0;
  unsigned num_decode_surfaces = 0;
  // What the decoder was created for, so what it can be reconfigured for
  unsigned max_num_decode_surfaces = 0;
  unsigned max_height = 0;
  unsigned max_width = 0;
  unsigned int bit_depth_luma_minus8 = 0;
  bool used = false;
  int device_id = 0;
};

class NVDECCache;

class NVDECLease {
 public:
    constexpr NVDECLease() = default;

    explicit NVDECLease(NVDECCache *owner, DecInstance *dec) : owner(owner), decoder(dec) {
    }

    ~NVDECLease() {
      Return();
    }

    void Return();

    /**
     * @brief Destroys the decoder and removes it from the cache, instead of returning it there.
     *
     * For a decoder whose state is not known, e.g. when it is not known whether the pictures that
     * were sent to it are done: it must not be given to another stream.
     */
    void Discard();

    NVDECLease(NVDECLease &&other) {
      *this = std::move(other);
    }

    NVDECLease &operator=(NVDECLease &&other) {
      std::swap(owner, other.owner);
      std::swap(decoder, other.decoder);
      other.Return();
      return *this;
    }

    operator CUvideodecoder() const & noexcept {
      return decoder->decoder;
    }

    operator CUvideodecoder() && = delete;

    explicit operator bool() const noexcept {
      return decoder != nullptr;
    }

 private:
    NVDECCache *owner = nullptr;
    DecInstance *decoder = nullptr;
};

}  // namespace frame_dec_gpu_impl

struct NvDecodeState {
  frame_dec_gpu_impl::NVDECLease decoder = {};
  frame_dec_gpu_impl::CUvideoparserHandle parser = {};

  CUVIDSOURCEDATAPACKET packet = { 0 };

  uint8_t *decoded_frame_yuv = nullptr;

  // The surface of the last picture that was sent to the decoder, and whether it was mapped (the
  // map waits for the decode of the picture; for JPEG, as the map doesn't, the stream first waits
  // for the event of the picture)
  int last_decoded = -1;
  bool last_mapped = true;

  // The stream that the pictures of the decoder are mapped on: a copy of FramesDecoderGpu::stream_,
  // which is destroyed before this is
  cudaStream_t stream = 0;

  // JPEG only, one per decode surface (CUVIDPICPARAMS::CurrPicIdx). The GPU work of a JPEG decode
  // is ordered with the legacy default stream, and neither cuvidMapVideoFrame nor
  // cuvidGetDecodeStatus waits for it (as observed; the API doesn't say). The stream is
  // non-blocking, so without a wait the color conversion can read a surface before it is written,
  // and return a blank frame, e.g. when other work keeps the legacy default stream busy. Each event
  // is recorded on the legacy default stream right after its picture is submitted for decoding,
  // and the stream waits for it before the picture is mapped. Recorded then, and not when the
  // picture is mapped, the stream doesn't also wait for the work queued on the legacy default
  // stream in between. Kept here so that the destructor can wait for the last one.
  struct JpegDecodeEvent {
    CUDAEvent event;        // created before the first decode of the surface, kept from then on
    bool recorded = false;  // whether `event` was recorded after the latest decode of the surface
  };
  std::vector<JpegDecodeEvent> jpeg_decoded_events;

  /**
   * @brief Waits for the pictures that were sent to the decoder, before it goes back to the cache.
   *
   * A picture that is decoded but never mapped (the parser holds some for the display delay, and
   * skipped reads and seeks leave others) can still be queued on NVDEC. The decoder may be
   * reconfigured for another stream right after, and the driver does not wait for the queue then:
   * cuvidReconfigureDecoder returns while pictures of the previous stream are in progress.
   * NVDEC decodes the pictures of a decoder in the order that they were sent, and the map of a
   * picture waits for its decode, so mapping the last one is enough. Except for JPEG, whose map
   * does not wait for the decode: the stream first waits for the event of the last picture (see
   * jpeg_decoded_events).
   *
   * The map also post-processes the picture into an output surface, on `stream`, and neither the
   * map nor the unmap waits for that: the stream is synchronized before the unmap, as it is when a
   * picture is displayed. If the map or the wait fails, the decoder is destroyed instead.
   */
  ~NvDecodeState();
};

/**
 * @brief A place for a frame that the parser displayed before it was read.
 *
 * The state changes only through SetTimestamp, MarkPixelsValid and Clear, so that a slot never
 * keeps the flag of the frame that it held before.
 */
struct BufferedFrame {
  DeviceBuffer<uint8_t> frame_;  // may be empty when the slot keeps no frame data
  int64_t pts_ = -1;             // -1: the slot is empty
  bool has_data_ = false;        // false: the frame is never read with its data, only pts_ is kept

  /** @brief Takes a frame in, with no pixels yet (see MarkPixelsValid). */
  void SetTimestamp(int64_t pts) {
    pts_ = pts;
    has_data_ = false;
  }

  /** @brief The frame is mapped and converted into frame_: it can be read with its data. */
  void MarkPixelsValid() {
    has_data_ = true;
  }

  /** @brief Empties the slot. It keeps frame_ for the next frame. */
  void Clear() {
    pts_ = -1;
    has_data_ = false;
  }
};

class DLL_PUBLIC FramesDecoderGpu : public FramesDecoderBase {
 public:
  /**
   * @brief Construct a new FramesDecoder object.
   *
   * @param filename Path to a video file.
   * @param stream CUDA stream to use for decoding.
   * @param image_type Image type of the video.
   */
  explicit FramesDecoderGpu(const std::string &filename, cudaStream_t stream = 0,
                            DALIImageType image_type = DALI_RGB);

  /**
   * @brief Construct a new FramesDecoder object.
   *
   * @param memory_file Pointer to memory with video file data.
   * @param memory_file_size Size of memory_file in bytes.
   * @param source_info Source info of the video file.
   * @param stream CUDA stream to use for decoding.
   * @param image_type Image type of the video.
   * @note This constructor assumes that the `memory_file` and
   * `memory_file_size` arguments cover the entire video file, including the header.
   */
  FramesDecoderGpu(const char *memory_file, size_t memory_file_size,
                   std::string_view source_info = {}, cudaStream_t stream = 0,
                   DALIImageType image_type = DALI_RGB);

  /**
   * @brief Construct a new FramesDecoder object.
   *
   * @param input_stream Input stream with video file data; the decoder takes ownership of it.
   * @param source_info Source info of the video file.
   * @param stream CUDA stream to use for decoding.
   * @param image_type Image type of the video.
   * @note This constructor assumes that the input stream covers the entire video file,
   * including the header.
   */
  explicit FramesDecoderGpu(std::unique_ptr<InputStream> input_stream,
                            std::string_view source_info = {}, cudaStream_t stream = 0,
                            DALIImageType image_type = DALI_RGB);

  bool ReadNextFrame(uint8_t *data) override;

  void SeekFrame(int frame_id) override;

  void Reset() override;

  void Flush() override;

  int ProcessPictureDecode(CUVIDPICPARAMS *picture_params);

  int HandlePictureDisplay(CUVIDPARSERDISPINFO *picture_display_info);

  // not movable: the parser calls back into this object (pUserData)
  FramesDecoderGpu(FramesDecoderGpu&&) = delete;

  ~FramesDecoderGpu();

  static bool SupportsHevc();

  /**
   * @brief Whether NVDEC on the current device can decode `codec_type` with the given chroma
   * format and bit depth. Safe to call before any CUDA context exists on the calling thread, and
   * leaves the thread's current context as it was. Uses the per-process cache of
   * cuvidGetDecoderCaps.
   */
  static bool CanNvdecDecode(cudaVideoCodec codec_type, cudaVideoChromaFormat chroma_format,
                             int bit_depth = 8);

  /**
   * @brief Checks if the codec can be decoded by this decoder, as it is done when the video stream
   *        is selected: it is supported by the decoder and by NVDEC on this platform
   *        (8-bit 4:2:0). It warns if it is not, unless `warn` is false. MJPEG's actual chroma
   *        format and bit depth are checked by IsStreamSupported.
   *
   * It queries NVDEC of the current device (once per codec, cached per process), so the calling
   * thread must have a current CUDA context.
   */
  static bool IsCodecSupported(AVCodecID codec_id, bool warn = true);

  /**
   * @brief The codecs for which `IsCodecSupported` is true: a codec is supported if and only if it
   *        is on this list. The list is made on the calling thread (with the same requirement as
   *        `IsCodecSupported`), and can then be used from any thread.
   */
  static std::vector<AVCodecID> SupportedCodecs();

  /**
   * @brief Number of NVDEC engines of the device; 0 if unknown.
   */
  static int NumEngines(int device_id);

  /**
   * @brief Checks if the video stream with the given parameters can be decoded by this decoder:
   *        IsCodecSupported plus, for MJPEG, whether NVDEC on this device supports the stream's
   *        pixel format (YCbCr or grayscale, chroma format and bit depth). It warns if it does not.
   *
   * With CanDetermineMjpegPixelFormat called first (for MJPEG, the container usually gives no
   * pixel format, and the stream is then reported as unsupported), it is what the stream selection
   * checks, so it can be used to skip the files that the decoder would reject.
   */
  static bool IsStreamSupported(const AVCodecParameters &params) {
    return IsStreamSupported(params.codec_id, static_cast<AVPixelFormat>(params.format));
  }

  /**
   * @brief As above, from the codec and the pixel format of the stream (`AV_PIX_FMT_NONE` if
   *        unknown). Same requirements as `IsCodecSupported`.
   */
  static bool IsStreamSupported(AVCodecID codec_id, AVPixelFormat pix_fmt);

  /**
   * @brief Why IsStreamSupported is false for the stream (the text of its warning), or an empty
   *        string if it is true. It doesn't warn.
   */
  static std::string UnsupportedStreamReason(AVCodecID codec_id, AVPixelFormat pix_fmt);

  static bool SupportsCodec(AVCodecID codec_id, uint8_t bit_depth = 8);

  /**
   * @brief Gets the NVDEC decoder for the sequence. Throws if the size of the decoded pictures is
   *        not the size of the output.
   */
  void InitGpuDecoder(CUVIDEOFORMAT *video_format);

  /**
   * @brief How many pictures the parser keeps decoded before it passes them to the display
   *        callback, on top of what reordering needs. That many pictures are queued on NVDEC
   *        while one is mapped and converted.
   */
  static constexpr int kDisplayDelay = 1;

  /**
   * @brief Decode surfaces on top of the minimum that the stream needs and of the display delay:
   *        the picture being mapped and converted must not be decoded over, and the minimum does
   *        not guarantee the best performance (nvcuvid.h).
   */
  static constexpr int kSpareDecodeSurfaces = 2;

  /**
   * @brief The number of decode surfaces of the decoder for a stream. It is also what the sequence
   *        callback returns to the parser, which uses it from then on.
   */
  static int NumDecodeSurfaces(const CUVIDEOFORMAT &video_format);

  /** @brief Stores an exception thrown in a parser callback, to be rethrown by ParseVideoData. */
  void SetCallbackException(std::exception_ptr e) {
    callback_exception_ = std::move(e);
  }

  /**
   * @brief Whether a parser callback has failed during the current ParseVideoData. The parser may
   *        still call the other callbacks for the same packet, e.g. the decode callback after the
   *        sequence callback failed and no decoder was created: they must do nothing then.
   */
  bool HasCallbackException() const {
    return callback_exception_ != nullptr;
  }

  void CopyFrame(uint8_t *dst, const uint8_t *src) override;

  /**
   * @brief Number of frame buffers (device memory for one frame each) held by the decoder, for
   *        tests.
   */
  int NumFrameBuffers() const;

  /**
   * @brief Number of places for a buffered frame (with or without a frame buffer), for tests.
   */
  int NumBufferSlots() const {
    return static_cast<int>(frame_buffer_.size());
  }

  /**
   * @brief Number of pictures mapped and converted so far (for tests and diagnostics).
   *
   * Pictures that cannot be read with their data when they are displayed (ShouldBufferPixels is
   * false), or that are displayed as the next frame while it is only skipped, are not. Except a
   * picture that the frame being read takes its pixels from: a frame without a picture of its own
   * and with no frame before it to repeat (e.g. at the start of the stream, or after a seek) is
   * filled from the next picture displayed, which is then mapped whatever ShouldBufferPixels says.
   */
  int64_t MappedPictures() const {
    return mapped_pictures_;
  }

 protected:
  bool SelectVideoStream(int stream_id = -1) override;

  /**
   * @brief Which of the buffered frames are mapped and converted.
   *
   * The pictures are mapped in display order, when the parser displays them (HandlePictureDisplay).
   * A picture displayed when it is not the next frame is buffered: a frame shown after the next
   * one, which the parser displays in the same cuvidParseVideoData call as the next one, or at the
   * end of the stream, when it displays all the pictures it holds; or a frame that is never read
   * (e.g. one hidden by an edit list, or one shown before the next frame after a seek), which
   * kIfRead drops instead (see IsAmongNextFrames).
   */
  enum class BufferedFrameData {
    // those that may be read with their data (see MayNeedPixelsLater), or all of them when the
    // decoder keeps the last frame read (see ShouldBufferPixels)
    kIfRead,
    // all of them; every picture is then decoded (see ShouldDecodePicture)
    kAll,
    // none of them; an H.264 non-reference picture is then decoded only if it is the next frame,
    // read with its data, when it is decoded
    kNone,
  };

  /**
   * @brief For tests: maps all the buffered frames and decodes every picture (to compare the frames
   *        read with the default) or maps none of them (to check that reading a frame without its
   *        data fails).
   */
  void SetBufferedFrameDataForTesting(BufferedFrameData data) {
    buffered_frame_data_ = data;
  }

  /**
   * @brief Whether a frame with this timestamp may still be read with its pixels, until the
   *        decoder is flushed. False for a frame that is only skipped or never read.
   */
  bool MayNeedPixelsLater(int64_t pts) const;

  /**
   * @brief Whether a frame with this timestamp is among the frames from the next one on, which are
   *        the only ones looked up in the buffer until the decoder is flushed (true without an
   *        index, or past the last frame).
   */
  bool IsAmongNextFrames(int64_t pts) const;

  /**
   * @brief Whether the parser displays a frame with this timestamp, that is not the next one, with
   *        its pixels (mapped and converted) in the buffer, or only its timestamp.
   *
   * It follows MayNeedPixelsLater, except when the decoder keeps the last frame read
   * (ShouldKeepLastFrame): then every buffered frame keeps its pixels.
   * SetBufferedFrameDataForTesting can override both.
   */
  bool ShouldBufferPixels(int64_t pts) const;

  /**
   * @brief Whether the picture with this timestamp, about to be decoded, is decoded at all.
   *
   * False only if its pixels are never read (see ShouldBufferPixels), which lets the decoder skip
   * a picture that no other picture refers to.
   */
  bool ShouldDecodePicture(int64_t pts) const;

 private:
  friend class FramesDecoderGpuTest;

  // For the tests (FramesDecoderGpuTest): the counters show which path the NVDEC decoder cache
  // took, and NVDECDestroyUnusedDecoders lets a test start from an empty cache.

  /**
   * @brief Returns how many NVDEC decoders were created (cuvidCreateDecoder) so far for a device.
   *
   * The count includes decoders that were evicted from the cache since. A cached decoder that was
   * reconfigured for a stream instead is not counted here, but by NVDECDecodersReconfigured().
   *
   * @param device_id CUDA device ordinal or -1 for the current device.
   */
  static size_t NVDECDecodersCreated(int device_id = -1);

  /**
   * @brief Returns how many times a cached NVDEC decoder was reconfigured for a stream of another
   *        format (size, number of decode surfaces) so far for a device, instead of creating one.
   *
   * @param device_id CUDA device ordinal or -1 for the current device.
   */
  static size_t NVDECDecodersReconfigured(int device_id = -1);

  /**
   * @brief Destroys the cached NVDEC decoders that are not in use, e.g. to start from an empty
   *        cache.
   *
   * @param device_id CUDA device ordinal or -1 for the current device.
   */
  static void NVDECDestroyUnusedDecoders(int device_id = -1);

  /**
   * @brief Sends a packet to the NVDEC parser. Exceptions thrown by the parser callbacks are
   *        rethrown here, once the parser has returned.
   */
  void ParseVideoData(CUVIDSOURCEDATAPACKET *packet);

  std::unique_ptr<NvDecodeState> nvdecode_state_;

  int64_t mapped_pictures_ = 0;  // see MappedPictures
  BufferedFrameData buffered_frame_data_ = BufferedFrameData::kIfRead;

  void *current_frame_output_ = nullptr;
  bool current_copy_to_output_ = false;
  bool frame_returned_ = false;
  bool flush_ = false;
  std::exception_ptr callback_exception_;
  bool more_frames_to_decode_ = true;

  // This is used to order the frames, if there is no pts
  int frame_index_if_no_pts_ = 0;

  // The stream's timestamps are in decoding order (HasDecodeOrderTimestamps). A picture is then
  // labelled with the timestamp that the parser passes to the display callback, instead of its
  // packet's: the parser hands the timestamps fed in decoding order out in display order.
  bool labels_from_parser_ = false;
  // With labels_from_parser_: a copy of the last frame read, which a frame without a picture of its
  // own (e.g. the not-coded VOP of a DivX packed stream) repeats. Unknown after a flush: such a
  // frame then takes the next picture shown. Only kept when the index says that such frames may
  // exist (see ShouldKeepLastFrame).
  DeviceBuffer<uint8_t> last_frame_;
  bool has_last_frame_ = false;

  AVUniquePtr<AVBSFContext> bsfc_;
  AVUniquePtr<AVPacket> filtered_packet_;

  // TODO(awolant): This value is an approximation. Make it set dynamically
  const int num_decode_surfaces_ = 8;

  std::vector<BufferedFrame> frame_buffer_;

  // pts of the packets sent to the parser, whose pictures were not decoded yet (decode order)
  std::queue<int64_t> piped_pts_;
  // pts of the picture last decoded to each surface (CUVIDPICPARAMS::CurrPicIdx)
  std::vector<int64_t> surface_pts_;
  // whether the picture decoded to each surface is still waiting for the display callback
  std::vector<bool> surface_to_display_;
  // whether cuvidDecodePicture was called for the picture last assigned to each surface (see
  // ShouldDecodePicture); a surface whose picture was not decoded must not be mapped
  std::vector<bool> surface_decoded_;
  int64_t current_pts_ = AV_NOPTS_VALUE;

  cudaStream_t stream_ = 0;

  /// Creates the event of the surface whose JPEG picture is about to be submitted for decoding,
  /// unless it exists, and marks it as not recorded (see NvDecodeState::jpeg_decoded_events)
  void CreateJpegEvent(int surface_idx);
  /// Records the event of the surface whose JPEG picture was just submitted for decoding, and
  /// marks it as recorded
  void RecordJpegDecoded(int surface_idx);
  /// Makes stream_ wait for the decoding of the JPEG picture of the surface, before it is mapped
  void WaitForJpegDecoded(int surface_idx);

  VideoColorSpaceConversionType conversion_type_ = VIDEO_COLOR_SPACE_CONVERSION_TYPE_YUV_TO_RGB;
  // the rows of the NV12 chroma of the mapped pictures that hold data (see InitGpuDecoder)
  int chroma_height_ = -1;

  void SendLastPacket(bool flush = false);

  BufferedFrame& FindEmptySlot();

  // Bytes of a frame in the output type
  size_t FrameBytes() const;

  // Whether the frames read are kept in last_frame_: with labels_from_parser_, and only for a
  // stream that may have frames without pictures. Otherwise a skipped frame needs no color
  // conversion, a frame read needs no copy, and a buffered frame that is not read is not mapped
  // (see ShouldBufferPixels).
  bool ShouldKeepLastFrame() const {
    return labels_from_parser_ && index_.may_have_frames_without_pictures;
  }

  // The buffer for the last frame read (see last_frame_), allocated for the output type
  uint8_t *LastFrame();

  // Keeps a copy of the frame read (see last_frame_), unless it was converted into LastFrame()
  void KeepAsLastFrame(const void *frame);

  // Returns the frame wanted, which has no picture, as a repeat of the last frame read, into `data`
  // (nullptr: skipped, which needs no last frame)
  void RepeatLastFrame(void *data);

  /**
   * @brief Gives the slot a frame buffer, taking a spare one from another slot if there is any.
   */
  void AttachFrameBuffer(BufferedFrame &slot);

  bool HasEmptySlot() const;

  bool IsBufferEmpty() const;

  void InitBitStreamFilter(AVUniquePtr<AVBSFContext> &bsfc);

  /**
   * @brief Asks the NVDEC parser for the size of the pictures in the stream and, if it differs
   *        from the one in the container, uses it as the size of the output.
   *
   * Whether the left and top crop of the SPS is applied depends on the NVDEC parser of the driver:
   * some versions report a display area that starts at the top-left corner of the picture, so a
   * stream with a left or top crop is cropped on the right and the bottom only (a pure left/top
   * crop gives the uncropped size); others report the whole crop. The decoder uses the display
   * area that the parser reports, so the output is that part of the picture either way.
   * The position of the file is restored to the first packet.
   */
  void ProbeDisplaySize();

  /**
   * @brief Reads the next packet of the selected stream. Returns false at the end of the file.
   */
  bool ReadSelectedStreamPacket(AVPacket *packet);

  /**
   * @brief Seeks back to the start of the file and checks that the first packet is the next one
   *        read. Returns false if the seek failed or landed elsewhere.
   */
  bool RewindToFirstPacket(const AVPacket *first);

  static cudaVideoCodec GetCodecType(AVCodecID codec_id);

  /// Why this decoder can't decode the codec (see IsCodecSupported), or an empty string if it can
  static std::string UnsupportedCodecReason(AVCodecID codec_id);

  bool IsFullRange(CUVIDEOFORMAT *video_format) const;
  bool IsBT709(CUVIDEOFORMAT *video_format) const;

  void InitGpuParser();

  bool ReadNextFrameWithIndex(uint8_t *data);

  bool ReadNextFrameWithoutIndex(uint8_t *data);

  bool SendFrameToParser();

  unsigned int NumEmptySpots() const;

  unsigned int NumBufferedFrames() const;
};

}  // namespace dali

#endif  // DALI_OPERATORS_VIDEO_FRAMES_DECODER_GPU_H_
