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

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <exception>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "dali/core/boundary.h"
#include "dali/core/cuda_stream_pool.h"
#include "dali/core/device_guard.h"
#include "dali/core/exec/thread_pool_base.h"
#include "dali/core/math_util.h"
#include "dali/core/nvtx.h"
#include "dali/core/small_vector.h"
#include "dali/core/span.h"

#include "dali/kernels/imgproc/resample/params.h"
#include "dali/operators/image/resize/resampling_attr.h"
#include "dali/operators/image/resize/resize_attr.h"
#include "dali/operators/image/resize/resize_base.h"
#include "dali/operators/reader/reader_op.h"
#include "dali/operators/video/frames_decoder_base.h"
#include "dali/operators/video/frames_decoder_cpu.h"
#include "dali/operators/video/frames_decoder_gpu.h"
#include "dali/operators/video/reader/decode_lane_planner.h"
#include "dali/operators/video/reader/frame_index_cache.h"
#include "dali/operators/video/video_utils.h"
#include "dali/pipeline/util/new_thread_pool.h"
#if NVML_ENABLED
#include "dali/util/nvml.h"
#endif

#include "libavutil/rational.h"

namespace dali {

/**
 * @brief What the second phase of PrepareMetadataImpl needs to know about a video file.
 *
 * It is small and does not keep the file open, so that the records of all the files of a list can
 * be alive at the same time.
 */
struct VideoFileIndex {
  bool valid = false;          // false if the file is not a valid video (it is skipped)
  AVCodecID codec_id = AV_CODEC_ID_NONE;  // of the video stream, if valid
  std::exception_ptr error;    // set if indexing the file failed with an exception
  // set if valid and the codec is supported (otherwise, the file is skipped), and there's no error
  std::shared_ptr<const FrameIndex> index;
};

/**
 * @brief Indexes one video file. It does not throw: the exceptions are returned in the record.
 *
 * The file is closed before this function returns.
 *
 * The index is taken from FrameIndexCache, or built and cached there. It is not built for the
 * files whose codec is not in `supported_codecs` (made by the decoder's `SupportedCodecs`), which
 * are skipped, as with the decoder. It does not warn about them: the caller does, in the order of
 * the file list. It does not touch CUDA, so it can run on any thread.
 */
static VideoFileIndex IndexVideoFile(const std::string &filename, DALIImageType image_type,
                                     span<const AVCodecID> supported_codecs) {
  VideoFileIndex result;
  try {
    // the version of the file that the indexer opens (see FrameIndexCache::GetOrBuild)
    auto stamp = FrameIndexCache::FileStamp::Of(filename);
    // The index needs no decoder: no codec context, parser, frame buffers nor reopening of
    // the file.
    FramesIndexer indexer(filename, image_type);
    if (!indexer.IsValid()) {
      LOG_LINE << "Invalid video file: " << filename << std::endl;
      return result;
    }
    result.valid = true;
    result.codec_id = indexer.CodecId();
    if (std::find(supported_codecs.begin(), supported_codecs.end(), result.codec_id) ==
        supported_codecs.end()) {
      LOG_LINE << "Unsupported codec in video file: " << filename << std::endl;
      return result;
    }
    result.index = FrameIndexCache::instance().GetOrBuild(filename, stamp, [&]() {
      LOG_LINE << "Building index for " << filename << std::endl;
      indexer.BuildIndex();
      return indexer.GetIndex();
    });
  } catch (...) {
    result.error = std::current_exception();
  }
  return result;
}

struct VideoSampleDesc {
  VideoSampleDesc(const VideoFileMeta *video_file_meta = nullptr, int start = -1, int end = -1, int stride = -1)
      : video_file_meta_(video_file_meta), start_(start), end_(end), stride_(stride), frame_idxs_() {}
  const VideoFileMeta *video_file_meta_;
  int start_;
  int end_;
  int stride_;
  span<const int> frame_idxs_;  // non-empty → uniform sampling; use these instead of start_/end_/stride_
};

template <typename Backend>
struct VideoSample : public VideoSampleDesc {
  VideoSample(const VideoFileMeta *video_file_meta = nullptr, int start = -1, int end = -1, int stride = -1)
      : VideoSampleDesc{video_file_meta, start, end, stride} {
    data_.set_pinned(std::is_same_v<Backend, GPUBackend>);
  }

  VideoSample(const VideoSampleDesc &other)
      : VideoSampleDesc(other) {
    data_.set_pinned(std::is_same_v<Backend, GPUBackend>);
  }

  // to be filled by Prefetch
  Tensor<Backend> data_;
  std::vector<double> timestamps_;
  std::vector<int32_t> frame_idx_;
  // Set when the reader plans the sample's decoding. With pad_last_batch, the loader returns the
  // last sample again, also in the next batch, which must not decode it again while the previous
  // batch may still be read.
  bool planned = false;
};

enum class FileListFormat {
  kFrames,          // Use exact frame numbers (0-based). Negative values count from end
  kTimestamps,      // Use timestamps in seconds
};

enum class FileListRounding {
  kStartDownEndUp,  // Round start down and end up (default)
  kStartUpEndDown,  // Round start up and end down
  kAllUp,           // Round both up
  kAllDown          // Round both down
};

struct FileListOptions {
  FileListFormat format = FileListFormat::kTimestamps;
  FileListRounding rounding = FileListRounding::kStartDownEndUp;
  bool include_end = false;

  bool should_round_down_start() const {
    return rounding == FileListRounding::kStartDownEndUp || rounding == FileListRounding::kAllDown;
  }

  int64_t round_start(double value) const {
    return should_round_down_start() ? std::floor(value) : std::ceil(value);
  }

  bool should_round_down_end() const {
    return rounding == FileListRounding::kStartUpEndDown || rounding == FileListRounding::kAllDown;
  }

  int64_t round_end(double value) const {
    return should_round_down_end() ? std::floor(value) : std::ceil(value);
  }
};

inline std::string make_string(FileListRounding rounding) {
  switch (rounding) {
    case FileListRounding::kStartDownEndUp:
      return "start_down_end_up";
    case FileListRounding::kStartUpEndDown:
      return "start_up_end_down";
    case FileListRounding::kAllUp:
      return "all_up";
    case FileListRounding::kAllDown:
      return "all_down";
    default:
      DALI_FAIL("Invalid file_list_rounding");
  }
}

inline std::string make_string(FileListFormat format) {
  switch (format) {
    case FileListFormat::kFrames:
      return "frames";
    case FileListFormat::kTimestamps:
      return "timestamps";
    default:
      DALI_FAIL("Invalid file_list_format");
  }
}

inline std::string make_string(FileListOptions options) {
  return make_string(options.format) + ", " + make_string(options.rounding) + ", " +
         (options.include_end ? "include_end" : "exclude_end");
}

/**
 * @brief Checks the source arguments and `labels`: exactly one of `file_list`, `file_root` and
 *        `filenames`, none of them empty, and one label per file.
 *
 * Called by the output function too, so that an invalid call fails at the reader call.
 */
static void ValidateSourceArgs(const OpSpec &spec) {
  if (spec.HasArgument("file_list") && spec.GetArgument<std::string>("file_list").empty()) {
    throw std::invalid_argument(
        "``file_list`` must not be empty: omit it (or pass None) if it is not used.");
  }
  if (spec.HasArgument("file_root") && spec.GetArgument<std::string>("file_root").empty()) {
    throw std::invalid_argument(
        "``file_root`` must not be empty: omit it (or pass None) if it is not used.");
  }
  if (spec.HasArgument("filenames") &&
      spec.GetRepeatedArgument<std::string>("filenames").empty()) {
    throw std::invalid_argument(
        "``filenames`` must not be an empty list: omit it (or pass None) if it is not used.");
  }
  int num_sources = spec.HasArgument("file_list") + spec.HasArgument("file_root") +
                    spec.HasArgument("filenames");
  if (num_sources != 1) {
    throw std::invalid_argument(
        make_string("Exactly one of the following arguments must be provided: ``file_list``, "
                    "``file_root``, ``filenames``. Got ", num_sources, "."));
  }
  // TryGetRepeatedArgument returns true for an explicitly passed empty list too
  std::vector<int> labels;
  if (!spec.TryGetRepeatedArgument(labels, "labels"))
    return;
  // As in legacy readers.video, `labels` is meaningful only for `filenames`: `file_root` and
  // `file_list` provide their own labels. Checked before the empty-list check, so that `labels=[]`
  // with `file_root` or `file_list` gets this message too.
  if (!spec.HasArgument("filenames")) {
    throw std::invalid_argument(
        "The argument ``labels`` is valid only when file paths are provided with `filenames` "
        "argument.");
  }
  if (labels.empty()) {
    throw std::invalid_argument(
        "``labels`` must not be an empty list: pass one label per file in ``filenames`` (e.g. "
        "``labels=list(range(len(filenames)))`` for 0-based indices), or omit it for no labels "
        "output.");
  }
  size_t num_files = spec.GetRepeatedArgument<std::string>("filenames").size();
  if (labels.size() != num_files) {
    throw std::invalid_argument(
        make_string("Number of provided files and labels should match. Provided ", num_files,
                    " files and ", labels.size(), " labels."));
  }
}

namespace {

FileListFormat ParseFileListFormat(const std::string &s) {
  if (s == "frames") return FileListFormat::kFrames;
  if (s == "timestamps") return FileListFormat::kTimestamps;
  DALI_FAIL(make_string("Invalid file_list_format: ", s));
}

FileListRounding ParseFileListRounding(const std::string &s) {
  if (s == "start_down_end_up") return FileListRounding::kStartDownEndUp;
  if (s == "start_up_end_down") return FileListRounding::kStartUpEndDown;
  if (s == "all_up") return FileListRounding::kAllUp;
  if (s == "all_down") return FileListRounding::kAllDown;
  DALI_FAIL(make_string("Invalid file_list_rounding: ", s));
}

boundary::BoundaryType GetReaderBoundaryType(const OpSpec &spec) {
  if (spec.HasArgument("pad_sequences")) {
    if (spec.HasArgument("pad_mode"))
      throw std::invalid_argument(
          "The deprecated argument `pad_sequences` cannot be used together with `pad_mode`. "
          "Use `pad_mode` only.");
    return spec.GetArgument<bool>("pad_sequences") ? boundary::BoundaryType::CONSTANT
                                                    : boundary::BoundaryType::ISOLATED;
  }
  return GetBoundaryType(spec);
}

// Validated also without a file_list, so a typo in an option is an error.
FileListOptions GetFileListOptions(const OpSpec &spec) {
  FileListOptions opts = {};

  if (spec.HasArgument("file_list_frame_num")) {
    if (spec.HasArgument("file_list_format"))
      throw std::invalid_argument(
          "The deprecated argument `file_list_frame_num` cannot be used together with "
          "`file_list_format`. Use `file_list_format` only.");
    opts.format = spec.GetArgument<bool>("file_list_frame_num") ? FileListFormat::kFrames
                                                                : FileListFormat::kTimestamps;
  } else {
    opts.format = ParseFileListFormat(spec.GetArgument<std::string>("file_list_format"));
  }

  if (spec.HasArgument("file_list_include_preceding_frame")) {
    if (spec.HasArgument("file_list_rounding"))
      throw std::invalid_argument(
          "The deprecated argument `file_list_include_preceding_frame` cannot be used "
          "together with `file_list_rounding`. Use `file_list_rounding` only.");
    opts.rounding = spec.GetArgument<bool>("file_list_include_preceding_frame")
                        ? FileListRounding::kStartDownEndUp
                        : FileListRounding::kStartUpEndDown;
  } else {
    opts.rounding = ParseFileListRounding(spec.GetArgument<std::string>("file_list_rounding"));
  }

  opts.include_end = spec.GetArgument<bool>("file_list_include_end");
  return opts;
}

}  // namespace

template <typename Backend, typename FramesDecoderImpl, typename Sample = VideoSample<Backend>>
class VideoLoaderDecoder : public Loader<Backend, Sample, true> {
 public:
  explicit inline VideoLoaderDecoder(const OpSpec &spec)
      : Loader<Backend, Sample, true>(spec),
        file_root_(spec.GetArgument<std::string>("file_root")),
        file_list_(spec.GetArgument<std::string>("file_list")),
        filenames_(spec.GetRepeatedArgument<std::string>("filenames")),
        sequence_len_(spec.GetArgument<int>("sequence_length")),
        stride_(spec.GetArgument<int>("stride")),
        step_(spec.GetArgument<int>("step")),
        image_type_(spec.GetArgument<DALIImageType>("image_type")),
        boundary_type_(GetReaderBoundaryType(spec)),
        uniform_sample_(spec.GetArgument<bool>("uniform_sample")),
        num_threads_(std::max(1, spec.GetArgument<int>("num_threads"))) {
    ValidateSourceArgs(spec);
    bool has_labels = spec.TryGetRepeatedArgument(labels_, "labels");

    // An entry whose start equals its end is skipped while parsing, as in the legacy reader,
    // unless file_list_include_end is set (which the legacy reader doesn't have): then it is
    // resolved like any other range (see PrepareMetadataImpl). A start or end that is not a
    // number is an error: read as 0, an end would mean the end of the video.
    bool include_end = spec.GetArgument<bool>("file_list_include_end");
    video_files_info_ = GetVideoFiles(file_root_, filenames_, has_labels, labels_, file_list_,
                                      /*skip_equal_start_end=*/!include_end,
                                      /*reject_malformed=*/true);
    DALI_ENFORCE(!video_files_info_.empty(), "No files were read.");

    file_list_opts_ = GetFileListOptions(spec);

    // Both feed the default step (stride_ * sequence_len_); zero would make the sample loop in
    // PrepareMetadataImpl never advance.
    DALI_ENFORCE(sequence_len_ >= 1,
                 make_string("sequence_length must be at least 1, got ", sequence_len_, "."));
    if (!uniform_sample_) {
      DALI_ENFORCE(stride_ > 0,
                   make_string("stride must be greater than 0, got ", stride_, "."));
      // Frame indices (and the sample's start_/end_) are int: make sure the sequence extent
      // (stride_ * sequence_len_, which is also the default step) fits, otherwise e.g. the
      // default step would wrap to 0 or a negative value and the sample loop in
      // PrepareMetadataImpl would never terminate.
      int full_seq_stride;
      const bool overflow = mul_overflow(full_seq_stride, stride_, sequence_len_);
      DALI_ENFORCE(!overflow,
                   make_string("stride * sequence_length must not exceed ",
                               std::numeric_limits<int>::max(), ", got ", stride_, " * ",
                               sequence_len_, "."));
      // `step` <= 0 (including the default, -1) means "use stride * sequence_length".
      if (step_ <= 0) {
        step_ = full_seq_stride;
      }
    }
    if (uniform_sample_) {
      if (spec.HasArgument("stride")) {
        DALI_WARN("uniform_sample=True: the `stride` argument is ignored.");
      }
      if (spec.HasArgument("step")) {
        DALI_WARN("uniform_sample=True: the `step` argument is ignored.");
      }
      if (spec.HasArgument("pad_mode") || spec.HasArgument("pad_sequences")) {
        DALI_WARN("uniform_sample=True: the `pad_mode` (or `pad_sequences`) argument is ignored. "
                  "Frames are repeated when sequence_length exceeds the number of available frames.");
      }
    }
  }

  void PrepareEmpty(Sample &sample) {
    sample = Sample();
  }

  void ReadSample(Sample &sample) override {
    sample = Sample(samples_[current_index_]);
    sample.planned = false;  // PlanBatch skips planned samples: also if refilled in place
    MoveToNextShard(++current_index_);
  }

  void Skip() override {
    MoveToNextShard(++current_index_);
  }

  const FrameIndex *FileIndex(const std::string &filename) const {
    auto it = indices_.find(filename);
    return it != indices_.end() ? it->second.get() : nullptr;
  }

  Index SizeImpl() override {
    return samples_.size();
  }

  /**
   * @brief Indexes the given distinct files, one record per file, in the same order.
   *
   * The indices are taken from (and added to) FrameIndexCache, which is thread-safe, so the files
   * can be indexed concurrently.
   *
   * Every error is fatal (the files whose codec is not supported are skipped before they are
   * indexed), so the files after the first one that fails are not needed: they are not started,
   * and their records are left empty. With several threads, some of them may have been started
   * already. The files before it are all indexed, so the error reported in the second phase is
   * that of the first failing file in the list, whatever the number of threads.
   */
  std::vector<VideoFileIndex> BuildFileIndices(const std::vector<std::string> &filenames) {
    std::vector<VideoFileIndex> results(filenames.size());
    const int num_workers = std::min<int>(num_threads_, filenames.size());
    // Starting the threads costs about a millisecond: more than it saves only for a few very
    // small files, while for longer ones the parallel build is faster already at a few files.
    const bool parallel = num_workers > 1;

    // Decided here, on the calling thread, before the files are indexed: the codec check of the
    // GPU decoder queries NVDEC of the current device (once per codec, cached per process), which
    // needs a current CUDA context; this thread has the device of the reader, the threads of the
    // pool have none. Then the indexing does not touch CUDA.
    const std::vector<AVCodecID> supported_codecs = FramesDecoderImpl::SupportedCodecs();

    std::atomic<size_t> first_error{filenames.size()};  // the lowest failing slot so far
    auto index_file = [&](size_t i) {
      if (i > first_error.load(std::memory_order_relaxed))
        return;  // a file before this one failed: the second phase does not get to this one
      results[i] = IndexVideoFile(filenames[i], image_type_, make_cspan(supported_codecs));
      if (results[i].error) {
        size_t prev = first_error.load(std::memory_order_relaxed);
        while (i < prev && !first_error.compare_exchange_weak(prev, i, std::memory_order_relaxed)) {
        }
      }
    };

    if (parallel) {
      // A transient pool, destroyed on return. The loader cannot use the pool of the pipeline:
      // this runs in the constructor of the operator or, with lazy_init, on the first use of the
      // reader. The threads need no device. The tasks write only to their own slot, and
      // IndexVideoFile does not throw.
      NewThreadPool pool(num_workers, std::nullopt, false, "VideoIndex");
      Job job;
      for (size_t i = 0; i < filenames.size(); ++i)
        job.AddTask([&index_file, i]() { index_file(i); });
      job.Run(pool, true);
    } else {
      for (size_t i = 0; i < filenames.size(); ++i)
        index_file(i);
    }
    return results;
  }

  /**
   * @brief Builds the list of samples of the reader, in two phases.
   *
   * 1. Every distinct file of the list is indexed once (see BuildFileIndices), possibly in
   *    parallel.
   * 2. The list is walked in order, sequentially. For every entry, the frame range is resolved
   *    (from `file_list`, if given) and the samples (or, with `uniform_sample`, the frame indices
   *    of the sample) are made from the index of its file. The entries that are not valid videos,
   *    whose codec is not supported or whose frame range is empty are skipped (with a warning,
   *    except for the invalid ones). An error that occurred while indexing is thrown here, so the
   *    one reported is that of the first failing file in the list, however many threads there are.
   *
   * Finally, the samples are shuffled (if `shuffle`) and the reader is set to the start of its
   * shard.
   */
  void PrepareMetadataImpl() override {
    LOG_LINE << "Starting PrepareMetadataImpl" << std::endl;
    // With lazy_init, this may run on any thread that asks for the size of the reader (e.g.
    // Pipeline::reader_meta before the first run): the codec checks of the GPU decoder query
    // NVDEC of the current device, which must be the reader's device, with its context current.
    DeviceGuard dg(std::is_same_v<Backend, GPUBackend> ? this->device_id_ : -1);
    samples_.clear();
    all_frame_idxs_.clear();
    if (uniform_sample_)
      all_frame_idxs_.reserve(video_files_info_.size());

    // Phase 1: index each distinct file once, in the order of first appearance in the list.
    std::vector<std::string> filenames;
    std::vector<size_t> file_slot(video_files_info_.size());
    {
      std::unordered_map<std::string, size_t> slots;
      for (size_t i = 0; i < video_files_info_.size(); ++i) {
        const std::string &filename = video_files_info_[i].filename;
        auto [it, inserted] = slots.try_emplace(filename, filenames.size());
        if (inserted)
          filenames.push_back(filename);
        file_slot[i] = it->second;
      }
    }
    std::vector<VideoFileIndex> file_indices = BuildFileIndices(filenames);

    // Phase 2: build the samples, in the order of the list.
    // For the error message when there are no samples: the entries that were skipped (with a
    // warning) and those that were too short for a whole sequence (without a warning).
    int64_t num_skipped = 0, num_too_short = 0;
    for (size_t i = 0; i < video_files_info_.size(); ++i) {
      auto& entry = video_files_info_[i];
      LOG_LINE << "Processing video file " << i << ": " << entry.filename << std::endl;
      const VideoFileIndex &file_index = file_indices[file_slot[i]];
      if (file_index.error)
        std::rethrow_exception(file_index.error);  // the first failing file, in the list order
      if (!file_index.valid) {
        ++num_skipped;
        continue;
      }
      if (!file_index.index) {
        // The codec is not supported: skipped, as with the decoder. The check is made again (its
        // result is cached) to warn here, once per entry and in the order of the list, not from
        // the indexing threads.
        FramesDecoderImpl::IsCodecSupported(file_index.codec_id);
        ++num_skipped;
        continue;
      }
      const FrameIndex &index = *file_index.index;
      indices_[entry.filename] = file_index.index;  // kept for the reader's lifetime
      int64_t num_frames = index.size();
      // The range is resolved in 64 bits, and stored in the (int) fields of the entry only once
      // it is within the frames of the video.
      int64_t start_frame = 0;
      int64_t end_frame = num_frames;
      LOG_LINE << "Total frames in video: " << num_frames << std::endl;
      if (entry.start != 0.0f || entry.end != 0.0f) {
        LOG_LINE << "Processing range [" << entry.start << ", " << entry.end
                 << "], file_list_format: " << make_string(file_list_opts_) << std::endl;
        switch (file_list_opts_.format) {
          case FileListFormat::kFrames: {
            double start = entry.start;
            double end = entry.end;
            if (start < 0)
              start += num_frames;  // Python-like negative index
            if (end <= 0)
              end += num_frames;  // Python-like negative index; 0 is the end of the video
            // The end frame is included also when it is given from the end of the video: with
            // `-1`, the last frame. For an end of 0, this only goes past the end, which is clamped.
            if (file_list_opts_.include_end)
              end += 1;
            if (start > num_frames) {
              // 15 significant digits, not make_string's 6: 4294967300 would print as 4.29497e+09.
              throw std::runtime_error(make_string(
                  std::setprecision(15), "The start frame ", entry.start,
                  " of the file_list entry for \"", entry.filename,
                  "\" is past the end of the video (", num_frames, " frames)."));
            }
            // Clamped before the conversion: the values may be too large for an integer.
            start = std::clamp(start, 0.0, static_cast<double>(num_frames));
            end = std::clamp(end, 0.0, static_cast<double>(num_frames));
            start_frame = file_list_opts_.round_start(start);
            end_frame = file_list_opts_.round_end(end);
            break;
          }
          case FileListFormat::kTimestamps: {
            // The times are relative to the first frame. Negative values (and an end of 0, or an
            // omitted one) count from the end of the video.
            const bool round_down_start = file_list_opts_.should_round_down_start();
            const bool round_down_end = file_list_opts_.should_round_down_end();
            const int64_t video_start = index[0].pts;  // the index is sorted by pts
            const int64_t video_end = index.EndPts();
            // Saturated: with pts close to the limits of int64_t, a huge start must still be past
            // the end, and a huge end must still be clamped to it.
            int64_t start_ts = av_sat_add64(
                entry.start < 0 ? video_end : video_start,
                SecondsToTimestamp(index.timebase, entry.start, round_down_start));
            const int64_t end_ticks = SecondsToTimestamp(index.timebase, entry.end, round_down_end);
            int64_t end_ts = av_sat_add64(entry.end <= 0 ? video_end : video_start, end_ticks);
            // Rounded up whatever the rounding: a start under a tick past the end is past it too.
            const int64_t start_ts_up = av_sat_add64(
                entry.start < 0 ? video_end : video_start,
                SecondsToTimestamp(index.timebase, entry.start, false));
            if (start_ts_up > video_end) {
              throw std::runtime_error(make_string(
                  std::setprecision(15), "The start time ", entry.start,
                  " s of the file_list entry for \"", entry.filename,
                  "\" is past the end of the video (",
                  TimestampToSeconds(index.timebase, video_end - video_start), " s)."));
            }
            start_frame = index.GetFrameIdxByTimestamp(start_ts, round_down_start);
            end_frame = index.GetFrameIdxByTimestamp(end_ts, round_down_end);
            // end_ticks is rounded, so it matches a frame's pts only when it is a whole number of
            // ticks. Frames can share that pts, and GetFrameIdxByTimestamp returns the first.
            const bool end_is_exact =
                SecondsToTimestamp(index.timebase, entry.end, !round_down_end) == end_ticks;
            while (file_list_opts_.include_end && end_is_exact && end_frame < num_frames &&
                   index[end_frame].pts == end_ts) {
              end_frame++;
            }
            break;
          }
          default:
            DALI_FAIL("Invalid file_list_format");
        }
        LOG_LINE << "Frame range after conversion: [" << start_frame << ", " << end_frame << "]"
                 << std::endl;
      }

      // Within [0, num_frames] already; clamped again so that the conversion to int is safe and
      // FramesDecoderBase::HandleBoundary can rely on it.
      entry.start_frame = static_cast<int>(std::clamp<int64_t>(start_frame, 0, num_frames));
      entry.end_frame = static_cast<int>(std::clamp<int64_t>(end_frame, 0, num_frames));

      if (entry.start_frame >= entry.end_frame) {
        DALI_WARN(make_string("Empty frame range [", entry.start_frame, ", ", entry.end_frame,
                              ") for file ", entry.filename, ". Skipping."));
        ++num_skipped;
        continue;
      }

      if (uniform_sample_) {
        int total_frames = entry.end_frame - entry.start_frame;
        VideoSampleDesc s(&entry, entry.start_frame, entry.end_frame, 1);
        all_frame_idxs_.emplace_back(sequence_len_);
        auto& idxs = all_frame_idxs_.back();
        for (int i = 0; i < sequence_len_; ++i) {
          double t = (sequence_len_ > 1) ? (double)i / (sequence_len_ - 1) : 0.0;
          idxs[i] = entry.start_frame + static_cast<int>(std::round(t * (total_frames - 1)));
        }
        // Moving a std::vector preserves data(), so this span remains valid even if
        // all_frame_idxs_ is reallocated later (inner vectors are moved, not copied).
        s.frame_idxs_ = make_cspan(idxs);
        LOG_LINE << "Adding uniform sample for " << entry.filename
                 << " with " << sequence_len_ << " frames" << std::endl;
        samples_.emplace_back(std::move(s));
      } else {
        const int64_t full_seq_stride = static_cast<int64_t>(stride_) * sequence_len_;
        // A sample ends full_seq_stride frames after its start, possibly past INT_MAX (its start
        // is a frame of the range, so the start itself fits in int).
        auto add_sample = [&](int64_t start) {
          const bool overflow = start + full_seq_stride > std::numeric_limits<int>::max();
          DALI_ENFORCE(!overflow,
                       make_string("Sequence starting at frame ", start, " of \"", entry.filename,
                                   "\" would end past frame ", std::numeric_limits<int>::max(),
                                   ", which exceeds the supported frame index range. Reduce "
                                   "stride or sequence_length."));
          samples_.emplace_back(&entry, static_cast<int>(start),
                                static_cast<int>(start + full_seq_stride), stride_);
        };
        // A sequence only needs its last frame to exist: it spans
        // (sequence_length - 1) * stride + 1 frames, not stride * sequence_length (as in the legacy
        // reader). The end of the sample (see add_sample) can be up to stride - 1 frames past the
        // last frame of the range, which the frames decoder does not read.
        const int64_t seq_span = static_cast<int64_t>(sequence_len_ - 1) * stride_ + 1;
        // int64: after the last sample, start + step_ can exceed INT_MAX.
        int64_t start = entry.start_frame;
        const size_t num_samples_before = samples_.size();
        for (; start + seq_span <= entry.end_frame; start += step_) {
          LOG_LINE << "Adding sample with start=" << start << ", end=" << start + full_seq_stride
                   << ", stride=" << stride_ << std::endl;
          add_sample(start);
        }

        // With padding, the sequences that do not fit are padded: there is a sample at every step
        // that remains in the range, as in the legacy reader, with fewer and fewer frames of the
        // range in each.
        if (boundary_type_ != boundary::BoundaryType::ISOLATED) {
          for (; start < entry.end_frame; start += step_) {
            LOG_LINE << "Adding padded sample starting at frame " << start
                     << ", end=" << entry.end_frame << ", stride=" << stride_ << std::endl;
            add_sample(start);
          }
        }
        // Only possible with pad_mode='none', when the range is shorter than seq_span.
        if (samples_.size() == num_samples_before)
          ++num_too_short;
      }
    }

    LOG_LINE << "Created " << samples_.size() << " total samples" << std::endl;

    // Without this check, the loader would report that there are fewer samples than shards,
    // which does not say why there are none.
    if (samples_.empty()) {
      auto entries = [](int64_t n) {
        return n == 1 ? make_string(n, " input file or frame range was")
                      : make_string(n, " input files or frame ranges were");
      };
      std::stringstream why;
      if (num_skipped > 0)
        why << entries(num_skipped) << " skipped (not a valid video, an unsupported codec or an "
            << "empty frame range; see the warnings above, if any)";
      if (num_too_short > 0)
        why << (num_skipped > 0 ? "; " : "") << entries(num_too_short)
            << " too short for a whole sequence: with pad_mode='none', sequence_length="
            << sequence_len_ << " and stride=" << stride_ << " need at least "
            << int64_t{sequence_len_ - 1} * stride_ + 1 << " frames";
      // The constructor throws when there are no files, and every file without a sample is
      // counted in one of the two
      assert(num_skipped + num_too_short == static_cast<int64_t>(video_files_info_.size()));
      if (why.str().empty())  // not reached (see the assert), but never an empty reason
        why << "no input file or frame range produced a sample";
      throw std::runtime_error(
          make_string("No samples could be built from the input: ", why.str(), "."));
    }

    if (shuffle_) {
      LOG_LINE << "Shuffling samples" << std::endl;
      // seeded with hardcoded value to get
      // the same sequence on every shard
      std::mt19937 g(kDaliDataloaderSeed);
      std::shuffle(std::begin(samples_), std::end(samples_), g);
    }

    // set the initial index for each shard
    Reset(true);
    LOG_LINE << "Finished PrepareMetadataImpl" << std::endl;
  }

  void Reset(bool wrap_to_shard) override {
    current_index_ = wrap_to_shard ? start_index(virtual_shard_id_, num_shards_, SizeImpl()) : 0;
  }

 protected:
  using Base = Loader<Backend, Sample, true>;
  using Base::shard_id_;
  using Base::virtual_shard_id_;
  using Base::num_shards_;
  using Base::stick_to_shard_;
  using Base::shuffle_;
  using Base::dont_use_mmap_;
  using Base::initial_buffer_fill_;
  using Base::copy_read_data_;
  using Base::read_ahead_;
  using Base::IsCheckpointingEnabled;
  using Base::PrepareEmptyTensor;
  using Base::MoveToNextShard;
  using Base::ShouldSkipImage;

  std::string file_root_;
  std::string file_list_;
  std::vector<std::string> filenames_;
  std::vector<int> labels_;

  Index current_index_ = 0;

  int sequence_len_;
  int stride_;
  int step_;
  DALIImageType image_type_;
  boundary::BoundaryType boundary_type_;
  bool uniform_sample_;
  int num_threads_;
  FileListOptions file_list_opts_;

  std::vector<VideoFileMeta> video_files_info_;
  // the frame indices of the valid files, built (or found in FrameIndexCache) by
  // PrepareMetadataImpl
  std::unordered_map<std::string, FrameIndexCache::IndexPtr> indices_;
  std::vector<std::vector<int>> all_frame_idxs_;  // owns frame index data; samples_ hold spans into these
  std::vector<VideoSampleDesc> samples_;
  CUDAStreamLease cuda_stream_;
};

// The labels output is produced for `filenames` with `labels`, and for `file_list` and
// `file_root`.
static bool HasLabelsOutput(const OpSpec &spec) {
  ValidateSourceArgs(spec);
  return spec.HasArgument("labels") || spec.HasArgument("file_list") ||
         spec.HasArgument("file_root");
}

// The outputs: video, [labels], [frame_num], [timestamps]
static int VideoReaderNumOutputs(const OpSpec &spec) {
  bool has_labels = HasLabelsOutput(spec);
  bool has_frame_num =
      ParseFrameNumPolicy(spec.GetArgument<std::string>("enable_frame_num")) !=
      FrameNumPolicy::None;
  return 1 + has_labels + has_frame_num + spec.GetArgument<bool>("enable_timestamps");
}

template <typename Backend>
class VideoReaderDecoder
    : public DataReader<Backend, VideoSample<Backend>, VideoSample<Backend>, true> {
 public:
  using FramesDecoderImpl =
      std::conditional_t<std::is_same_v<Backend, GPUBackend>, FramesDecoderGpu, FramesDecoderCpu>;
  using VideoLoaderImpl = VideoLoaderDecoder<Backend, FramesDecoderImpl>;
  using Base = DataReader<Backend, VideoSample<Backend>, VideoSample<Backend>, true>;
  using Base::curr_batch_producer_;
  using Base::GetCurrBatchSize;
  using Base::GetSample;
  using Base::loader_;
  using Base::Prefetch;
  using Base::prefetched_batch_queue_;

  explicit VideoReaderDecoder(const OpSpec &spec)
      : Base(spec),
        frame_num_policy_(ParseFrameNumPolicy(spec.GetArgument<std::string>("enable_frame_num"))),
        has_timestamps_(spec.GetArgument<bool>("enable_timestamps")),
        boundary_type_(GetReaderBoundaryType(spec)),
        image_type_(spec.GetArgument<DALIImageType>("image_type")) {
    // before InitLoader, which indexes every file unless lazy_init is set
    int num_decoders = spec.GetArgument<int>("num_decoders");
    DALI_ENFORCE(num_decoders >= 0,
                 make_string("num_decoders must not be negative, got ", num_decoders));
    // Test aid only: a lane's decoder that is not where the plan expects it fails the batch
    const char *strict_plans = std::getenv("DALI_VIDEO_READER_STRICT_PLANS");
    strict_plans_ = strict_plans && *strict_plans && std::string_view(strict_plans) != "0";
    loader_ = InitLoader<VideoLoaderImpl>(spec);
    this->SetInitialSnapshot();

    has_labels_ = HasLabelsOutput(spec);

    auto fill_values = spec.GetRepeatedArgument<int>("fill_value");
    fill_value_.clear();
    fill_value_.reserve(fill_values.size());
    for (auto value : fill_values) {
      DALI_ENFORCE(value >= 0 && value <= 255, "fill_value must be in range [0, 255]");
      fill_value_.push_back(static_cast<uint8_t>(value));
    }
    DALI_ENFORCE(fill_value_.size() >= 1, "fill_value must contain at least one value");

    if constexpr (std::is_same_v<Backend, GPUBackend>)
      use_streams_ = CanUseDecoderStreams();
    DALI_ENFORCE(image_type_ == DALI_RGB || image_type_ == DALI_YCbCr,
                 make_string("Invalid image_type: ", image_type_));

    InitLanes(spec);
  }

  ~VideoReaderDecoder() override {
    LOG_LINE << "VideoReaderDecoder destructor" << std::endl;
    cancel_ = true;  // the lanes skip the samples they have not started
    Base::StopPrefetchThread();  // a Prefetch in progress throws once its batch is done
    StopLanes();
    pending_.clear();  // the samples go back to the loader, which is still alive
    LOG_LINE << "VideoReaderDecoder destructor done" << std::endl;
  }

  /**
   * @brief Whether the GPU decoders decode on streams of their own: not with the driver versions
   * checked here, with which they decode on the default stream (with a warning, once).
   */
  static bool CanUseDecoderStreams() {
#if NVML_ENABLED
    auto nvml_handle = nvml::NvmlInstance::CreateNvmlInstance();
    static float driver_version = nvml::GetDriverVersion();
    if (driver_version > 460 && driver_version < 470.21) {
      DALI_WARN_ONCE("Warning: Decoding on a default stream. Performance may be affected.");
      return false;
    }
#else
    int driver_cuda_version = 0;
    CUDA_CALL(cuDriverGetVersion(&driver_cuda_version));
    if (driver_cuda_version >= 11030 && driver_cuda_version < 11040) {
      DALI_WARN_ONCE("Warning: Decoding on a default stream. Performance may be affected.");
      return false;
    }
#endif
    return true;
  }

  bool SetupImpl(std::vector<OutputDesc> &output_desc, const Workspace &ws) override {
    Base::SetupImpl(output_desc, ws);
    output_desc.reserve(4);
    int batch_size = GetCurrBatchSize();
    output_desc.push_back(VideoOutputDesc(ws));

    if (has_labels_) {
      TensorListShape<1> label_shape = uniform_list_shape<1>(batch_size, {1});
      output_desc.push_back({label_shape, DALI_INT32});
    }

    if (frame_num_policy_ == FrameNumPolicy::Scalar) {
      TensorListShape<1> frame_idx_shape = uniform_list_shape<1>(batch_size, {1});
      output_desc.push_back({frame_idx_shape, DALI_INT32});
    } else if (frame_num_policy_ == FrameNumPolicy::Sequence) {
      TensorListShape<1> frame_idx_shape(batch_size);
      for (int sample_id = 0; sample_id < batch_size; ++sample_id) {
        auto num_frames = GetSample(sample_id).data_.shape()[0];
        frame_idx_shape.set_tensor_shape(sample_id, {num_frames});
      }
      output_desc.push_back({frame_idx_shape, DALI_INT32});
    }

    if (has_timestamps_) {
      TensorListShape<1> timestamps_shape(batch_size);
      for (int sample_id = 0; sample_id < batch_size; ++sample_id) {
        auto &sample = GetSample(sample_id);
        auto num_frames = sample.data_.shape()[0];
        timestamps_shape.set_tensor_shape(sample_id, {num_frames});
      }
      output_desc.push_back({timestamps_shape, DALI_FLOAT64});
    }
    return true;
  }

  template <typename T>
  void OutputMetadata(Workspace &ws, int out_idx,
                      std::function<span<const T>(const VideoSample<Backend>&)> get_values) {
    auto &output = ws.Output<Backend>(out_idx);
    int batch_size = output.num_samples();
    DALI_ENFORCE(output.IsContiguousInMemory(), "Output must be contiguous in memory");
    auto output_as_tensor = output.AsTensor();

    auto copy_data = [&](T* data) {
      for (int sample_id = 0; sample_id < batch_size; ++sample_id)
        for (auto &elem : get_values(GetSample(sample_id)))
          *data++ = elem;
    };

    if constexpr (std::is_same_v<Backend, GPUBackend>) {
      auto data = mm::alloc_raw_async_unique<T, mm::memory_kind::pinned>(
        output_as_tensor.shape().num_elements(), nullptr, ws.stream());
      copy_data(data.get());
      CUDA_CALL(cudaMemcpyAsync(output_as_tensor.template mutable_data<T>(), data.get(),
                                output_as_tensor.shape().num_elements() * sizeof(T),
                                cudaMemcpyHostToDevice, ws.stream()));
    } else {
      copy_data(output_as_tensor.template mutable_data<T>());
    }
  }

  void RunImpl(Workspace &ws) override {
    OutputVideo(ws);

    // Copy optional metadata outputs
    int out_index = 1;
    if (has_labels_) {
      OutputMetadata<int32_t>(ws, out_index++, [](auto &s) {
        return make_cspan(&s.video_file_meta_->label, 1);
      });
    }
    if (frame_num_policy_ == FrameNumPolicy::Scalar) {
      OutputMetadata<int32_t>(ws, out_index++, [](auto &s) {
        return make_cspan(&s.start_, 1);
      });
    } else if (frame_num_policy_ == FrameNumPolicy::Sequence) {
      OutputMetadata<int32_t>(ws, out_index++, [](auto &s) {
        return make_cspan(s.frame_idx_);
      });
    }
    if (has_timestamps_) {
      OutputMetadata<double>(ws, out_index++, [](auto &s) {
        return make_cspan(s.timestamps_);
      });
    }
  }

  bool HasContiguousOutputs() const override {
    return true;
  }

  void Prefetch() override {
    DomainTimeRange tr(make_string("[DALI][VideoReaderDecoder] Prefetch #", curr_batch_producer_),
                       DomainTimeRange::kRed);
    auto &slot = prefetched_batch_queue_[curr_batch_producer_];
    slot.clear();  // first: a consumed batch's samples go back to the loader
    while (static_cast<int>(pending_.size()) <= decode_ahead_ && !read_failed_)
      StartBatch();
    auto batch = std::move(pending_.front());
    pending_.pop_front();
    WaitForBatch(*batch);  // after this, no lane uses the batch
    planned_now_ = std::max(planned_now_, batch->planned_end);
    if (cancel_)  // the reader is being destroyed: nothing is published any more
      throw std::runtime_error("The video reader is being destroyed.");
    if (auto error = FirstError(*batch)) {
      cancel_ = true;  // the lanes skip the batches after it
      std::rethrow_exception(error);
    }
    slot = std::move(batch->samples);
    if (this->IsCheckpointingEnabled())
      this->SaveLoaderSnapshot(batch->snapshot);
    LOG_LINE << "Prefetch done" << std::endl;
  }

 protected:
  /** Shape and type of the video output (0): those of the decoded samples. */
  virtual OutputDesc VideoOutputDesc(const Workspace &ws) {
    int batch_size = GetCurrBatchSize();
    TensorListShape<4> video_shape(batch_size);
    for (int sample_id = 0; sample_id < batch_size; ++sample_id) {
      auto &sample = GetSample(sample_id);
      video_shape.set_tensor_shape(sample_id, sample.data_.shape());
    }
    return {video_shape, DALI_UINT8};
  }

  /**
   * @brief Writes the decoded samples to the video output (0); override together with
   *        VideoOutputDesc.
   *
   * The samples are complete: the lanes synchronize their streams before a batch is published.
   */
  virtual void OutputVideo(Workspace &ws) {
    auto &video_output = ws.Output<Backend>(0);
    int batch_size = GetCurrBatchSize();

    video_output.SetLayout("FHWC");
    AccessOrder order = std::is_same_v<Backend, GPUBackend> ? ws.stream() : AccessOrder::host();
    for (int sample_id = 0; sample_id < batch_size; ++sample_id) {
      auto &sample = GetSample(sample_id);
      video_output.CopySample(sample_id, sample.data_, order);
    }
  }

 private:
  /**
   * @brief A sample to decode, with the frames it decodes (for planning only).
   */
  struct SampleTask {
    VideoSample<Backend> *sample = nullptr;
    int batch_idx = 0;  // first position of the sample in the batch
    int first = -1;     // smallest frame index decoded; -1 if none (padding only)
    int last = -1;      // largest frame index decoded; -1 if none
    int end = -1;       // where the sample leaves its decoder (see EndFrame)
    SmallVector<int, 32> frames;  // the frames the decoder seeks to, in order (see SampleFrames)
  };

  /**
   * @brief Where a lane's decoder is, as planned: its file (empty: no decoder) and the frame it
   * returns next (see Normalize).
   */
  struct LanePosition {
    std::string filename;
    int next_frame = -1;
  };

  /**
   * @brief Samples of one file that one decoder decodes in a row, without seeking.
   *
   * The filename and the index are those of its samples' file: they live as long as the batch.
   */
  struct DecodeRun {
    std::string_view filename;
    const FrameIndex *index = nullptr;  // the index of the file; not null
    // Indices into the batch's tasks, in decoding order: usually a few samples, up to the batch
    // size for consecutive samples of one file
    SmallVector<int, 4> tasks;
    int last = -1;      // largest frame index decoded; -1 if none
    int batch_idx = 0;  // the smallest position of its samples in the batch
  };

  /**
   * @brief An error of a sample, at its position in the batch (INT_MAX: of no sample), and the
   * lane that decoded it.
   */
  struct SampleError {
    int batch_idx;
    int lane;
    std::exception_ptr error;

    /**
     * @brief Keeps in `first` the error that comes first in the batch, `error` or `first` itself.
     * On a tie (only within a lane), the one recorded first is kept.
     */
    static void KeepFirst(std::optional<SampleError> &first, SampleError error) {
      if (!first || std::tie(error.batch_idx, error.lane) < std::tie(first->batch_idx, first->lane))
        first = std::move(error);
    }
  };

  // Which threads use a field of PendingBatch or DecodeLane:
  //   [P] the prefetch thread, which reads and plans the batches
  //   [D] the lanes' decode threads (with one lane, decoding runs on the prefetch thread)
  //   [M] both, under lanes_mutex_ (the prefetch thread reads them without it after WaitForBatch)
  // (InitLanes sets the lanes up before any thread starts.)

  /**
   * @brief A batch, from when it is read until it is published: its samples and their decoding.
   *
   * The untagged fields are written by the prefetch thread before it queues the batch, read by the
   * lanes, and taken back by the prefetch thread once lanes_left is 0.
   */
  struct PendingBatch {
    typename Base::BatchQueueElement samples;  // the lanes decode into them
    LoaderStateSnapshot snapshot;  // [P] the loader's state after reading the batch (checkpointing)
    std::vector<SampleTask> tasks;
    std::vector<DecodeRun> runs;
    std::vector<LanePlan> plans;  // the runs of each lane, in decoding order
    std::vector<LanePosition> lane_start;  // where the plan expects each lane's decoder
    std::exception_ptr error;  // [P] reading, planning or queuing the batch failed
    int lanes_left = 0;  // [M] the lanes that have yet to do their part
    int64_t planned_end = 0;  // [P] when every lane is done with it, on the planned clock
    // [M] the lanes' first error, by position in the batch, then by lane (whatever the timing)
    std::optional<SampleError> first_error;
    // [D] atomic, shared by the batch's lanes: the position of the first sample that failed so
    // far (max: none)
    std::atomic<int> first_error_idx{std::numeric_limits<int>::max()};
  };

  /**
   * @brief A decoder with its own thread (with more than one lane) and stream.
   *
   * A lane keeps its decoder while consecutive samples come from the same file (and while idle,
   * with more lanes than max_batch_size), so that they are decoded without seeking, and decodes
   * on its own stream, so that lanes do not wait for each other's work. Which samples a lane decodes is decided before decoding starts, from the
   * samples alone, so a decoder's history (and with it, the output) never depends on thread
   * timing. A lane does its parts of the batches in the order they are read.
   */
  struct DecodeLane {
    CUDAStreamLease stream;  // [D] GPU only; empty: the default stream
    std::unique_ptr<FramesDecoderImpl> decoder;  // [D] after `stream`: destroyed (and synced) first
    Tensor<Backend> constant_frame;  // [D]
    SmallVector<int, 32> frames;  // [D] scratch for DecodeSample
    // [P] where the decoder is once the lane is done with the batches planned so far: the plans
    // are made from it, not from the decoder
    LanePosition planned;
    // [P] when the lane is done with the batches planned so far, on the planned clock (see
    // planned_now_)
    int64_t planned_end = 0;
    // [D] a sample failed or was skipped since the lane last opened a decoder: the decoder may
    // not be where the plan expects it
    bool failed = false;
    std::deque<PendingBatch *> queue;  // [M] the batches to do, in order
    // With more than one lane: started by the prefetch thread, joined by StopLanes
    std::thread thread;
  };

  // PlanLanes' cost of opening or resetting a decoder (opening and probing the file, setting up a
  // new decoder), in pictures (see FramesDecoderBase::DecodeWork), on top of the pictures from the
  // keyframe. A run leaves the lane whose decoder holds its file only if another lane finishes
  // sooner even with this added: for a run starting at a keyframe, when that lane has more than
  // this much more work queued. A tuning constant that never changes the output; 16 was picked by
  // throughput on the video reader benchmark (32 and 64 were no better).
  static constexpr int64_t kOpenCost = 16;

  // GPU: the most decode lanes picked automatically per NVDEC engine. An engine decodes for several
  // sessions at once, so there can be more lanes than engines, which lets a batch be split evenly
  // (e.g. 8 lanes for 16 samples on 7 engines): no engine waits at the end of the batch while a few
  // lanes decode their extra samples. Each lane adds a decoder's surfaces to the memory used.
  static constexpr int kLanesPerEngine = 2;

  // SampleTask::end of a sample that decodes no frame: its decoder stays where it was
  static constexpr int kNoFrames = -2;

  /**
   * @brief A decoder's next frame as the planner sees it: CanReachWithoutSeek and resetting
   * decoders (see FramesDecoderBase::SeekFrame) treat any frame < 0 or >= num_frames as the end
   * of the file, so these are all -1.
   */
  static int Normalize(int next_frame, int num_frames) {
    return next_frame < 0 || next_frame >= num_frames ? -1 : next_frame;
  }

  /**
   * @brief Where decoding a sample leaves its decoder: after the largest frame it decodes
   * (Normalized), or kNoFrames.
   *
   * The task's frames are those DecodeFrames decodes, in [0, num_frames) and sorted (see
   * SampleFrames), and it decodes them in order, so that the largest one is read last.
   */
  static int EndFrame(const SampleTask &task, int num_frames) {
    return task.frames.empty() ? kNoFrames : Normalize(task.frames.back() + 1, num_frames);
  }

  /**
   * @brief Where a lane's decoder is once it decodes `runs` of `batch`, in order, from `pos`.
   */
  static LanePosition PredictEnd(const PendingBatch &batch, span<const int> runs,
                                 LanePosition pos) {
    for (int r : runs) {
      for (int t : batch.runs[r].tasks) {
        const auto &task = batch.tasks[t];
        const auto &filename = task.sample->video_file_meta_->filename;
        if (pos.filename != filename)
          pos = {filename, 0};  // a newly opened decoder
        if (task.end != kNoFrames)
          pos.next_frame = task.end;
      }
    }
    return pos;
  }

  /**
   * @brief Whether a lane's decoder is at `pos`.
   */
  static bool IsAt(DecodeLane &lane, const LanePosition &pos) {
    if (!lane.decoder)
      return pos.filename.empty();
    return lane.decoder->Filename() == pos.filename &&
           Normalize(lane.decoder->NextFrameIdx(), lane.decoder->NumFrames()) == pos.next_frame;
  }

  /**
   * @brief Checks that a lane's decoder is at `start`, where the plan of its batch expects it.
   *
   * The plans are made from where decoding the samples leaves the decoders, which is where they
   * are as long as they decode every frame they are asked for. If one is somewhere else, the lane
   * still decodes the right frames (decoding seeks from where the decoder is), only the plan may
   * be worse. With DALI_VIDEO_READER_STRICT_PLANS set (for tests), it is an error.
   */
  void CheckPlan(DecodeLane &lane, const LanePosition &start) {
    if (lane.failed || IsAt(lane, start))
      return;
    LOG_LINE << "The decoder of a lane is at "
             << (lane.decoder ? lane.decoder->Filename() : "no file") << ", frame "
             << (lane.decoder ? lane.decoder->NextFrameIdx() : -1) << "; planned: "
             << start.filename << ", frame " << start.next_frame << std::endl;
    if (strict_plans_)
      throw std::logic_error(make_string(
          "Internal error: a video decoder is not where the plan expects it, at frame ",
          start.next_frame, " of \"", start.filename, "\"; it is at frame ",
          lane.decoder ? lane.decoder->NextFrameIdx() : -1, " of \"",
          lane.decoder ? lane.decoder->Filename() : "", "\"."));
  }

  /**
   * @brief Number of decode lanes: num_decoders if set; otherwise num_threads, on the GPU capped
   * at kLanesPerEngine per NVDEC engine (one lane if the number of engines is unknown) and, if then
   * no more than the batch size, lowered to as few as decode a full batch in as many rounds (see
   * EvenSplitLanes). Never more than the samples decoded at once,
   * batch_size * (prefetch_queue_depth + 1): extra lanes take samples of the batches ahead.
   *
   * On the GPU, the lanes share the NVDEC engines, so fewer lanes cost little; on the CPU, each
   * lane decodes on a CPU, with its own libavcodec decoder and frame buffers, so fewer lanes than
   * num_threads would leave CPUs idle.
   */
  int NumLanes(const OpSpec &spec) {
    int batch_size = spec.GetArgument<int>("max_batch_size");
    // the batch being published and the ones decoded ahead
    int in_flight = batch_size * (spec.GetArgument<int>("prefetch_queue_depth") + 1);
    int lanes = spec.GetArgument<int>("num_decoders");
    if (lanes == 0) {
      lanes = spec.GetArgument<int>("num_threads");
      if constexpr (std::is_same_v<Backend, GPUBackend>) {
        int engines = FramesDecoderGpu::NumEngines(spec.GetArgument<int>("device_id"));
        lanes = std::min(lanes, engines > 0 ? kLanesPerEngine * engines : 1);
        if (lanes <= batch_size)
          return EvenSplitLanes(lanes, batch_size);
      }
      return std::min(lanes, in_flight);
    }
    lanes = std::min(lanes, in_flight);
    return std::max(lanes, 1);
  }

  void InitLanes(const OpSpec &spec) {
    lanes_.resize(NumLanes(spec));
    // With more lanes than max_batch_size, some lanes are idle in every batch by design: they keep
    // their decoders, so that a later batch can continue where they are. Otherwise, a lane is idle
    // only now and then, and releases its decoder (and its frame buffers).
    int batch_size = spec.GetArgument<int>("max_batch_size");
    release_idle_decoders_ = lanes_.size() > 1 && static_cast<int>(lanes_.size()) <= batch_size;
    // With more than one lane: prefetch_queue_depth batches are read and decoded ahead of the one
    // being published, so that a lane that is done with its part of a batch goes on to the next
    // one, instead of waiting for the slowest lane. Each holds one more batch of samples. The
    // loader has 2 * prefetch_queue_depth batches of samples: the batches published to the
    // prefetch queue (all but the one being produced) and the pending ones (the one being
    // produced and the ones ahead of it) take at most that many.
    decode_ahead_ = lanes_.size() > 1 ? spec.GetArgument<int>("prefetch_queue_depth") : 0;
    // CPU: the lanes' threads do not use the GPU (DeviceGuard does nothing)
    lane_device_id_ = std::is_same_v<Backend, GPUBackend> ? spec.GetArgument<int>("device_id")
                                                          : CPU_ONLY_DEVICE_ID;
    for (auto &lane : lanes_) {
      lane.constant_frame.set_pinned(std::is_same_v<Backend, GPUBackend>);
      if (use_streams_)
        lane.stream = CUDAStreamPool::instance().Get(lane_device_id_);
    }
  }

  /**
   * @brief Starts the lanes' threads, with more than one lane, unless they run already.
   */
  void StartLanes() {
    if (lanes_.size() == 1 || lanes_started_)
      return;
    for (int l = 0; l < static_cast<int>(lanes_.size()); l++)
      lanes_[l].thread = std::thread(&VideoReaderDecoder::LaneMain, this, l);
    lanes_started_ = true;
  }

  void StopLanes() {
    {
      std::lock_guard<std::mutex> lock(lanes_mutex_);
      stop_lanes_ = true;
    }
    lanes_cv_.notify_all();
    for (auto &lane : lanes_) {
      if (lane.thread.joinable())
        lane.thread.join();
    }
  }

  /**
   * @brief Reads the next batch, plans its decoding and queues it to the lanes.
   *
   * If reading or planning it fails, the batch fails when it is due, and no batch is read after
   * it.
   */
  void StartBatch() {
    pending_.push_back(std::make_unique<PendingBatch>());
    auto &batch = *pending_.back();
    try {
      this->ReadBatch(batch.samples);
      if (this->IsCheckpointingEnabled())
        batch.snapshot = loader_->GetStateSnapshot();
      StartLanes();
      PlanBatch(batch);
      AssignRuns(batch);
    } catch (...) {
      batch.error = std::current_exception();
      read_failed_ = true;
      return;
    }
    QueueBatch(batch);
  }

  /**
   * @brief The frame index of one of the reader's files (see VideoLoaderDecoder::FileIndex).
   */
  const FrameIndex *FileIndex(const std::string &filename) const {
    return static_cast<const VideoLoaderImpl &>(*loader_).FileIndex(filename);
  }

  /**
   * @brief Groups the batch's samples into runs: samples of one file that one decoder decodes in
   * a row without seeking.
   *
   * A sample repeated in the batch (pad_last_batch) is decoded once, and a sample planned in an
   * earlier batch (padding repeats the last sample, also in the next batch) is not decoded again.
   */
  void PlanBatch(PendingBatch &batch) {
    for (int i = 0; i < static_cast<int>(batch.samples.size()); i++) {
      auto &sample = *batch.samples[i];
      if (sample.planned)
        continue;
      sample.planned = true;
      const auto &filename = sample.video_file_meta_->filename;
      const FrameIndex *index = FileIndex(filename);
      if (!index)
        throw std::logic_error(
            make_string("Internal error: no frame index for \"", filename, "\"."));
      SampleTask task;
      task.sample = &sample;
      task.batch_idx = i;
      try {
        SampleFrames(task.frames, sample.frame_idxs_, sample.start_, sample.end_, sample.stride_,
                     boundary_type_, sample.video_file_meta_->start_frame,
                     sample.video_file_meta_->end_frame, index->size());
        task.end = EndFrame(task, index->size());
      } catch (...) {
        // An invalid sample is planned without frames: decoding it throws the same error, in its
        // lane, so that the batch reports the error of its first failing sample
        task.frames.clear();
        task.end = -1;
      }
      if (!task.frames.empty()) {
        task.first = task.frames.front();
        task.last = task.frames.back();
      }
      batch.tasks.push_back(std::move(task));
    }

    std::vector<int> order(batch.tasks.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      const auto &ta = batch.tasks[a], &tb = batch.tasks[b];
      const auto &fa = ta.sample->video_file_meta_->filename;
      const auto &fb = tb.sample->video_file_meta_->filename;
      return std::tie(fa, ta.first, ta.batch_idx) < std::tie(fb, tb.first, tb.batch_idx);
    });
    size_t file_runs = 0;  // the first run of the current file
    for (int t : order) {
      auto &task = batch.tasks[t];
      const auto &filename = task.sample->video_file_meta_->filename;
      if (batch.runs.empty() || batch.runs.back().filename != filename)
        file_runs = batch.runs.size();
      // join a run of the file that a decoder continues to this sample without seeking
      auto &runs = batch.runs;
      auto run = std::find_if(runs.begin() + file_runs, runs.end(), [&](const DecodeRun &r) {
        return task.first < 0 || CanReachWithoutSeek(*r.index, r.last + 1, task.first);
      });
      if (run != runs.end()) {
        run->tasks.push_back(t);
        run->last = std::max(run->last, task.last);
        run->batch_idx = std::min(run->batch_idx, task.batch_idx);
      } else {
        DecodeRun &new_run = runs.emplace_back();
        new_run.filename = filename;
        new_run.index = FileIndex(filename);
        new_run.tasks.push_back(t);
        new_run.last = task.last;
        new_run.batch_idx = task.batch_idx;
      }
    }
  }

  /**
   * @brief Assigns the runs to lanes (see PlanLanes), from where the lanes' earlier batches leave
   * their decoders. A lane without runs releases its decoder if release_idle_decoders_.
   */
  void AssignRuns(PendingBatch &batch) {
    std::vector<PlannedRun> runs;
    for (const auto &run : batch.runs) {
      runs.push_back({run.filename, run.index, run.batch_idx, {}});
      for (int t : run.tasks)
        runs.back().samples.push_back(make_cspan(batch.tasks[t].frames));
    }
    std::vector<LaneStart> starts(lanes_.size());
    for (size_t l = 0; l < lanes_.size(); l++) {
      const auto &pos = lanes_[l].planned;
      if (!pos.filename.empty()) {
        starts[l] = {pos.filename, FramesDecoderBase::PositionAt(*FileIndex(pos.filename),
                                                                 pos.next_frame)};
      }
      starts[l].backlog = std::max<int64_t>(lanes_[l].planned_end - planned_now_, 0);
    }
    PlanLanes(batch.plans, make_cspan(runs), make_cspan(starts), kOpenCost);
    // A lane starts its part of the batch once it is done with its earlier parts and the batch is
    // queued (now); the batch is published once every lane is done with it
    for (size_t l = 0; l < lanes_.size(); l++) {
      int64_t &end = lanes_[l].planned_end;
      end = std::max(end, planned_now_) + batch.plans[l].load;
      batch.planned_end = std::max(batch.planned_end, end);
    }
    batch.lane_start.resize(lanes_.size());
    for (size_t l = 0; l < lanes_.size(); l++) {
      auto &lane = lanes_[l];
      const auto &lane_runs = batch.plans[l].runs;
      batch.lane_start[l] = lane.planned;
      if (lane_runs.empty() && release_idle_decoders_)
        lane.planned = {};  // the lane releases its decoder (see DecodeLanePart)
      else
        lane.planned = PredictEnd(batch, make_cspan(lane_runs), std::move(lane.planned));
    }
  }

  /**
   * @brief Has the lanes decode the batch: on their threads, after the batches queued before it,
   * or here, with one lane.
   */
  void QueueBatch(PendingBatch &batch) {
    if (lanes_.size() == 1) {
      batch.lanes_left = 1;
      RunLanePart(0, batch);
      return;
    }
    {
      std::lock_guard<std::mutex> lock(lanes_mutex_);
      for (auto &lane : lanes_) {
        try {
          lane.queue.push_back(&batch);
        } catch (...) {
          batch.error = std::current_exception();
          break;
        }
        batch.lanes_left++;  // only the lanes that do their part
      }
    }
    lanes_cv_.notify_all();
  }

  /**
   * @brief Waits until no lane uses the batch any more.
   */
  void WaitForBatch(PendingBatch &batch) {
    std::unique_lock<std::mutex> lock(lanes_mutex_);
    batch_done_cv_.wait(lock, [&] { return batch.lanes_left == 0; });
  }

  /**
   * @brief The error a batch fails with: of reading or planning it, or of its first failing sample
   * (whatever the lanes' timing).
   */
  static std::exception_ptr FirstError(const PendingBatch &batch) {
    if (batch.error)
      return batch.error;
    return batch.first_error ? batch.first_error->error : nullptr;
  }

  void LaneMain(int lane_id) {
    // Nothing may throw out of a lane's thread: if setting it up fails, it fails its part of every
    // batch with that error
    std::exception_ptr setup_error;
    std::optional<DeviceGuard> device_guard;
    try {
      // The OS keeps 15 characters of a thread's name: the index goes first, so that it is kept
      SetThreadName(make_string("[DALI][VR", lane_id, "] decode lane").c_str());
      device_guard.emplace(lane_device_id_);
    } catch (...) {
      setup_error = std::current_exception();
    }
    auto &lane = lanes_[lane_id];
    std::unique_lock<std::mutex> lock(lanes_mutex_);
    for (;;) {
      lanes_cv_.wait(lock, [&] { return stop_lanes_ || !lane.queue.empty(); });
      if (lane.queue.empty())
        return;  // stopped
      PendingBatch *batch = lane.queue.front();
      lane.queue.pop_front();
      lock.unlock();
      RunLanePart(lane_id, *batch, setup_error);
      lock.lock();
    }
  }

  /**
   * @brief Does a lane's part of a batch, and records that it is done. Never throws: on a lane's
   * thread, that would end the process, and the batch would never be done. With `setup_error`
   * (the lane's thread could not be set up), the part fails with it.
   */
  void RunLanePart(int lane_id, PendingBatch &batch, std::exception_ptr setup_error = nullptr) {
    std::optional<SampleError> error;  // the lane's first
    std::exception_ptr failure = setup_error;  // of the lane's part, not of a sample
    if (!failure) {
      try {
        DecodeLanePart(lane_id, batch, error);
      } catch (...) {
        failure = std::current_exception();
      }
    }
    if (failure)
      SampleError::KeepFirst(error, {std::numeric_limits<int>::max(), lane_id, failure});
    std::lock_guard<std::mutex> lock(lanes_mutex_);
    if (error)
      SampleError::KeepFirst(batch.first_error, std::move(*error));
    if (--batch.lanes_left == 0)
      batch_done_cv_.notify_all();
  }

  /**
   * @brief Records that the sample at `batch_idx` of `batch` failed, for the lanes to skip the
   * samples after it (see DecodeLanePart).
   */
  static void NoteFailure(PendingBatch &batch, int batch_idx) {
    int first = batch.first_error_idx.load(std::memory_order_relaxed);
    while (batch_idx < first &&
           !batch.first_error_idx.compare_exchange_weak(first, batch_idx,
                                                        std::memory_order_relaxed)) {}
  }

  /**
   * @brief Decodes a lane's runs of a batch. `error` keeps the lane's first error (see
   * SampleError::KeepFirst): of a failing sample, of the lane's decoder not being where the plan
   * expects it (at the lane's first sample), or of syncing the lane's stream (of no sample).
   *
   * Once a sample of the batch has failed, in any lane, the samples after it in the batch are not
   * decoded: the batch fails, and none of them can be its first failing sample. The samples
   * before it still are, since one of them may fail too and is then the error reported.
   */
  void DecodeLanePart(int lane_id, PendingBatch &batch, std::optional<SampleError> &error) {
    auto &lane = lanes_[lane_id];
    const auto &plan = batch.plans[lane_id];
    if (plan.runs.empty()) {
      if (release_idle_decoders_)
        lane.decoder.reset();  // frees its frame buffers (an NVDEC decoder goes back to the
                               // NVDECCache, where any lane can reuse it)
      return;
    }
    DomainTimeRange tr(make_string("[DALI][VideoReaderDecoder] lane ", lane_id),
                       DomainTimeRange::kOrange);
    try {
      CheckPlan(lane, batch.lane_start[lane_id]);
    } catch (...) {
      int first_task = batch.runs[plan.runs[0]].tasks[0];
      SampleError::KeepFirst(
          error, {batch.tasks[first_task].batch_idx, lane_id, std::current_exception()});
      NoteFailure(batch, batch.tasks[first_task].batch_idx);
    }
    bool cancelled = false;
    for (size_t i = 0; i < plan.runs.size() && !cancelled; i++) {
      for (int t : batch.runs[plan.runs[i]].tasks) {
        if ((cancelled = cancel_))
          break;
        auto &task = batch.tasks[t];
        if (task.batch_idx > batch.first_error_idx.load(std::memory_order_relaxed)) {
          // Not decoded, but never read either: the batch fails, and no batch is published after
          // it. `planned` is left as it is: only the prefetch thread touches it, also while a
          // batch read ahead is planned with a sample that pad_last_batch repeats from this one.
          lane.failed = true;  // the decoder is not where the plan expects it
          continue;
        }
        try {
          DecodeSample(*task.sample, lane, *batch.runs[plan.runs[i]].index);
        } catch (...) {
          lane.decoder.reset();  // in an unknown state; its destructor waits for its stream
          lane.failed = true;
          SampleError::KeepFirst(error, {task.batch_idx, lane_id, std::current_exception()});
          NoteFailure(batch, task.batch_idx);
        }
      }
    }
    if constexpr (std::is_same_v<Backend, GPUBackend>) {
      // the samples are read on the workspace stream once the batch is consumed
      cudaStream_t stream = lane.stream ? lane.stream.get() : 0;
      if (!error) {
        try {
          CUDA_CALL(cudaStreamSynchronize(stream));
        } catch (...) {
          SampleError::KeepFirst(
              error, {std::numeric_limits<int>::max(), lane_id, std::current_exception()});
        }
      } else if (cudaStreamSynchronize(stream) != cudaSuccess) {
        (void)cudaGetLastError();  // already failing: report the sample's error
      }
    }
    LOG_LINE << "Lane " << lane_id << " planned " << plan.pictures << " pictures (load "
             << plan.load << ")" << std::endl;
  }

  /**
   * @brief Decodes one sample on a lane, reusing the lane's decoder if it has the same file.
   *
   * @param index the frame index of the sample's file that the batch was planned with
   */
  void DecodeSample(VideoSample<Backend> &sample, DecodeLane &lane, const FrameIndex &index) {
    const auto &filename = sample.video_file_meta_->filename;
    LOG_LINE << "Processing sample with filename " << filename << " and previous decoder "
             << lane.decoder.get() << " filename "
             << (lane.decoder ? lane.decoder->Filename() : "none") << std::endl;
    if (!lane.decoder || lane.decoder->Filename() != filename) {
      lane.decoder.reset();  // first: its frame buffers are freed before the new ones
      lane.failed = false;
      if constexpr (std::is_same_v<Backend, CPUBackend>) {
        lane.decoder = std::make_unique<FramesDecoderImpl>(filename, image_type_);
      } else {
        lane.decoder = std::make_unique<FramesDecoderImpl>(filename, lane.stream, image_type_);
      }
      auto &decoder = *lane.decoder;
      LOG_LINE << "Initialized decoder to " << decoder.Filename() << " ptr: " << &decoder
               << " num_frames: " << decoder.NumFrames() << std::endl;
      // the index the batch was planned with (the file is not indexed again, even if it changed)
      if (!decoder.HasIndex())
        decoder.SetIndex(index);
    } else {
      LOG_LINE << "Reusing decoder for " << lane.decoder->Filename() << " ptr: "
               << lane.decoder.get() << " num_frames: " << lane.decoder->NumFrames()
               << std::endl;
    }
    auto &decoder = *lane.decoder;
    DALI_ENFORCE(decoder.IsValid(), make_string("Invalid decoder for filename ", filename));

    // the frames of the sample, padded to its region of the file (the same as the planner's)
    auto &frames = lane.frames;
    RegionFrames(frames, sample.frame_idxs_, sample.start_, sample.end_, sample.stride_,
                 boundary_type_, sample.video_file_meta_->start_frame,
                 sample.video_file_meta_->end_frame);
    int64_t num_frames = frames.size();
    sample.data_.Resize(
        {num_frames, decoder.Height(), decoder.Width(), decoder.Channels()}, DALI_UINT8);
    sample.data_.SetSourceInfo(decoder.Filename());
    sample.data_.SetLayout("FHWC");

    const uint8_t *constant_frame =
        boundary_type_ == boundary::BoundaryType::CONSTANT ?
            ConstantFrame(lane.constant_frame, decoder.FrameShape(), make_cspan(fill_value_),
                          lane.stream, true) :
            nullptr;
    if (has_timestamps_) {
      sample.timestamps_.resize(num_frames);
    } else {
      sample.timestamps_.clear();
    }
    if (frame_num_policy_ == FrameNumPolicy::Sequence) {
      sample.frame_idx_.assign(frames.begin(), frames.end());
    } else {
      sample.frame_idx_.clear();
    }
    LOG_LINE << "Decoding frames num_frames=" << num_frames << ", start=" << sample.start_
             << ", end=" << sample.end_ << ", stride=" << sample.stride_
             << ", uniform=" << !sample.frame_idxs_.empty()
             << ", filename=" << sample.video_file_meta_->filename
             << ", label=" << sample.video_file_meta_->label
             << ", roi_start=" << sample.video_file_meta_->start_frame
             << ", roi_end=" << sample.video_file_meta_->end_frame
             << ", boundary_type=" << to_string(boundary_type_) << std::endl;
    decoder.DecodeFrames(sample.data_.template mutable_data<uint8_t>(), make_cspan(frames),
                         boundary_type_, constant_frame, make_span(sample.timestamps_));
    LOG_LINE << "Decoding frames done" << std::endl;
  }

  FrameNumPolicy frame_num_policy_;
  bool has_timestamps_;
  boundary::BoundaryType boundary_type_;
  DALIImageType image_type_;
  std::vector<uint8_t> fill_value_;
  bool has_labels_ = false;
  bool strict_plans_ = false;  // see CheckPlan

  bool use_streams_ = false;  // GPU: a stream per lane (false: the default stream, old drivers)
  std::vector<DecodeLane> lanes_;
  int lane_device_id_ = CPU_ONLY_DEVICE_ID;  // the device of the lanes' threads
  bool lanes_started_ = false;
  std::mutex lanes_mutex_;
  std::condition_variable lanes_cv_;  // a lane's queue or stop_lanes_ changed
  std::condition_variable batch_done_cv_;  // a batch's lanes_left reached 0
  bool stop_lanes_ = false;  // guarded by lanes_mutex_
  // The batches read, and queued to the lanes, that are not published yet, in reading order
  std::deque<std::unique_ptr<PendingBatch>> pending_;
  bool release_idle_decoders_ = false;  // see InitLanes
  int decode_ahead_ = 0;  // the batches read and decoded ahead of the one being published
  // [P] On a clock of the lanes' planned work (LanePlan::load): when the last batch published was
  // done. A batch is queued then, so a lane's backlog is the planned work it has left at that
  // point: at most its parts of the batches still pending, none if it was idle. (A slow consumer
  // only makes the real backlog smaller.)
  int64_t planned_now_ = 0;
  bool read_failed_ = false;  // reading or planning a batch failed: no batch is read after it
  // Set by the destructor, or by Prefetch when a batch fails: the lanes skip the samples they have
  // not started, and Prefetch publishes nothing more
  std::atomic<bool> cancel_{false};
};

DALI_SCHEMA(experimental__readers__Video)
    .DocStr(R"code(Loads and decodes video files from disk.

The operator supports most common video container formats using libavformat (FFmpeg).
MPEG program streams (``.mpg``, ``.vob``) are not supported: such files are skipped with a warning.
Remux them to another container, for example with ``ffmpeg -i in.mpg -c copy out.mp4``.
The operator utilizes either libavcodec (FFmpeg) or NVIDIA Video Codec SDK (NVDEC) for decoding the frames.

The following video codecs are supported by both CPU and GPU backends:

* VP8
* VP9
* MJPEG

The following codecs are supported by the GPU backend only:

* AV1
* MPEG-4
* H.264/AVC
* H.265/HEVC

The samples of a batch are decoded in parallel by several decoders, see `num_decoders`.
Consecutive samples of one file that can be decoded without seeking are decoded by the same
decoder, one after another. Every decoder has its own frame buffers, so the memory used grows with
the number of decoders. With more than one decoder, the decoders that are done with their part
of a batch start on the next ones: ``prefetch_queue_depth`` batches are decoded ahead of the one
being returned, so up to ``prefetch_queue_depth`` more batches of decoded samples are held in memory
(host memory for the CPU backend).

Raising ``prefetch_queue_depth`` (default 1) keeps the decoders busy: a decoder that is done
starts on a later batch instead of waiting for the slowest one. This needs more than one decoder
(see `num_decoders`): with one decoder, no batch is decoded ahead. It helps most with consecutive samples of a file
read in order and with small batches; with large batches, the gain is smaller. Each extra batch
ahead holds one more batch of decoded frames (``batch_size * sequence_length`` frames) in memory.

The outputs of the operator are: video, [labels], [frame_num], [timestamps].

* ``video``: A sequence of frames with shape ``(F, H, W, C)`` where ``F`` is the number of frames in the sequence
  (can vary between samples), ``H`` is the frame height in pixels, ``W`` is the frame width in pixels, and ``C`` is
  the number of color channels.
* ``labels``: Label associated with the sample. Only available when using ``labels`` with ``filenames``, or when
  using ``file_list`` or ``file_root``.
* ``frame_num``: Frame number information. Shape and content depend on ``enable_frame_num``:

  * ``"scalar"`` or ``True``: Index of the first frame in the decoded sequence, shape ``(1,)``.
  * ``"sequence"``: Frame index of each decoded frame, shape ``(F,)``. Padded frames (e.g. when
    using ``pad_mode='constant'``) have index ``-1``.
* ``timestamps``: Time in seconds of each frame in the sequence. Only available when ``enable_timestamps=True``.

The ``video`` output is ``uint8``, with values in ``[0, 255]``.
``fn.cast(video, dtype=types.FLOAT)`` gives the same values as ``float``, and ``video / 255``
gives values in ``[0, 1]``.

Videos tagged as BT.709 are converted to RGB with the BT.709 matrix, and other videos with BT.601.
The number of frames of a video is the number of frames in its stream. For H.264 and HEVC with
``device='gpu'``, the frames have the size of the picture in the stream, which can differ from the
size declared by the container when the stream crops the picture.

Empty ``filenames``, ``file_root`` or ``file_list``, and ``labels=[]``, are errors: omit the
argument instead, or pass ``labels=list(range(len(filenames)))``.
)code")
    .NumInput(0)
    .OutputFn(VideoReaderNumOutputs)
    .AddOptionalArg("filenames",
                    R"code(Absolute paths to the video files to load.

Remote files can be specified with URLs, e.g. ``s3://bucket/video.mp4`` or
``gs://bucket/video.mp4``.

This option is mutually exclusive with `file_root` and `file_list`.)code",
                    std::vector<std::string>{})
    .AddOptionalArg("file_root",
                    R"code(Path to a directory that contains the data files.

The files are expected in subdirectories of `file_root`, one per label.

Remote directories can be specified with URLs, e.g. ``s3://bucket/videos`` or
``gs://bucket/videos``.

This option is mutually exclusive with `filenames` and `file_list`.)code",
                    std::string())
    .AddOptionalArg("file_list",
                    R"code(Path to the file with a list of ``file label [start [end]]`` values.

``start`` and ``end`` are optional and can be used to specify the start and end of the video to load.
The values can be interpreted differently depending on the ``file_list_format``. A ``start`` or
``end`` that is given but is not a number is an error.

The ``file`` can be a remote URL, e.g. ``s3://bucket/video.mp4`` or ``gs://bucket/video.mp4``.

This option is mutually exclusive with `filenames` and `file_root`.)code",
                    std::string())
    .AddOptionalArg("file_list_format",
        R"code(How to interpret start/end values in file_list:

* ``frames``: Use exact frame numbers (0-based). A fractional frame number is rounded according
  to `file_list_rounding`.
* ``timestamps``: Use timestamps in seconds, relative to the first frame of the video.

Negative start and end values count from the end of the video, and an end of 0 (or an omitted
end) is the end of the video. An end past the end of the video is clamped to the end, and a start
before the first frame is clamped to the first frame. A start past the end of the video is an
error, and any other range that is empty once rounded (see `file_list_rounding`) is skipped with a
warning.

An entry whose start equals its end is skipped with a warning, unless `file_list_include_end` is
set: then it is resolved like any other range.
In the ``frames`` format, equal whole frame numbers inside the video select that one frame
(``10 10``, or ``-1 -1`` for the last frame), and fractional ones are rounded as set by
`file_list_rounding`, so they can select two frames or none. In the ``timestamps`` format, a time
exactly on the timestamp of a frame (a whole number of ticks of the stream's time base) selects
every frame with that timestamp, and any other time selects at most one frame, depending on the
rounding. ``0 0`` reads the whole video, since an end of 0 is the end of the video.

Default: ``timestamps``.)code",
        "timestamps")
    .AddOptionalArg("file_list_rounding",
        R"code(How to handle non-exact frame matches:

* ``start_down_end_up`` (default): Round start down and end up
* ``start_up_end_down``: Round start up and end down
* ``all_up``: Round both up
* ``all_down``: Round both down)code",
        "start_down_end_up")
    .AddOptionalArg("file_list_include_end",
        R"code(If true, the end frame of a ``file_list`` entry is part of its range. Default: false,
which makes the end exclusive, as the end of a Python range.

In the ``frames`` format, the range ends at ``end + 1``. In the ``timestamps`` format, every frame
whose timestamp is exactly ``end`` is included, if there is any (several frames can share a
timestamp).)code",
        false)
    .AddOptionalArg<vector<int>>("labels", R"(Labels associated with the files listed in
`filenames` argument, one per file. If not provided, no labels will be yielded.

This argument is valid only together with `filenames`. `file_root` and `file_list` provide
their own labels, so combining either of them with `labels` is an error.)",
                                 nullptr)
    .AddArg("sequence_length", R"code(Frames to load per sequence. Must be at least 1.)code",
            DALI_INT32)
    .AddOptionalArg("enable_frame_num",
                    R"code(Determines what frame number information is returned as an additional output.

* ``"none"`` or ``False`` (default): No frame number output.
* ``"scalar"`` or ``True``: Returns the index of the first frame in the decoded sequence, shape ``(1,)``.
* ``"sequence"``: Returns the frame index of each decoded frame, shape ``(F,)``. For padded
  frames (e.g. when using ``pad_mode='constant'``), the index is ``-1``.)code",
                    std::string("none"))
    .AddOptionalArg("enable_timestamps",
                    R"code(If set, returns the timestamp of the frames in the decoded sequence
as an additional output.)code",
                    false)
    .AddOptionalArg("step",
                    R"code(Frame interval between each sequence.

When the value is less than or equal to 0, `step` is set to `stride * sequence_length`.)code",
                    -1)
    .AddOptionalArg("stride", R"code(Distance between consecutive frames in the sequence.

Must be at least 1, and ``stride * sequence_length`` must not exceed ``2**31 - 1``. Both
conditions are not checked when ``uniform_sample`` is True, which ignores the stride.)code", 1u,
                    false)
    .AddOptionalArg("uniform_sample",
        R"code(If set to True, uniformly samples ``sequence_length`` frames from the full video
(or from the video range defined by ``file_list``), regardless of the video length.

The sampled frame indices correspond to ``numpy.linspace(start, end-1, sequence_length)``
rounded to the nearest integer using ``floor(x + 0.5)`` (rounds half away from zero,
matching C++ ``std::round`` — not NumPy's default banker's rounding).

If ``sequence_length`` exceeds the number of frames in the video, frames are repeated
rather than padded. For example, sampling 5 frames from a 3-frame video yields indices
``[0, 1, 1, 2, 2]``. A single-frame video always produces a sequence of identical frames.

When enabled, each video file produces exactly one sample per epoch.
The ``stride``, ``step``, and ``pad_mode`` arguments are ignored.)code",
        false)
    .AddOptionalArg<std::string>(
        "pad_mode",
        R"code(How to handle videos with insufficient frames when using start_frame/sequence_length/stride:

* ``'none'``: No padding: a sequence that would extend past the last frame is not returned, so
  every sample has exactly ``sequence_length`` frames: ABC -> (dropped). A sequence spans
  ``(sequence_length - 1) * stride + 1`` frames from its first one, so with ``stride=3`` a
  sequence of 4 needs 10 frames: 0, 3, 6 and 9.
* ``'constant'``: Pad with a fixed value (specified by ``fill_value``): ABC -> ABCPPP
* ``'edge'`` or ``'repeat'``: Repeat the last valid frame: ABC -> ABCCCC
* ``'reflect_1001'`` or ``'symmetric'``: Reflect padding, including the last element: ABC -> ABCCBA
* ``'reflect_101'`` or ``'reflect'``: Reflect padding, not including the last element: ABC -> ABCBA

A sequence only needs its last frame to exist, so a sequence of ``sequence_length`` frames with the
given ``stride`` fits in ``(sequence_length - 1) * stride + 1`` frames. With padding, a sample starts
at every ``step`` position of the video (or of its ``file_list`` range), so the last ones hold
fewer frames of the video than ``sequence_length``.

Not relevant when using ``frames`` argument.)code",
        "none", true)
    .AddOptionalArg("pad_sequences",
        R"code(Allows creation of incomplete sequences if there is an insufficient number
of frames at the very end of the video.)code", false)
    .DeprecateArg("pad_sequences", "2.6", false,
        R"code(Use `pad_mode` instead: ``pad_sequences=True`` is ``pad_mode='constant'``, and
``pad_sequences=False`` is ``pad_mode='none'``.)code")
    .AddOptionalArg("file_list_frame_num",
        R"code(Interpret the start and end values of `file_list` as frame numbers, not as
timestamps.)code", false)
    .DeprecateArg("file_list_frame_num", "2.6", false,
        R"code(Use `file_list_format` instead: ``file_list_frame_num=True`` is
``file_list_format='frames'``, and ``False`` is ``file_list_format='timestamps'``.)code")
    .AddOptionalArg<bool>("file_list_include_preceding_frame",
        R"code(Changes how the start and end timestamps of `file_list` are translated to frame
numbers.)code", nullptr)
    .DeprecateArg("file_list_include_preceding_frame", "2.6", false,
        R"code(Use `file_list_rounding` instead: ``file_list_include_preceding_frame=True`` is
``file_list_rounding='start_down_end_up'``, and ``False`` is ``'start_up_end_down'``. Leaving both
out gives the default of `file_list_rounding`, ``'start_down_end_up'``. This holds up to float
precision: the legacy ``readers.video`` rounds single-precision times, so there a time exactly on a
frame can select one frame more or less.)code")
    .AddOptionalArg("skip_vfr_check", R"code(Skips the check for variable frame rate videos.)code",
                    false)
    .DeprecateArg("skip_vfr_check", "2.6", true,
        R"code(The argument `skip_vfr_check` has no effect: this operator reads variable frame
rate videos.)code")
    .AddOptionalArg("channels", R"code(Number of channels.)code", 3)
    .DeprecateArg("channels", "2.6", true,
        R"code(The argument `channels` has no effect: the output always has 3 channels (see
`image_type`).)code")
    .AddOptionalArg("additional_decode_surfaces",
        R"code(Additional decode surfaces to use beyond the minimum required.)code", 2)
    .DeprecateArg("additional_decode_surfaces", "2.6", true,
        R"code(The argument `additional_decode_surfaces` has no effect: this operator manages the
decode surfaces itself (see `num_decoders`).)code")
    .AddOptionalArg("fill_value",
                    R"code(Value(s) used to pad missing frames when ``pad_mode='constant'``.

Each value must be in range [0, 255].
If a single value is provided, it will be used for all channels.
Otherwise, the number of values must match the number of channels in the video.)code",
                    std::vector<int>{
                        0,
                    })
    .AddOptionalArg("num_decoders",
                    R"code(Number of decoders that decode the samples of a batch in parallel.

* ``0`` (default): Picked automatically: on the GPU, up to two decoders per NVDEC engine of the
  device (one decoder if the number of engines is unknown), on the CPU, one decoder per thread;
  in both cases, no more than ``num_threads``. On the GPU, if that is no more than
  ``max_batch_size``, it is lowered to the fewest decoders that decode a full batch in as many
  rounds: for example, 16 samples take 3 rounds on 7 decoders, as on 6.
* A positive value sets the number of decoders.

The number of decoders is never more than the samples decoded at once,
``max_batch_size * (prefetch_queue_depth + 1)``, since extra decoders would be idle. Decoders
beyond ``max_batch_size`` take samples of the batches decoded ahead: e.g. with
``max_batch_size=1`` and ``prefetch_queue_depth=3``, up to 4 decoders read one video. Every
decoder has its own frame buffers, so the memory used grows with the number of decoders. On the
CPU, the decoders run on the reader's own threads (one per decoder), alongside the
``num_threads`` threads that run the pipeline's other CPU operators, and each keeps its frame
buffers in host memory: with a large ``num_threads``, set ``num_decoders`` to limit the threads and
the memory the reader uses.)code",
                    0)
    .AddOptionalArg("image_type", R"(The color space of the output frames (RGB or YCbCr).

YCbCr output contains the decoded samples upsampled to 4:4:4, in the color range and matrix of
the stream (usually limited range); RGB output is full range.)",
                    DALI_RGB)
    .AddParent("LoaderBase")
    .OutputNDim(0, 4)
    .OutputDType(0, DALI_UINT8)
    .OutputLayout(0, "FHWC");


DALI_REGISTER_OPERATOR(experimental__readers__Video, VideoReaderDecoder<CPUBackend>, CPU);
DALI_REGISTER_OPERATOR(experimental__readers__Video, VideoReaderDecoder<GPUBackend>, GPU);


/**
 * @brief experimental.readers.video_resize: resizes the decoded samples into the output instead of
 *        copying them (see its schema).
 */
template <typename Backend>
class VideoReaderResize : public VideoReaderDecoder<Backend>, protected ResizeBase<Backend> {
 public:
  using Reader = VideoReaderDecoder<Backend>;
  using Reader::GetCurrBatchSize;
  using Reader::GetSample;

  explicit VideoReaderResize(const OpSpec &spec) : Reader(spec), ResizeBase<Backend>(spec) {
    if constexpr (std::is_same_v<Backend, GPUBackend>) {
      this->InitializeGPU(spec.GetArgument<int>("minibatch_size"),
                          spec.GetArgument<int64_t>("temp_buffer_hint"));
    } else {
      this->InitializeCPU(spec.GetArgument<int>("num_threads"));
    }
  }

 protected:
  OutputDesc VideoOutputDesc(const Workspace &ws) override {
    OutputDesc decoded = Reader::VideoOutputDesc(ws);
    const OpSpec &spec = this->spec_;
    int batch_size = decoded.shape.num_samples();
    resize_attr_.PrepareResizeParams(spec, ws, decoded.shape, "FHWC");
    int spatial_ndim = resize_attr_.spatial_ndim_;
    int first_spatial_dim = resize_attr_.first_spatial_dim_;
    resample_params_.resize(batch_size * spatial_ndim);
    resampling_attr_.PrepareFilterParams(spec, ws, batch_size);
    resampling_attr_.GetResamplingParams(make_span(resample_params_),
                                         make_cspan(resize_attr_.params_));

    OutputDesc resized;
    resized.type = resampling_attr_.GetOutputType(decoded.type);
    this->SetupResize(resized.shape, resized.type, decoded.shape, decoded.type,
                      make_cspan(resample_params_), spatial_ndim, first_spatial_dim);
    return resized;
  }

  void OutputVideo(Workspace &ws) override {
    auto &video_output = ws.Output<Backend>(0);
    int batch_size = GetCurrBatchSize();
    video_output.SetLayout("FHWC");

    // Shares the decoded buffers (no copy); they outlive the queued resize just as they did the
    // copy.
    AccessOrder order = std::is_same_v<Backend, GPUBackend> ? ws.stream() : AccessOrder::host();
    TensorList<Backend> decoded;
    decoded.SetupLike(GetSample(0).data_);
    decoded.set_order(order);
    decoded.SetSize(batch_size);
    for (int sample_id = 0; sample_id < batch_size; ++sample_id)
      decoded.SetSample(sample_id, GetSample(sample_id).data_);

    this->RunResize(ws, video_output, decoded);
    // the metadata (source info) of the decoded samples, as a copy would set it
    for (int sample_id = 0; sample_id < batch_size; ++sample_id)
      video_output.SetMeta(sample_id, GetSample(sample_id).data_.GetMeta());
  }

 private:
  ResizeAttr resize_attr_;
  ResamplingFilterAttr resampling_attr_;
  std::vector<kernels::ResamplingParams> resample_params_;
};

DALI_SCHEMA(experimental__readers__VideoResize)
    .DocStr(R"code(Loads, decodes and resizes video files.

This is the ``experimental.readers.video`` reader with a built-in resize: its output is the same as
that of ``experimental.readers.video`` followed by ``resize`` with the same resize arguments (on the
same backend), but the decoded sequences are resized straight into the output, without being
copied there first. The resize arguments are those of ``resize``, and apply to every frame of a
sequence.

See ``experimental.readers.video`` for the supported containers and codecs, the reading arguments
and the outputs: video, [labels], [frame_num], [timestamps]. The ``video`` output has the shape
``(F, H, W, C)``, with ``H`` and ``W`` being the resized frame size. Its type is ``uint8``, unless
`dtype` is set to ``float``. The values are not normalized: the decoded frames are in
``[0, 255]`` (multiply the output by ``1 / 255`` for ``[0, 1]``).
)code")
    .NumInput(0)
    .OutputFn(VideoReaderNumOutputs)
    .AddParent("experimental__readers__Video")
    .AddParent("ResizeAttr")
    .AddParent("ResamplingFilterAttr")
    .OutputDType(0, [](const OpSpec &spec) -> std::optional<DALIDataType> {
      DALIDataType dtype;
      if (spec.TryGetArgument(dtype, "dtype") && dtype != DALI_NO_TYPE)
        return dtype;
      return DALI_UINT8;
    });

DALI_REGISTER_OPERATOR(experimental__readers__VideoResize, VideoReaderResize<CPUBackend>, CPU);
DALI_REGISTER_OPERATOR(experimental__readers__VideoResize, VideoReaderResize<GPUBackend>, GPU);

}  // namespace dali
