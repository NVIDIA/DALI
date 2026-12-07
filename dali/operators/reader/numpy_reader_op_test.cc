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

#include <gtest/gtest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#include "dali/operators/reader/numpy_reader_op.h"
#include "dali/pipeline/util/thread_pool.h"
#include "dali/util/numpy.h"

namespace dali {
namespace {

constexpr size_t kAlignment = 4096;
constexpr size_t kChunkSize = 4 * kAlignment;
// Where np.save puts the payload of the arrays used here: it pads the header to a multiple of
// 64 bytes, not to the O_DIRECT alignment.
constexpr size_t kNpSaveDataOffset = 128;

uint8_t PayloadByte(size_t i) {
  return static_cast<uint8_t>(i % 251 + 1);  // never 0, to tell it from a hole or zeroed memory
}

// A NumPy file holding a 1D uint8 array of `payload_len` bytes, starting at `data_offset`.
std::vector<uint8_t> MakeNpy(size_t data_offset, size_t payload_len) {
  std::string header("\x93NUMPY\x01\x00", 8);
  size_t header_len = data_offset - header.size() - 2;
  header += static_cast<char>(header_len & 0xff);
  header += static_cast<char>(header_len >> 8);
  header += make_string("{'descr': '|u1', 'fortran_order': False, 'shape': (",
                        payload_len, ",), }");
  DALI_ENFORCE(header.size() < data_offset, "The header does not fit before the payload.");
  header.append(data_offset - 1 - header.size(), ' ');
  header += '\n';
  std::vector<uint8_t> file(header.begin(), header.end());
  for (size_t i = 0; i < payload_len; i++)
    file.push_back(PayloadByte(i));
  return file;
}

/**
 * The payload of a NumPy file is validated against the file size when the sample is loaded, but
 * it is read with O_DIRECT later. The file can shrink in between; the reads must then fail rather
 * than leave a part of the (uninitialized) output buffer unfilled.
 *
 * The parameters are the offset of the payload in the file and its length.
 */
class NumpyODirectReadTest : public ::testing::TestWithParam<std::tuple<size_t, size_t>> {
 protected:
  void SetUp() override {
    std::tie(data_offset_, payload_len_) = GetParam();
    path_ = (std::filesystem::temp_directory_path() / "dali-numpy-odirect-XXXXXX").string();
    mode_t old_mask = umask(S_IRWXG | S_IRWXO);  // restrict the temp file to the owner
    fd_ = mkstemp(path_.data());
    umask(old_mask);
    ASSERT_GE(fd_, 0) << std::strerror(errno);
    int probe = open(path_.c_str(), O_RDONLY | O_DIRECT);
    if (probe < 0)
      GTEST_SKIP() << "O_DIRECT is not supported for " << path_ << ": " << std::strerror(errno);
    close(probe);
  }

  void TearDown() override {
    if (fd_ >= 0) {
      close(fd_);
      unlink(path_.c_str());
    }
  }

  void WriteNpy() {
    auto data = MakeNpy(data_offset_, payload_len_);
    ASSERT_EQ(ftruncate(fd_, 0), 0);
    ASSERT_EQ(pwrite(fd_, data.data(), data.size(), 0), static_cast<ssize_t>(data.size()));
  }

  void Resize(size_t file_size) {
    ASSERT_EQ(ftruncate(fd_, file_size), 0) << std::strerror(errno);
  }

  // Opens and validates the file the way NumpyLoader::ReadSample does with use_o_direct=True.
  void Load(NumpyFileWrapper &target) {
    auto file = FileStream::Open(path_, {false, false, true});
    numpy::HeaderData header;
    numpy::ParseODirectHeader(header, file.get(), kAlignment, kAlignment);
    target.nbytes = detail::ValidateNumpyPayload(header, file->Size(), path_);
    target.data_offset = header.data_offset;
    target.shape = header.shape;
    target.type = header.type();
    target.filename = path_;
    target.current_file = std::move(file);
  }

  // Reads the payload the way NumpyReaderCPU::Prefetch does with use_o_direct=True.
  void Read(NumpyFileWrapper &target) {
    OldThreadPool tp(2, CPU_ONLY_DEVICE_ID, false, "NumpyODirectReadTest");
    detail::ScheduleODirectRead(target, tp, kAlignment, kAlignment, kChunkSize);
    tp.RunAll();
  }

  void ExpectPayload(const NumpyFileWrapper &target) {
    ASSERT_EQ(target.data.shape(), TensorShape<>{static_cast<int64_t>(payload_len_)});
    auto *data = target.data.data<uint8_t>();
    for (size_t i = 0; i < payload_len_; i++)
      ASSERT_EQ(data[i], PayloadByte(i)) << "at " << i;
  }

  size_t data_offset_ = 0, payload_len_ = 0;
  std::string path_;
  int fd_ = -1;
};

TEST_P(NumpyODirectReadTest, ReadsPayload) {
  ASSERT_NO_FATAL_FAILURE(WriteNpy());
  NumpyFileWrapper target;
  Load(target);
  ASSERT_EQ(target.data_offset, static_cast<int64_t>(data_offset_));
  Read(target);
  ExpectPayload(target);
}

TEST_P(NumpyODirectReadTest, AcceptsFileGrownAfterValidation) {
  ASSERT_NO_FATAL_FAILURE(WriteNpy());
  NumpyFileWrapper target;
  Load(target);
  ASSERT_NO_FATAL_FAILURE(Resize(data_offset_ + payload_len_ + 3 * kChunkSize));
  Read(target);
  ExpectPayload(target);
}

TEST_P(NumpyODirectReadTest, RejectsFileTruncatedAfterValidation) {
  size_t lead = data_offset_ % kAlignment;  // the part of the first block before the payload
  // How much of the payload to leave: none, a part of the first block, enough to end the file
  // with the first block or with the first chunk (the next read gets nothing), or all but the last
  // byte.
  for (size_t cut : {size_t(0), size_t(1), kAlignment - lead, kChunkSize - lead,
                     payload_len_ - 1}) {
    if (cut >= payload_len_)
      continue;
    SCOPED_TRACE(make_string("payload cut to ", cut, " bytes"));
    ASSERT_NO_FATAL_FAILURE(WriteNpy());
    NumpyFileWrapper target;
    Load(target);  // the file is complete here, so it passes the validation
    ASSERT_NO_FATAL_FAILURE(Resize(data_offset_ + cut));
    try {
      Read(target);
      FAIL() << "A short read was not detected";
    } catch (const std::runtime_error &e) {
      EXPECT_NE(std::string(e.what()).find("Failed to read file"), std::string::npos) << e.what();
    }
  }
}

/**
 * The payload starts where np.save puts it (in the middle of a block, so the reads begin before
 * the payload) or at an aligned offset. Its length places its end relative to the blocks and the
 * chunks of the reads, which start at the block where the payload starts.
 */
std::vector<std::tuple<size_t, size_t>> PayloadLayouts() {
  std::vector<std::tuple<size_t, size_t>> layouts;
  for (size_t data_offset : {kNpSaveDataOffset, kAlignment}) {
    size_t lead = data_offset % kAlignment;  // the part of the first block before the payload
    // The payload ends:
    for (size_t payload_len : {
             size_t(100),                         // within the first block
             kAlignment - lead,                   // at the end of the first block
             2 * kChunkSize - lead,               // at the end of a chunk: no partial last read
             2 * kChunkSize + kAlignment - lead,  // at the end of a block in the last chunk
             2 * kChunkSize + 100})               // within a block in the last chunk
      layouts.emplace_back(data_offset, payload_len);
  }
  return layouts;
}

INSTANTIATE_TEST_SUITE_P(PayloadLayout, NumpyODirectReadTest,
                         ::testing::ValuesIn(PayloadLayouts()));

}  // namespace
}  // namespace dali
