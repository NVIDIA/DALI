# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import subprocess
import sys
import tempfile

from nose2.tools import params

# TFRecord frames with masked CRC32C values for an empty Example and one bytes feature x=b"abc".
_EMPTY = bytes.fromhex("0000000000000000 29039807 d8ea82a2")
_SAMPLE = bytes.fromhex("1000000000000000 95fbfe18 0a0e0a0c0a017812070a050a03616263 5f639c2d")


def _run_tfrecord2idx(data, previous=None):
    script = Path(__file__).parents[4] / "tools" / "tfrecord2idx"
    with tempfile.TemporaryDirectory() as directory:
        source = Path(directory) / "data.tfrecord"
        index = Path(directory) / "data.idx"
        source.write_bytes(data)
        if previous is not None:
            index.write_text(previous)
        # Use the local file backend without loading optional TensorFlow packages.
        result = subprocess.run(
            [sys.executable, "-S", script, source, index], text=True, capture_output=True
        )
        return result, index.read_text() if index.exists() else None


def test_tfrecord2idx_complete_records():
    result, index = _run_tfrecord2idx(_EMPTY + _SAMPLE)
    assert result.returncode == 0, result.stderr
    assert index == "0 16\n16 32\n"


@params((4, 12, 4), (10, 12, 10), (18, 20, 6), (30, 20, 18))
def test_tfrecord2idx_truncated_record(size, expected, actual):
    # Stop inside the length, its checksum, the payload or the final checksum.
    result, index = _run_tfrecord2idx(_EMPTY + _SAMPLE[:size])
    assert result.returncode != 0
    assert "offset 16" in result.stderr
    assert f"Expected {expected} bytes, got {actual}." in result.stderr
    assert index is None


def test_tfrecord2idx_preserves_existing_index_on_truncation():
    previous = "0 16\n16 32\n"
    result, index = _run_tfrecord2idx(_EMPTY + _SAMPLE[:-1], previous)
    assert result.returncode != 0
    assert index == previous
