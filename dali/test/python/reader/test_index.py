# Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from nvidia.dali import Pipeline, pipeline_def
import nvidia.dali.ops as ops
import nvidia.dali.fn as fn
import nvidia.dali.types as types
import nvidia.dali.tfrecord as tfrec
import os.path
import struct
import tempfile
import numpy as np
from test_utils import compare_pipelines, get_dali_extra_path
from nose_utils import assert_raises, raises, SkipTest
from nose2.tools import cartesian_params, params


def skip_second(src, dst):
    with open(src, "r") as tmp_f:
        with open(dst, "w") as f:
            second = False
            for x in tmp_f:
                if not second:
                    f.write(x)
                second = not second


def test_tfrecord():
    class TFRecordPipeline(Pipeline):
        def __init__(self, batch_size, num_threads, device_id, num_gpus, data, data_idx):
            super(TFRecordPipeline, self).__init__(batch_size, num_threads, device_id)
            self.input = ops.readers.TFRecord(
                path=data,
                index_path=data_idx,
                features={
                    "image/encoded": tfrec.FixedLenFeature((), tfrec.string, ""),
                    "image/class/label": tfrec.FixedLenFeature([1], tfrec.int64, -1),
                },
            )

        def define_graph(self):
            inputs = self.input(name="Reader")
            images = inputs["image/encoded"]
            return images

    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx_org = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")
    tfrecord_idx = "tfr_train.idx"

    idx_files_dir = tempfile.TemporaryDirectory()
    idx_file = os.path.join(idx_files_dir.name, tfrecord_idx)

    skip_second(tfrecord_idx_org, idx_file)

    pipe = TFRecordPipeline(1, 1, 0, 1, tfrecord, idx_file)
    pipe_org = TFRecordPipeline(1, 1, 0, 1, tfrecord, tfrecord_idx_org)
    iters = pipe.epoch_size("Reader")
    for _ in range(iters):
        out = pipe.run()
        out_ref = pipe_org.run()
        for a, b in zip(out, out_ref):
            assert np.array_equal(a.as_array(), b.as_array())
        _ = pipe_org.run()


def test_tfrecord_odirect():
    batch_size = 16

    @pipeline_def(batch_size=batch_size, device_id=0, num_threads=4)
    def tfrecord_pipe(path, index_path, dont_use_mmap, use_o_direct):
        input = fn.readers.tfrecord(
            path=path,
            index_path=index_path,
            dont_use_mmap=dont_use_mmap,
            use_o_direct=use_o_direct,
            features={"image/class/label": tfrec.FixedLenFeature([1], tfrec.int64, -1)},
            name="Reader",
        )
        return input["image/class/label"]

    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")

    pipe = tfrecord_pipe(tfrecord, tfrecord_idx, True, True)
    pipe_ref = tfrecord_pipe(tfrecord, tfrecord_idx, False, False)
    iters = (pipe.epoch_size("Reader") + batch_size) // batch_size
    for _ in range(iters):
        out = pipe.run()
        out_ref = pipe_ref.run()
        for a, b in zip(out, out_ref):
            assert np.array_equal(a.as_array(), b.as_array())


@cartesian_params(((1, 2, 1), (3, 1, 2)), (True, False), (True, False))
def test_tfrecord_pad_last_batch(batch_description, dont_use_mmap, use_o_direct):
    if not dont_use_mmap and use_o_direct:
        raise SkipTest("Cannot use O_DIRECT with mmap")
    num_samples, batch_size, num_shards = batch_description

    @pipeline_def(batch_size=batch_size, device_id=0, num_threads=4)
    def tfrecord_pipe(path, index_path, dont_use_mmap, use_o_direct):
        input = fn.readers.tfrecord(
            path=path,
            index_path=index_path,
            num_shards=num_shards,
            dont_use_mmap=dont_use_mmap,
            use_o_direct=use_o_direct,
            features={"image/class/label": tfrec.FixedLenFeature([1], tfrec.int64, -1)},
            name="Reader",
        )
        return input["image/class/label"]

    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")

    idx_files_dir = tempfile.TemporaryDirectory()
    recordio_idx = "rio_train.idx"
    idx_file = os.path.join(idx_files_dir.name, recordio_idx)

    def leave_only_N(src, dst, n):
        with open(src, "r") as tmp_f:
            with open(dst, "w") as f:
                for i, x in enumerate(tmp_f):
                    if i == n:
                        break
                    f.write(x)

    leave_only_N(tfrecord_idx, idx_file, num_samples)

    pipe = tfrecord_pipe(tfrecord, idx_file, dont_use_mmap, use_o_direct)
    pipe_ref = tfrecord_pipe(tfrecord, idx_file, False, False)
    iters = (pipe.epoch_size("Reader") + batch_size) // batch_size
    for _ in range(iters):
        out = pipe.run()
        out_ref = pipe_ref.run()
        for a, b in zip(out, out_ref):
            assert np.array_equal(a.as_array(), b.as_array())


def test_recordio():
    class MXNetReaderPipeline(Pipeline):
        def __init__(self, batch_size, num_threads, device_id, num_gpus, data, data_idx):
            super(MXNetReaderPipeline, self).__init__(batch_size, num_threads, device_id)
            self.input = ops.readers.MXNet(
                path=[data], index_path=[data_idx], shard_id=device_id, num_shards=num_gpus
            )

        def define_graph(self):
            images, _ = self.input(name="Reader")
            return images

    recordio = os.path.join(get_dali_extra_path(), "db", "recordio", "train.rec")
    recordio_idx_org = os.path.join(get_dali_extra_path(), "db", "recordio", "train.idx")
    recordio_idx = "rio_train.idx"

    idx_files_dir = tempfile.TemporaryDirectory()
    idx_file = os.path.join(idx_files_dir.name, recordio_idx)

    skip_second(recordio_idx_org, idx_file)

    pipe = MXNetReaderPipeline(1, 1, 0, 1, recordio, idx_file)
    pipe_org = MXNetReaderPipeline(1, 1, 0, 1, recordio, recordio_idx_org)
    iters = pipe.epoch_size("Reader")
    for _ in range(iters):
        out = pipe.run()
        out_ref = pipe_org.run()
        for a, b in zip(out, out_ref):
            assert np.array_equal(a.as_array(), b.as_array())
        _ = pipe_org.run()


def _recordio_header(num_labels=0):
    return struct.pack("<IfQQ", num_labels, 0.0, 0, 0)


def _recordio_record(payload_length, payload, cflag=0):
    magic = 0xCED7230A
    length_flag = (cflag << 29) | payload_length
    return struct.pack("<II", magic, length_flag) + payload


def _write_recordio_with_index(record):
    data_dir = tempfile.TemporaryDirectory()
    path = os.path.join(data_dir.name, "malformed.rec")
    index_path = os.path.join(data_dir.name, "malformed.idx")
    with open(path, "wb") as f:
        f.write(record)
    with open(index_path, "w") as f:
        f.write("0 0\n")
    return data_dir, path, index_path


def _assert_malformed_recordio_fails(record, message):
    data_dir, path, index_path = _write_recordio_with_index(record)

    @pipeline_def(batch_size=1, device_id=None, num_threads=1)
    def malformed_recordio_pipe():
        image, _ = fn.readers.mxnet(path=path, index_path=index_path)
        return image

    try:
        pipe = malformed_recordio_pipe()
        assert_raises(
            RuntimeError,
            pipe.run,
            glob="Error in CPU operator `nvidia.dali.fn.readers.mxnet`*" + message,
        )
    finally:
        data_dir.cleanup()


def test_recordio_reader_rejects_oversized_payload_length():
    record = _recordio_record(1024, _recordio_header())
    _assert_malformed_recordio_fails(
        record, "record payload requires 1024 bytes, but only 24 bytes are available"
    )


def test_recordio_reader_rejects_too_short_payload_length():
    record = _recordio_record(4, _recordio_header())
    _assert_malformed_recordio_fails(record, "record payload length: 4 bytes, minimum is 24 bytes")


def test_recordio_reader_rejects_oversized_label_data():
    payload = _recordio_header(num_labels=1)
    record = _recordio_record(len(payload), payload)
    _assert_malformed_recordio_fails(record, "label size: 4 bytes, available data: 0 bytes")


def test_recordio_reader_rejects_wrong_segment_magic():
    payload = _recordio_header()
    record = _recordio_record(len(payload), payload, cflag=1) + struct.pack("<I", 0)
    _assert_malformed_recordio_fails(record, "wrong segment magic number")


def test_wrong_feature_shape():
    features = {
        "image/encoded": tfrec.FixedLenFeature((), tfrec.string, ""),
        "image/object/bbox": tfrec.FixedLenFeature([], tfrec.float32, -1.0),
        "image/object/class/label": tfrec.FixedLenFeature([], tfrec.int64, -1),
    }
    test_dummy_data_path = os.path.join(get_dali_extra_path(), "db", "coco_dummy")
    pipe = Pipeline(1, 1, 0)
    with pipe:
        input = fn.readers.tfrecord(
            path=os.path.join(test_dummy_data_path, "small_coco.tfrecord"),
            index_path=os.path.join(test_dummy_data_path, "small_coco_index.idx"),
            features=features,
        )
    pipe.set_outputs(
        input["image/encoded"], input["image/object/class/label"], input["image/object/bbox"]
    )
    # the error is raised because FixedLenFeature is used with insufficient shape to house the input
    assert_raises(
        RuntimeError,
        pipe.run,
        glob="Error in CPU operator `nvidia.dali.fn.readers.tfrecord`*"
        "Output tensor shape is too small*[]*Expected at least 4 elements",
    )


def _write_tfrecord_with_index(record):
    data_dir = tempfile.TemporaryDirectory()
    path = os.path.join(data_dir.name, "malformed.tfrecord")
    index_path = os.path.join(data_dir.name, "malformed.idx")
    with open(path, "wb") as f:
        f.write(record)
    with open(index_path, "w") as f:
        f.write(f"0 {len(record)}\n")
    return data_dir, path, index_path


def _assert_malformed_tfrecord_fails(record, message):
    data_dir, path, index_path = _write_tfrecord_with_index(record)

    @pipeline_def(batch_size=1, device_id=None, num_threads=1)
    def malformed_tfrecord_pipe():
        data = fn.readers.tfrecord(
            path=path,
            index_path=index_path,
            features={"image/encoded": tfrec.FixedLenFeature((), tfrec.string, "")},
        )
        return data["image/encoded"]

    pipe = malformed_tfrecord_pipe()
    try:
        assert_raises(
            RuntimeError,
            pipe.run,
            glob="Error in CPU operator `nvidia.dali.fn.readers.tfrecord`*" + message,
        )
    finally:
        data_dir.cleanup()


def test_tfrecord_reader_rejects_short_record():
    _assert_malformed_tfrecord_fails(
        b"\x00" * 8, "record is too short: 8 bytes, minimum is 16 bytes"
    )


def test_tfrecord_reader_rejects_oversized_payload_length():
    record = struct.pack("<QI", 1024, 0) + b"x" + struct.pack("<I", 0)
    _assert_malformed_tfrecord_fails(
        record, "record payload length: 1024 bytes, available payload: 1 bytes"
    )


@params(b"", b"image bytes")
def test_tfrecord_reader_reads_string_value(value):
    def message_field(field_number, data):
        return bytes([field_number << 3 | 2, len(data)]) + data

    bytes_list = message_field(1, value)
    feature = message_field(1, bytes_list)
    entry = message_field(1, b"image/encoded") + message_field(2, feature)
    example = message_field(1, message_field(1, entry))
    record = struct.pack("<QI", len(example), 0) + example + struct.pack("<I", 0)
    data_dir, path, index_path = _write_tfrecord_with_index(record)
    with data_dir:
        pipe = tfrecord_pipe(fn.readers.tfrecord, path, index_path, device_id=None, batch_size=1)
        (output,) = pipe.run()
        np.testing.assert_array_equal(
            output[0].as_array(copy=True), np.frombuffer(value, dtype=np.uint8)
        )


batch_size_alias_test = 64


@pipeline_def(batch_size=batch_size_alias_test, device_id=0, num_threads=4)
def mxnet_pipe(mxnet_op, path, index_path):
    files, labels = mxnet_op(path=path, index_path=index_path)
    return files, labels


def test_mxnet_reader_alias():
    recordio = [os.path.join(get_dali_extra_path(), "db", "recordio", "train.rec")]
    recordio_idx = [os.path.join(get_dali_extra_path(), "db", "recordio", "train.idx")]
    new_pipe = mxnet_pipe(fn.readers.mxnet, recordio, recordio_idx)
    legacy_pipe = mxnet_pipe(fn.mxnet_reader, recordio, recordio_idx)
    compare_pipelines(new_pipe, legacy_pipe, batch_size_alias_test, 50)


@pipeline_def(batch_size=batch_size_alias_test, device_id=0, num_threads=4)
def tfrecord_pipe(tfrecord_op, path, index_path):
    inputs = tfrecord_op(
        path=path,
        index_path=index_path,
        features={
            "image/encoded": tfrec.FixedLenFeature((), tfrec.string, ""),
            "image/class/label": tfrec.FixedLenFeature([1], tfrec.int64, -1),
        },
    )
    return inputs["image/encoded"]


def test_tfrecord_reader_alias():
    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")
    new_pipe = tfrecord_pipe(fn.readers.tfrecord, tfrecord, tfrecord_idx)
    legacy_pipe = tfrecord_pipe(fn.tfrecord_reader, tfrecord, tfrecord_idx)
    compare_pipelines(new_pipe, legacy_pipe, batch_size_alias_test, 50)


@pipeline_def(batch_size=batch_size_alias_test, device_id=0, num_threads=4)
def tfrecord_pipe_empty_fields(path, index_path):
    inputs = fn.readers.tfrecord(
        path=path,
        index_path=index_path,
        features={
            "image/encoded": tfrec.FixedLenFeature((), tfrec.string, ""),
            "image/class/label": tfrec.FixedLenFeature([1], tfrec.int64, -1),
            "does/not/exists": tfrec.VarLenFeature(tfrec.int64, -1),
            "does/not/exists/as/well": tfrec.FixedLenFeature([1], tfrec.float32, 0.0),
        },
    )
    return inputs["image/encoded"], inputs["does/not/exists"], inputs["does/not/exists/as/well"]


def test_tfrecord_reader_alias2():
    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")
    pipe = tfrecord_pipe_empty_fields(tfrecord, tfrecord_idx)
    out = pipe.run()
    for tensor in out[0]:
        data = np.array(tensor)
        assert len(data) != 0
        assert data.dtype == np.uint8
    for tensor in out[1]:
        data = np.array(tensor)
        assert len(data.shape) == 0
        assert data.dtype == np.int64
    for tensor in out[2]:
        data = np.array(tensor)
        assert len(data.shape) == 0
        assert data.dtype == np.float32


def test_tfrecord_reader_scalars():
    test_dummy_data_path = os.path.join(get_dali_extra_path(), "db", "coco_dummy")

    @pipeline_def(batch_size=batch_size_alias_test, device_id=0, num_threads=4)
    def tfrecord_pipe_scalars():
        data = fn.readers.tfrecord(
            path=os.path.join(test_dummy_data_path, "small_coco.tfrecord"),
            index_path=os.path.join(test_dummy_data_path, "small_coco_index.idx"),
            features={
                "image/height": tfrec.FixedLenFeature((), tfrec.int64, -1),
            },
        )
        return data["image/height"]

    pipe = tfrecord_pipe_scalars()
    out = pipe.run()

    for tensor in out[0]:
        data = np.array(tensor)
        assert data.dtype == np.int64
        assert data.shape == (), f"Unexpected shape. Expected scalar, got {data.shape}"


def test_conditionals():
    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")

    @pipeline_def()
    def get_dali_pipeline(tfrec_filenames, tfrec_idx_filenames, shard_id, num_gpus):
        inputs = fn.readers.tfrecord(
            path=tfrec_filenames,
            index_path=tfrec_idx_filenames,
            random_shuffle=True,
            shard_id=shard_id,
            num_shards=num_gpus,
            initial_fill=10000,
            seed=42,
            features={
                "image/encoded": tfrec.FixedLenFeature((), tfrec.string, ""),
                "image/class/label": tfrec.FixedLenFeature([1], tfrec.int64, -1),
                "image/class/text": tfrec.FixedLenFeature([], tfrec.string, ""),
                "image/object/bbox/xmin": tfrec.VarLenFeature(tfrec.float32, 0.0),
                "image/object/bbox/ymin": tfrec.VarLenFeature(tfrec.float32, 0.0),
                "image/object/bbox/xmax": tfrec.VarLenFeature(tfrec.float32, 0.0),
                "image/object/bbox/ymax": tfrec.VarLenFeature(tfrec.float32, 0.0),
            },
        )

        encoded = inputs["image/encoded"]
        images = fn.decoders.image(encoded, device="mixed", output_type=types.RGB)
        images = fn.resize(images, device="gpu", resize_shorter=256)

        labels = inputs["image/class/label"].gpu()

        labels -= 1  # Change to 0-based (don't use background class)
        return images, labels

    pipe_base = get_dali_pipeline(
        tfrecord, tfrecord_idx, shard_id=0, num_gpus=1, device_id=0, num_threads=4, batch_size=32
    )

    pipe_cond = get_dali_pipeline(
        tfrecord,
        tfrecord_idx,
        shard_id=0,
        num_gpus=1,
        device_id=0,
        num_threads=4,
        batch_size=32,
        enable_conditionals=True,
    )
    compare_pipelines(pipe_base, pipe_cond, 32, 5)


@raises(
    TypeError,
    glob='Expected `nvidia.dali.tfrecord.Feature` for the "image/encoded", '
    "but got <class 'int'>. Use `nvidia.dali.tfrecord.FixedLenFeature` "
    "or `nvidia.dali.tfrecord.VarLenFeature` to define the features to extract.",
)
def test_wrong_feature_type():

    @pipeline_def(batch_size=batch_size_alias_test, device_id=0, num_threads=4)
    def tfrecord_pipe(tfrecord_op, path, index_path):
        inputs = tfrecord_op(
            path=path,
            index_path=index_path,
            features={
                "image/encoded": 10,
            },
        )
        return inputs["image/encoded"]

    tfrecord = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train")
    tfrecord_idx = os.path.join(get_dali_extra_path(), "db", "tfrecord", "train.idx")
    pipe = tfrecord_pipe(fn.readers.tfrecord, tfrecord, tfrecord_idx)
    pipe.run()


@cartesian_params((False, True), (False, True), (-1, 32, 33, 1 << 63))
def test_recordio_reader_rejects_invalid_index_offset(use_mmap, shuffle, offset):
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "data.rec")
        index = os.path.join(root, "data.idx")
        with open(path, "wb") as f:
            f.write(bytes(32))
        with open(index, "w") as f:
            f.write(f"0 {offset}\n")

        @pipeline_def(batch_size=1, device_id=None, num_threads=1)
        def pipe():
            return tuple(
                fn.readers.mxnet(
                    path=path,
                    index_path=index,
                    dont_use_mmap=not use_mmap,
                    shuffle_after_epoch=shuffle,
                )
            )

        assert_raises(RuntimeError, pipe().run, glob="*RecordIO index offset out of bounds*")


@cartesian_params((False, True), (False, True))
def test_recordio_reader_index_skips_files(use_mmap, shuffle):
    with tempfile.TemporaryDirectory() as root:
        paths = [os.path.join(root, f"data{i}.rec") for i in range(4)]
        image_size = 4
        payload_size = len(_recordio_header()) + image_size
        record_size = 8 + payload_size
        for i, path in enumerate(paths):
            payload = _recordio_header() + bytes([i]) * image_size
            with open(path, "wb") as f:
                f.write(_recordio_record(len(payload), payload))
        index = os.path.join(root, "data.idx")
        with open(index, "w") as f:
            f.write(f"0 0\n1 {2 * record_size}\n2 {3 * record_size}\n")

        @pipeline_def(batch_size=1, device_id=None, num_threads=1)
        def pipe():
            return tuple(
                fn.readers.mxnet(
                    path=paths,
                    index_path=index,
                    dont_use_mmap=not use_mmap,
                    shuffle_after_epoch=shuffle,
                )
            )

        p = pipe()
        # The intermediate record jumps across file 1; the final record belongs to file 3.
        for _ in range(2):
            observed = []
            for _ in range(3):
                images, _ = p.run()
                observed.append(images[0].as_array(copy=True))
            assert sorted(int(image[0]) for image in observed) == [0, 2, 3]
            for image in observed:
                np.testing.assert_array_equal(image, np.full(4, image[0], dtype=np.uint8))


@cartesian_params(
    (False, True),
    (False, True),
    (
        "",
        "0",
        "0 invalid",
        "invalid 0",
        "0 0\n1 999999999999999999999999",
        "0 0\n999999999999999999999999",
    ),
)
def test_recordio_reader_rejects_malformed_index(use_mmap, shuffle, index_contents):
    with tempfile.TemporaryDirectory() as root:
        path = os.path.join(root, "data.rec")
        index = os.path.join(root, "data.idx")
        with open(path, "wb") as f:
            f.write(bytes(32))
        with open(index, "w") as f:
            f.write(index_contents)

        @pipeline_def(batch_size=1, device_id=None, num_threads=1)
        def pipe():
            return tuple(
                fn.readers.mxnet(
                    path=path,
                    index_path=index,
                    dont_use_mmap=not use_mmap,
                    shuffle_after_epoch=shuffle,
                )
            )

        message = (
            "*Invalid RecordIO index entry*" if index_contents else "*doesn't contain any indices*"
        )
        assert_raises(RuntimeError, pipe().run, glob=message)


@cartesian_params((False, True), (False, True))
def test_recordio_reader_unsorted_duplicate_offsets_and_empty_shard(use_mmap, shuffle):
    with tempfile.TemporaryDirectory() as root:
        paths = [os.path.join(root, f"data{i}.rec") for i in range(3)]
        image_size = 4
        payload_size = len(_recordio_header()) + image_size
        record_size = 8 + payload_size
        for i, path in enumerate(paths):
            with open(path, "wb") as f:
                if i != 1:
                    payload = _recordio_header() + bytes([i]) * image_size
                    f.write(_recordio_record(payload_size, payload))
        index = os.path.join(root, "data.idx")
        # Reverse the offsets and repeat both. The second record starts after an empty shard.
        with open(index, "w") as f:
            f.write(f"0 {record_size}\n1 0\n2 {record_size}\n3 0\n")

        @pipeline_def(batch_size=1, device_id=None, num_threads=1)
        def pipe():
            return tuple(
                fn.readers.mxnet(
                    path=paths,
                    index_path=index,
                    dont_use_mmap=not use_mmap,
                    shuffle_after_epoch=shuffle,
                    name="Reader",
                )
            )

        p = pipe()
        p.build()
        assert p.epoch_size("Reader") == 2
        for _ in range(2):
            observed = []
            for _ in range(2):
                images, _ = p.run()
                observed.append(images[0].as_array(copy=True))
            assert sorted(int(image[0]) for image in observed) == [0, 2]
            for image in observed:
                np.testing.assert_array_equal(image, np.full(image_size, image[0], dtype=np.uint8))


def test_recordio_reader_rejects_cumulative_size_overflow():
    if not hasattr(os, "memfd_create"):
        raise SkipTest("Anonymous sparse files require Linux memfd_create")
    import resource

    file_size_limit, _ = resource.getrlimit(resource.RLIMIT_FSIZE)
    if file_size_limit != resource.RLIM_INFINITY and file_size_limit < 1 << 62:
        raise SkipTest("File-size resource limit is too small for the RecordIO size-bound fixture")
    file_descriptors = []
    try:
        for _ in range(2):
            try:
                fd = os.memfd_create("dali-recordio-size-bound")
                file_descriptors.append(fd)
                # Set only the logical size: memfd files have no allocated data pages here.
                os.ftruncate(fd, 1 << 62)
            except OSError as error:
                raise SkipTest(f"Cannot create sparse RecordIO size-bound fixture: {error}")
        paths = [f"/proc/self/fd/{fd}" for fd in file_descriptors]
        with tempfile.TemporaryDirectory() as root:
            index = os.path.join(root, "data.idx")
            with open(index, "w") as f:
                f.write("0 0\n")

            @pipeline_def(batch_size=1, device_id=None, num_threads=1)
            def pipe():
                return tuple(fn.readers.mxnet(path=paths, index_path=index))

            assert_raises(
                RuntimeError,
                pipe().run,
                glob="*RecordIO data files are too large: 4611686018427387904 bytes plus "
                "4611686018427387904 bytes exceeds the range of a signed 64-bit integer.*",
            )
    finally:
        for fd in file_descriptors:
            os.close(fd)
