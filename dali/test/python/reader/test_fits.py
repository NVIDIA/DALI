# Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import enum
import itertools
import os
import sys

from nvidia.dali import pipeline_def
import nvidia.dali.fn as fn
from astropy.io import fits
import numpy as np
import tempfile
import random
from nose2.tools import cartesian_params, params
from nose_utils import assert_raises
from test_utils import to_array, get_dali_extra_path
from numpy.testing import assert_allclose, assert_array_equal


def enum_product(*params):
    return tuple((i,) + t for i, t in enumerate(itertools.product(*params)))


def create_fits_file(np_rng, filename, shape, type=np.int32, compressed=False, hdus=1):
    hdu_list = [fits.PrimaryHDU(header=None)]
    for i in range(hdus):
        data = np_rng.randint(100, size=shape).astype(type)
        hdu = fits.ImageHDU(data, name=f"IMAGE{i + 1}")
        if compressed:
            hdu = fits.CompImageHDU(data, name=f"IMAGE{i + 1}")
        hdu_list.append(hdu)

    hdulist = fits.HDUList(hdu_list)
    hdulist.writeto(filename, overwrite=True)


@pipeline_def
def FitsReaderPipeline(
    path,
    device="cpu",
    file_list=None,
    files=None,
    file_filter="*.fits",
    hdu_indices=[2],
    dtype=None,
):
    data = fn.experimental.readers.fits(
        device=device,
        file_list=file_list,
        files=files,
        file_root=path,
        file_filter=file_filter,
        shard_id=0,
        num_shards=1,
        hdu_indices=hdu_indices,
    )

    return tuple(data) if type(data) is list else data


def get_dtypes(compression):
    # keep it as a list to retain the declaration order of elements
    all = [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float32,
        np.float64,
    ]
    excluded = set()
    # The astropy is not actively developed for Python3.6 and the last available
    # version does not support some dtypes
    vi = sys.version_info
    if vi.major < 3 or (vi.major == 3 and vi.minor <= 7):
        excluded |= {np.int8}
    # Astropy doesn't support writing those types to compressed image
    # Futhermore, due to issues with gpu acceleration of rice decoding of floats,
    # it is not supported yet
    if compression:
        excluded |= {np.int64, np.uint64, np.float32, np.float64}
    return [dtype for dtype in all if dtype not in excluded]


# Test shapes, for each number of dims, astropy & fits do not handle dims = ()
test_shapes = {
    1: [(10,), (12,), (10,), (20,), (10,), (12,), (13,), (19,)],
    2: [(10, 10), (12, 10), (10, 12), (20, 15), (10, 11), (12, 11), (13, 11), (19, 10)],
    3: [(6, 2, 5), (5, 6, 2), (3, 3, 3), (10, 1, 8), (8, 8, 3), (2, 2, 3), (8, 4, 3), (1, 10, 1)],
    4: [
        (2, 6, 2, 5),
        (5, 1, 6, 2),
        (3, 2, 3, 3),
        (1, 10, 1, 8),
        (2, 8, 2, 3),
        (2, 3, 2, 3),
        (1, 8, 4, 3),
        (1, 3, 10, 1),
    ],
}


def _testimpl_types_and_shapes(
    np_rng,
    device,
    shapes,
    num_outputs,
    type,
    batch_size,
    num_threads,
    compressed_arg,
    file_arg_type,
):
    """compare reader with astropy, with different batch_size and num_threads"""

    nsamples = len(shapes)
    # setup files
    with tempfile.TemporaryDirectory() as test_data_root:
        # setup file
        filenames = ["test_{:02d}.fits".format(i) for i in range(nsamples)]
        full_paths = [os.path.join(test_data_root, fname) for fname in filenames]
        for i in range(nsamples):
            compressed = compressed_arg
            if compressed is None:
                compressed = random.choice([False, True])
            create_fits_file(np_rng, full_paths[i], shapes[i], type, compressed, num_outputs)

        # load manually, we skip primary HDU since it only stores metadata
        # astropy returns data from each HDUs as a ndarray
        hduls = [fits.open(filename) for filename in full_paths]
        arrays = [hdu.data for hdul in hduls for hdu in hdul[1:]]
        hdu_indices = list(range(2, num_outputs + 2))

        # load with numpy reader
        file_list_arg = None
        files_arg = None
        file_filter_arg = None
        if file_arg_type == "file_list":
            file_list_arg = os.path.join(test_data_root, "input.lst")
            with open(file_list_arg, "w") as f:
                f.writelines("\n".join(filenames))
        elif file_arg_type == "files":
            files_arg = filenames
        elif file_arg_type == "file_filter":
            file_filter_arg = "*.fits"
        else:
            assert False

        pipe = FitsReaderPipeline(
            path=test_data_root,
            files=files_arg,
            file_list=file_list_arg,
            file_filter=file_filter_arg,
            device=device,
            batch_size=batch_size,
            num_threads=num_threads,
            device_id=0,
            hdu_indices=hdu_indices,
        )

        try:
            i = 0
            while i < nsamples:
                pipe_out = pipe.run()
                for s in range(batch_size):
                    if i >= nsamples:
                        break
                    for out_idx in range(num_outputs):
                        pipe_arr = to_array(pipe_out[out_idx][s])
                        ref_arr = arrays[i + out_idx]
                        assert_array_equal(pipe_arr, ref_arr)
                    i += num_outputs
        finally:
            del pipe


@params(*enum_product(get_dtypes(False), [1, 2, 3, 4], ["cpu", "gpu"]))
def test_reading_uncompressed(i, dtype, ndim, device):
    rng = np.random.default_rng(42 + i)
    np_rng = np.random.RandomState(12345 + i)
    compressed = False
    shapes = test_shapes[ndim]
    file_arg_type = rng.choice(["file_list", "files", "file_filter"])
    num_threads = rng.choice([1, 2, 3, 4, 5, 6, 7, 8])
    batch_size = rng.choice([1, 3, 4, 8, 16])
    num_outputs = rng.choice([1, 3, 4, 8])
    _testimpl_types_and_shapes(
        np_rng,
        device,
        shapes,
        num_outputs,
        dtype,
        batch_size,
        num_threads,
        compressed,
        file_arg_type,
    )


@params(*enum_product(get_dtypes(True), [1, 2, 3], ["cpu", "gpu"]))
def test_reading_compressed(i, dtype, ndim, device):
    assert ndim <= 3  # astropy doesn't support compression of images with more dimensions
    rng = np.random.default_rng(42 + i)
    np_rng = np.random.RandomState(12345 + i)
    compressed = True
    shapes = test_shapes[ndim]
    file_arg_type = rng.choice(["file_list", "files", "file_filter"])
    num_threads = rng.choice([1, 2, 3, 4, 5, 6, 7, 8])
    batch_size = rng.choice([1, 3, 4, 8, 16])
    num_outputs = rng.choice([1, 3, 4, 8])
    _testimpl_types_and_shapes(
        np_rng,
        device,
        shapes,
        num_outputs,
        dtype,
        batch_size,
        num_threads,
        compressed,
        file_arg_type,
    )


@params(
    "cpu",
)
def test_concurrent_pipelines(device):
    test_data_path = os.path.join(get_dali_extra_path(), "db/single/fits/compressed/")

    pipelines = []
    for _ in range(5):
        pipeline = FitsReaderPipeline(
            test_data_path, device=device, device_id=0, num_threads=4, batch_size=1
        )
        pipelines.append(pipeline)

    for _ in range(3):
        expected_output = None
        for p in pipelines:
            pipeline_output = p.run()
            if expected_output is None:
                expected_output = pipeline_output
            else:
                assert np.all(pipeline_output[0].as_array() == expected_output[0].as_array())


class RiceData(enum.Enum):
    CONSTANT = "constant"
    RAMP = "ramp"
    RANDOM = "random"
    # Alternating type limits, which produce the largest differences between pixels.
    EXTREMES = "extremes"


def _write_rice_image(filename, dtype, mode):
    shape = (2, 320)
    limits = np.iinfo(dtype)
    if mode is RiceData.CONSTANT:
        data = np.full(shape, 42, dtype=dtype)
    elif mode is RiceData.RAMP:
        data = np.arange(np.prod(shape)).astype(dtype).reshape(shape)
    elif mode is RiceData.RANDOM:
        rng = np.random.default_rng(42)
        data = rng.integers(limits.min, limits.max, size=shape, dtype=dtype, endpoint=True)
    elif mode is RiceData.EXTREMES:
        data = np.where(np.arange(np.prod(shape)) % 2, limits.max, limits.min)
        data = data.astype(dtype).reshape(shape)
    else:
        raise ValueError(f"Unknown Rice test data mode: {mode!r}.")
    fits.HDUList(
        [fits.PrimaryHDU(), fits.CompImageHDU(data, compression_type="RICE_1", tile_shape=(1, 320))]
    ).writeto(filename, overwrite=True)
    return data


def _read_rice_image(filename, device="gpu"):
    pipe = FitsReaderPipeline(
        path="",
        files=[filename],
        device=device,
        batch_size=1,
        num_threads=1,
        device_id=0,
        prefetch_queue_depth=1,
    )
    return to_array(pipe.run()[0][0])


@cartesian_params(
    ["cpu", "gpu"],
    [np.uint8, np.int16, np.int32],
    list(RiceData),
)
def test_rice_valid_image(device, dtype, mode):
    with tempfile.TemporaryDirectory() as root:
        filename = os.path.join(root, "image.fits")
        expected = _write_rice_image(filename, dtype, mode)
        output = _read_rice_image(filename, device)
        assert output.dtype == expected.dtype
        assert_array_equal(output, expected)


@params((np.uint8, 2), (np.uint8, 4), (np.int16, 1), (np.int16, 4), (np.int32, 1), (np.int32, 2))
def test_rice_mismatched_bytepix(dtype, bytepix):
    with tempfile.TemporaryDirectory() as root:
        filename = os.path.join(root, "image.fits")
        expected = _write_rice_image(filename, dtype, RiceData.RAMP)
        assert_array_equal(_read_rice_image(filename), expected)
        with fits.open(filename, mode="update", disable_image_compression=True) as hdus:
            assert hdus[1].header["ZNAME2"] == "BYTEPIX"
            hdus[1].header["ZVAL2"] = bytepix
        with assert_raises(ValueError, glob=f"*got BYTEPIX = {bytepix}, expected*"):
            _read_rice_image(filename)


class UnsupportedImage(enum.Enum):
    # Quantized floating-point image (ZBITPIX = -32).
    FLOAT = "float"
    # Integer image with a non-integer BSCALE, read as floating-point.
    SCALED = "scaled"
    # Compression other than RICE_1.
    GZIP = "gzip"


def _write_unsupported_image(filename, kind):
    data = np.arange(640, dtype=np.int16).reshape(2, 320)
    if kind is UnsupportedImage.FLOAT:
        hdu = fits.CompImageHDU(
            data.astype(np.float32) * 0.5, compression_type="RICE_1", tile_shape=(1, 320)
        )
    elif kind is UnsupportedImage.SCALED:
        hdu = fits.CompImageHDU(
            data.astype(np.float32) * 0.1, compression_type="RICE_1", tile_shape=(1, 320)
        )
        hdu.scale("int16", bscale=0.1, bzero=0)
    elif kind is UnsupportedImage.GZIP:
        hdu = fits.CompImageHDU(data, compression_type="GZIP_1", tile_shape=(1, 320))
    else:
        raise ValueError(f"Unknown unsupported image kind: {kind!r}.")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(filename, overwrite=True)
    with fits.open(filename) as hdus:
        return np.array(hdus[1].data)


@params(
    (UnsupportedImage.FLOAT, "*only unscaled integer RICE_1 images, got ZBITPIX = -32 *"),
    (UnsupportedImage.SCALED, "*only unscaled integer RICE_1 images, got ZBITPIX = 16 *"),
    (UnsupportedImage.GZIP, "*only RICE_1 compression, got ZCMPTYPE = GZIP_1 *"),
)
def test_rice_unsupported_image(kind, message):
    with tempfile.TemporaryDirectory() as root:
        filename = os.path.join(root, "image.fits")
        expected = _write_unsupported_image(filename, kind)
        with assert_raises(ValueError, glob=message + 'Use device="cpu"*'):
            _read_rice_image(filename, "gpu")
        # The error message points to the CPU reader, which must read these files.
        output = _read_rice_image(filename, "cpu")
        assert output.dtype == expected.dtype
        assert_allclose(output, expected, rtol=1e-6)


def _check_truncated_tile(output, expected, tile_idx, length):
    # Each tile is one row. Other tiles must be intact. The truncated tile must be decoded only
    # up to the end of its compressed data (never from the next tile or past the buffer), and
    # the rest of it must be filled with zeros.
    other = np.arange(expected.shape[0]) != tile_idx
    assert_array_equal(output[other], expected[other])
    row, expected_row = output[tile_idx], expected[tile_idx]
    if length <= expected.dtype.itemsize:
        # Too short to hold both the initial pixel and the first block header: nothing to decode.
        assert np.all(row == 0), f"Tile {tile_idx} cut to {length} bytes is not all zeros."
        return
    mismatch = np.flatnonzero(row != expected_row)
    if mismatch.size:
        first = mismatch[0]
        assert np.all(row[first:] == 0), f"Tile {tile_idx} is not zero-filled after pixel {first}."


@cartesian_params(
    [np.uint8, np.int16, np.int32], [RiceData.CONSTANT, RiceData.RAMP, RiceData.RANDOM]
)
def test_rice_truncated_tile(dtype, mode):
    with tempfile.TemporaryDirectory() as root:
        filename = os.path.join(root, "image.fits")
        expected = _write_rice_image(filename, dtype, mode)
        assert_array_equal(_read_rice_image(filename), expected)
        with fits.open(filename, disable_image_compression=True) as hdus:
            table = hdus[1]
            assert table.header["TFORM1"].startswith("1PB")
            data_offset = table.fileinfo()["datLoc"]
            row_size = table.header["NAXIS1"]
            tile_lengths = [len(tile) for tile in table.data["COMPRESSED_DATA"]]
        # Shorten each tile separately: the first must not consume the next tile,
        # and the last must not read beyond the compressed allocation.
        with open(filename, "rb") as f:
            original = f.read()
        for tile_idx, tile_length in enumerate(tile_lengths):
            itemsize = np.dtype(dtype).itemsize
            cuts = {0, itemsize, itemsize + 1, tile_length // 2, tile_length - 1}
            for length in sorted(cuts):
                if length >= tile_length:
                    continue
                with open(filename, "wb") as f:
                    f.write(original)
                    f.seek(data_offset + tile_idx * row_size)
                    f.write(length.to_bytes(4, "big"))
                output = _read_rice_image(filename)
                _check_truncated_tile(output, expected, tile_idx, length)
