# Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import numpy as np
import nvidia.dali as dali
import nvidia.dali.backend as _b
import nvidia.dali.experimental.dynamic as ndd
from ndd_utils import eval_modes
from nose2.tools import params, cartesian_params
from nose_utils import SkipTest, assert_raises, attr


def asnumpy(tensor):
    return np.array(tensor.cpu().evaluate()._storage)


@eval_modes()
def test_from_numpy():
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    t = ndd.Tensor(data)
    a = np.array(t._storage)
    assert np.array_equal(data, a)


@eval_modes()
@attr("pytorch")
@params(
    ("cpu", "cpu"),
    ("cpu", "gpu"),
    # ("cuda", "cpu"),   # Disabled due to to mishandling of pinned buffers by torch dlpack
    ("cuda", "gpu"),
)
def test_from_torch(src_device, dst_device):
    import torch

    data = torch.tensor([[1, 2, 3], [4, 5, 6]], device=src_device)
    t = ndd.Tensor(data, device=dst_device).evaluate()
    a = torch.from_dlpack(t._storage)
    if src_device == "cuda":
        a = a.cuda()
    elif src_device == "cpu":
        a = a.cpu()
    assert torch.equal(data, a)


@eval_modes()
def test_device_change():
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    c1 = ndd.Tensor(data)
    g = c1.gpu().evaluate()
    assert isinstance(g._storage, _b.TensorGPU)
    c2 = g.cpu().evaluate()
    assert isinstance(c2._storage, _b.TensorCPU)
    assert np.array_equal(c2._storage, data)


@eval_modes()
@attr("multi_gpu")
def test_device_change_multi_gpu():
    if _b.GetCUDADeviceCount() < 2:
        raise SkipTest("At least 2 devices needed for the test")
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    c1 = ndd.Tensor(data)
    g1 = c1.gpu(0).evaluate()
    assert isinstance(g1._storage, _b.TensorGPU)
    assert g1._storage.device_id() == 0
    g2 = c1.gpu(1).evaluate()
    assert g2._storage.device_id() == 1
    c2 = g2.cpu().evaluate()
    assert isinstance(c2._storage, _b.TensorCPU)
    assert np.array_equal(c2._storage, data)


@eval_modes()
@params(("cpu",), ("gpu",))
def test_tensor_converting_constructor(device_type):
    data = np.array([1, 1.25, 2.2, 0x1000001], dtype=np.float64)
    data_i32 = np.int32([1, 1, 2, 0x1000001])
    data_fp32 = np.float32([1, 1.25, 2.2, 0x1000000])
    # loss of precision --------------------------^
    orig = ndd.Tensor(data, device=device_type)
    i32 = ndd.Tensor(data, device=device_type, dtype=ndd.int32)
    fp32 = ndd.Tensor(data, device=device_type, dtype=ndd.float32)
    assert orig.dtype == ndd.float64
    assert orig.device == ndd.Device(device_type)
    assert orig._storage.dtype == ndd.float64.type_id
    assert i32.dtype == ndd.int32
    assert i32.device == ndd.Device(device_type)
    assert i32._storage.dtype == ndd.int32.type_id
    assert fp32.dtype == ndd.float32
    assert fp32.device == ndd.Device(device_type)
    assert fp32._storage.dtype == ndd.float32.type_id
    assert np.array_equal(data, asnumpy(orig))
    assert np.array_equal(data_i32, asnumpy(i32))
    assert np.array_equal(data_fp32, asnumpy(fp32))


@eval_modes()
@params(("cpu",), ("gpu",))
def test_tensor_from_enum_auto(device_type):
    for value, type in [
        (dali.types.INTERP_CUBIC, ndd.InterpType),
        (dali.types.YCbCr, ndd.ImageType),
        (dali.types.INT32, ndd.DataType),
    ]:
        t = ndd.Tensor(value, device=device_type)
        assert t.dtype == type
        as_int = ndd.tensor(t, dtype=ndd.int32, device="cpu")
        assert as_int.item() == int(value)


@eval_modes()
@params(("cpu",), ("gpu",))
def test_tensor_from_enum_with_dtype(device_type):
    for value, type in [
        (dali.types.INTERP_CUBIC, ndd.InterpType),
        (dali.types.YCbCr, ndd.ImageType),
        (dali.types.INT32, ndd.DataType),
    ]:
        t = ndd.Tensor(value, device=device_type, dtype=type)
        assert t.dtype == type
        as_int = ndd.tensor(t, dtype=ndd.int32, device="cpu")
        assert as_int.item() == int(value)


@eval_modes()
@params(("cpu",), ("gpu",))
def test_tensor_from_enum_value_and_dtype(device_type):
    for value, type in [
        (dali.types.INTERP_CUBIC, ndd.InterpType),
        (dali.types.YCbCr, ndd.ImageType),
        (dali.types.INT32, ndd.DataType),
    ]:
        t = ndd.Tensor(int(value), device=device_type, dtype=type)
        assert t.dtype == type
        as_int = ndd.tensor(t, dtype=ndd.int32, device="cpu")
        assert as_int.item() == int(value)


@eval_modes()
@params(("cpu",), ("gpu",))
def test_tensor_makes_copy(device_type):
    data = np.array([1, 2, 3], dtype=np.int32)
    src = ndd.Tensor(data, device=device_type)
    dst = ndd.tensor(src._storage)
    assert dst._storage is not src._storage
    assert dst._storage.data_ptr() != src._storage.data_ptr()


@eval_modes()
@params(("cpu",), ("gpu",))
def test_as_tensor_doesnt_make_copy(device_type):
    data = np.array([1, 2, 3], dtype=np.int32)
    src = ndd.Tensor(data, device=device_type)
    dst = ndd.as_tensor(src._storage)
    assert dst._storage.data_ptr() == src._storage.data_ptr()


@eval_modes()
@params(("cpu",), ("gpu",))
def test_as_tensor_with_conversion(device_type):
    data = np.array([1, 2, 3], dtype=np.int32)
    src = ndd.Tensor(data, device=device_type)
    dst = ndd.as_tensor(src._storage, dtype=ndd.float32)
    assert dst._storage.dtype == ndd.float32.type_id
    assert np.array_equal(data.astype(np.float32), asnumpy(dst))


@eval_modes()
def test_tensor_clone_properties():
    t = ndd.tensor(np.array([1, 2, 3], dtype=np.int32), layout="X")
    t2 = ndd.tensor(t)
    assert t2.dtype == t.dtype
    assert t2.device == t.device
    assert t2.layout == t.layout
    assert t2.shape == t.shape
    assert t2.size == t.size
    assert t2.nbytes == t.nbytes
    assert t2.itemsize == t.itemsize


@eval_modes()
def test_scalar():
    scalar = ndd.tensor(5, dtype=ndd.int32)
    assert scalar.ndim == 0
    assert scalar.shape == ()
    assert scalar.dtype == ndd.int32
    assert scalar.device == ndd.Device("cpu")
    assert scalar.layout is None
    assert scalar._storage.dtype == ndd.int32.type_id


@eval_modes()
@params(
    (-(1 << 31), ndd.int32),
    ((1 << 31) - 1, ndd.int32),
    (1 << 31, ndd.uint32),
    ((1 << 32) - 1, ndd.uint32),
    ([-(1 << 31), 0, (1 << 31) - 1], ndd.int32),
    ([0, 1 << 31, (1 << 32) - 1], ndd.uint32),
)
def test_int_dtype(data, dtype):
    tensor = ndd.tensor(data)
    assert tensor.dtype == dtype
    assert np.array_equal(tensor, data)


@eval_modes()
@params(
    (-(1 << 31) - 1, -(1 << 31) - 1, "int32"),
    (1 << 32, 1 << 32, "uint32"),
    ([0, 1 << 80], 1 << 80, "uint32"),
    ([-1, 1 << 31], 1 << 31, "int32"),
)
def test_int_overflow(data, faulty_value, dtype):
    with assert_raises(OverflowError, glob=f"{faulty_value}*out of range for {dtype}"):
        ndd.tensor(data)


@eval_modes()
@params(
    (1 << 31, np.int32),
    ([np.int64(1 << 31)], np.int32),
    ([np.uint64(1 << 32)], np.uint32),
    ([np.int32(-1)], np.uint32),
    (5_000_000_000, np.int64),
)
def test_explicit_int_cast_matches_numpy(data, numpy_type):
    dtype = ndd.dtype(numpy_type)
    # NumPy may reject Python integers while wrapping NumPy integer scalars.
    try:
        expected = np.array(data, dtype=numpy_type)
    except OverflowError:
        with assert_raises(OverflowError):
            ndd.tensor(data, dtype=dtype)
    else:
        tensor = ndd.tensor(data, dtype=dtype)
        assert tensor.dtype == dtype
        assert np.array_equal(tensor, expected)


@eval_modes()
def test_shapes():
    shapes = [
        (),
        (1,),
        (42,),
        (480, 640, 3),
        (1, 2, 3, 4),
        (1, 2, 3, 4, 5),
        (1, 2, 3, 4, 5, 6),
        (1, 2, 3, 4, 5, 6, 7),
        (1, 2, 3, 4, 5, 6, 7, 6),
        (1, 2, 3, 4, 5, 6, 7, 6, 5),
        (1, 2, 3, 4, 5, 6, 7, 6, 5, 4),
    ]
    for shape in shapes:
        tensor = ndd.tensor(np.full(shape, 5, dtype=np.int32))
        assert tensor.ndim == len(shape)
        assert tensor.shape == shape
        assert tensor.size == np.prod(shape)
        assert tensor.nbytes == tensor.size * tensor.dtype.bytes
        assert tensor.itemsize == tensor.dtype.bytes
        assert tensor.dtype == ndd.int32
        assert tensor.device == ndd.Device("cpu")
        assert tensor.layout is None


@eval_modes()
def test_layout():
    t = ndd.tensor(np.zeros((480, 640, 3), dtype=np.int32))
    assert t.layout is None
    t = ndd.tensor(np.zeros((480, 640, 3), dtype=np.int32), layout="HWC")
    assert t.layout == "HWC"
    with assert_raises(ValueError, glob="dimensions"):
        t = ndd.tensor(np.zeros((480, 640, 3), dtype=np.int32), layout="DHWC")


@eval_modes()
def test_layout_change():
    t = ndd.as_tensor(np.zeros((480, 640, 3), dtype=np.int32), layout="HWC")
    t2 = ndd.as_tensor(t, layout="ABC")
    t3 = ndd.as_tensor(t + 5, layout="XYZ")
    t4 = ndd.as_tensor(t._storage, layout="JKL")
    assert t.layout == "HWC"
    assert t2.layout == "ABC"
    assert t3.layout == "XYZ"
    assert t4.layout == "JKL"


@eval_modes()
def test_shape_slice():
    t = ndd.tensor(np.zeros((5, 6, 7, 10), dtype=np.int32))
    s = t[1:3, 2:5, 3:7, 4:9]
    assert s.shape == (2, 3, 4, 5)


@eval_modes()
def test_shape_slices_multi():
    t = ndd.tensor(np.zeros((5, 6, 7, 10), dtype=np.int32), layout="DHWC")
    s = t[1:3, ..., 4:9]
    assert s.layout == "DHWC"
    assert s.shape == (2, 6, 7, 5)
    s = s[:, 2:5, 3:7, :]
    assert s.layout == "DHWC"
    assert s.shape == (2, 3, 4, 5)
    s = s[0, ..., 0]
    assert s.shape == (3, 4)
    assert s.layout == "HW"


@eval_modes()
def test_shape_slice_dim_removal():
    t = ndd.tensor(np.zeros((5, 6, 7, 10), dtype=np.int32), layout="ABCD")
    s = t[:-1, 0, -2:, 0]
    assert s.shape == (4, 2)
    assert s.layout == "AC"


@eval_modes()
def test_shape_slice_dim_removal_trailing_dims():
    t = ndd.tensor(np.zeros((5, 6, 7), dtype=np.int32), layout="HWC")
    s = t[0]
    assert s.shape == (6, 7)
    assert s.layout == "WC"
    s = t[:, 0]
    assert s.shape == (5, 7)
    assert s.layout == "HC"
    s = t[1:3, 0]
    assert s.shape == (2, 7)
    assert s.layout == "HC"


@eval_modes()
def test_shape_slice_multi_dim_removal():
    t = ndd.tensor(np.zeros((5, 6, 7, 10), dtype=np.int32))
    s = t[:-1, 0, -2:, 0]
    assert s.shape == (4, 2)
    s = s[:-1, 0]
    assert s.shape == (3,)


@eval_modes()
def test_tensor_subscript():
    t = ndd.tensor([[1, 2, 3], [4, 5, 6]], dtype=ndd.int32)
    x = t[1, 1]
    assert asnumpy(x) == 5
    assert x.dtype == ndd.int32


@eval_modes()
@params(("cpu",), ("gpu",))
def test_tensor_subscript_swapped_ends_with_stride(device_type):
    data = np.arange(5, dtype=np.int32)
    t = ndd.tensor(data, device=device_type)
    for r in [
        slice(3, 0, 3),
        slice(3, 1, 2),
        slice(1, 3, -2),
        slice(0, 4, -3),
        slice(-1, -6, 3),
    ]:
        x = t[r]
        assert x.shape == (0,)
        result = asnumpy(x)
        assert result.dtype == data.dtype
        assert np.array_equal(result, data[r])


@eval_modes()
def test_tensor_subscript_negative_step():
    t = ndd.tensor([0, 1, 2, 3, 4, 5], dtype=ndd.int32)
    x = t[-1:1:-1]
    assert x.shape == (4,)
    assert np.array_equal(asnumpy(x), np.int32([5, 4, 3, 2]))

    x = t[::-1]
    assert x.shape == (6,)
    assert np.array_equal(asnumpy(x), np.int32([5, 4, 3, 2, 1, 0]))

    y = x[:-1]
    assert y.shape == (5,)
    assert np.array_equal(asnumpy(y), np.int32([5, 4, 3, 2, 1]))

    z = x[::2]
    assert z.shape == (3,)
    assert np.array_equal(asnumpy(z), np.int32([5, 3, 1]))


@eval_modes()
def test_tensor_copy_constructor_invocation_result():
    t = ndd.tensor(np.array([[1, 2, 3], [4, 5, 6]], dtype=np.int32), device="cpu")
    t_gpu = t.gpu()  # invocation result - lazy copy
    t_gpu2 = ndd.Tensor(t_gpu)
    assert t_gpu2.device == ndd.Device("gpu")
    assert t_gpu2.dtype == ndd.int32
    assert t_gpu2.shape == (2, 3)
    assert np.array_equal(asnumpy(t_gpu2), asnumpy(t_gpu))


@eval_modes()
@attr("multi_gpu")
def test_cross_device_copy():
    if _b.GetCUDADeviceCount() < 2:
        raise SkipTest("At least 2 devices needed for the test")
    c0 = ndd.tensor([[1, 2, 3], [4, 5, 6]], dtype=ndd.int32)
    g0 = c0.to_device("gpu:0")
    g1 = g0.to_device("gpu:1")
    c1 = g1.cpu()
    assert np.array_equal(asnumpy(c0), asnumpy(c1))
    g0 = g1.to_device("gpu:0")
    c0 = g0.cpu()
    assert np.array_equal(asnumpy(c0), asnumpy(c1))


@eval_modes()
@params(("cpu",), ("gpu",))
def test_slice_device(device_type):
    t = ndd.tensor([1, 2, 3], device=device_type)

    device = ndd.Device(device_type)
    assert t.device == device
    assert t[1].device == device
    assert t[0:2].device == device
    assert t[:].device == device


def test_join():
    data = np.array([1, 2, 3, 4], dtype=np.int8)
    same = ndd.cat(data)
    assert np.array_equal(data, same)
    stacked = ndd.stack(data, data)
    assert np.array_equal(stacked, np.stack([data, data]))


def int_range(*args):
    return np.arange(*args, dtype=np.int32)


def contiguous_uniform(device_type):
    b = ndd.batch(int_range(120).reshape(8, 15), layout="X", device=device_type)
    assert b.batch_size == 8
    return b


def noncontiguous_uniform(device_type):
    b = ndd.as_batch(
        [int_range(42 * i, 42 * (i + 1)) for i in range(13)], layout="X", device=device_type
    )
    assert b.batch_size == 13
    assert b.shape == [(42,)] * 13
    return b


def ragged(device_type):
    return ndd.as_batch(
        [[1, 2, 3], [4, 5, 6, 7, 8, 9], [], [10, 11, 12, 13]], layout="X", device=device_type
    )


@eval_modes()
@cartesian_params(
    ("cpu", "gpu"),
    ("cpu", "gpu"),
    (False, True),
    (None, ndd.float32),
    (None, "AB"),
    (contiguous_uniform, noncontiguous_uniform, ragged),
)
def test_batch_to_tensor(src_device, target_device, force_copy, dtype, layout, data_factory):
    def ref(batch):
        return ndd.stack(*ndd.pad(batch).tensors, axis_name="N").evaluate()

    pad = data_factory == ragged  # only apply padding when necessary

    def check(batch):
        if force_copy:
            t = ndd.tensor(batch, device=target_device, dtype=dtype, layout=layout, pad=pad)
        else:
            t = ndd.as_tensor(batch, device=target_device, dtype=dtype, layout=layout, pad=pad)
        assert t.device.device_type == target_device
        assert t.layout == ("NX" if layout is None else layout)
        assert t.dtype == (batch.dtype if dtype is None else dtype)
        assert isinstance(t, ndd.Tensor)
        t_cpu = t.cpu().evaluate()
        t_ref = ref(batch).cpu().evaluate()
        assert np.array_equal(t_cpu, t_ref), f"{t_cpu}\n != \n{t_ref}"

    data = data_factory(src_device)
    check(data)


def test_batch_to_tensor_no_pad_error():
    data = ragged("cpu")
    with assert_raises(ValueError):
        ndd.as_tensor(data, pad=False).evaluate()


@eval_modes()
@params(
    (np.int32,),
    (np.float32,),
    (np.uint8,),
)
def test_from_readonly_numpy(dtype):
    data = np.array([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    data.flags.writeable = False
    t = ndd.as_tensor(data).evaluate()
    assert np.array_equal(np.array(t._storage), data)
    assert t.shape == (2, 3)


@eval_modes()
@attr("pytorch")
def test_tensor_gpu_cai_fallback():
    """When __dlpack__ raises TypeError (protocol mismatch), GPU Tensor falls back to
    __cuda_array_interface__. BufferError is not caught on GPU to avoid bypassing
    producer synchronization contracts."""
    import torch

    class _TypeErrorDlpack:
        def __init__(self, t):
            self._t = t

        @property
        def __cuda_array_interface__(self):
            return self._t.__cuda_array_interface__

        def __dlpack__(self, **kwargs):
            raise TypeError("DLPack stream keyword not supported")

        def __dlpack_device__(self):
            return (2, self._t.device.index)  # kDLCUDA

    data = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cuda", dtype=torch.int32)
    t = ndd.tensor(_TypeErrorDlpack(data), device="gpu").evaluate()
    assert t.device == ndd.Device("gpu")
    assert t.dtype == ndd.int32
    assert np.array_equal(asnumpy(t), data.cpu().numpy())


@eval_modes()
def test_from_readonly_numpy_scalar():
    data = np.array(42, dtype=np.int32)
    data.flags.writeable = False
    t = ndd.as_tensor(data).evaluate()
    assert int(np.array(t._storage)) == 42


@eval_modes()
@cartesian_params(
    ("cpu", "gpu"),
    (
        (5, True),
        (0, False),
        ([-1], True),
        ([[0.0]], False),
        ([[[0.5]]], True),
        (np.array(True), True),
        (np.array([[False]]), False),
    ),
)
def test_bool_single_element(device_type, data_and_expected):
    data, expected = data_and_expected
    t = ndd.tensor(data, device=device_type)
    assert bool(t) is expected
    assert (not t) is not expected


@eval_modes()
@params(("cpu",), ("gpu",))
def test_bool_lazy_result(device_type):
    t = ndd.tensor([[3]], device=device_type)
    assert not (t - 3)
    assert t + 1


@eval_modes()
@cartesian_params(
    ("cpu", "gpu"),
    (np.zeros((0,)), np.zeros((0, 1)), [1, 2], [[0], [0]], np.ones((2, 3))),
)
def test_bool_ambiguous(device_type, data):
    t = ndd.tensor(data, device=device_type)
    message = "*truth value*ambiguous*"
    if t.size > 1:
        message += "`all`*`any`*"

    with assert_raises(ValueError, glob=message):
        bool(t)
    with assert_raises(ValueError, glob=message):
        if t:
            pass


@eval_modes()
@cartesian_params(
    ("cpu", "gpu"),
    (
        (np.complex64, ndd.complex64),
        (np.complex128, ndd.complex128),
    ),
)
def test_complex_tensor(device_type, dtypes):
    np_dtype, ndd_dtype = dtypes
    data = np.array([[1 + 2j, -3.5 + 0.25j], [0 - 1j, 4.25 + 0j]], dtype=np_dtype)
    t = ndd.tensor(data, device=device_type)
    assert t.dtype == ndd_dtype
    assert np.array_equal(asnumpy(t), data)


@eval_modes(ndd.EvalMode.sync_cpu, ndd.EvalMode.sync_full)
@cartesian_params(("cpu", "gpu"), (np.complex64, np.complex128))
def test_complex_cast_error(device_type, np_dtype):
    t = ndd.tensor(np.array([1 + 2j, -3.5 + 0.25j], dtype=np_dtype), device=device_type)
    with assert_raises(RuntimeError, glob="*Invalid input type*"):
        ndd.cast(t, dtype=ndd.float32).evaluate()


@eval_modes()
@params(1 + 2j, [1 + 2j, -3.5 + 0.25j])
def test_complex_from_python(data):
    t = ndd.tensor(data)
    assert t.dtype == ndd.complex64
    assert np.array_equal(asnumpy(t), np.array(data, dtype=np.complex64))

    t128 = ndd.tensor(data, dtype=ndd.complex128)
    assert t128.dtype == ndd.complex128
    assert np.array_equal(asnumpy(t128), np.array(data, dtype=np.complex128))
