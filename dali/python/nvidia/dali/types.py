# Copyright (c) 2017-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# pylint: disable=no-name-in-module,unused-import
from enum import Enum, unique
import ctypes
import re
from nvidia.dali import backend_impl

from nvidia.dali._backend_enums import (
    DALIDataType as DALIDataType,
    DALIImageType as DALIImageType,
    DALIInterpType as DALIInterpType,
)

# TODO: Handle forwarding imports from backend_impl
from nvidia.dali.backend_impl.types import *  # noqa: F401, F403

try:
    from nvidia.dali import tfrecord as tfrec

    _tfrecord_support = True
except ImportError:
    _tfrecord_support = False


def _to_list(func):
    def _to_list_instance(val):
        if isinstance(val, (list, tuple)):
            return [func(v) for v in val]
        else:
            return [func(val)]

    return _to_list_instance


def _not_implemented(val):
    raise NotImplementedError()


_known_types = {
    DALIDataType.INT8: ("int", int),
    DALIDataType.INT16: ("int", int),
    DALIDataType.INT32: ("int", int),
    DALIDataType.INT64: ("int", int),
    DALIDataType.UINT8: ("int", int),
    DALIDataType.UINT16: ("int", int),
    DALIDataType.UINT32: ("int", int),
    # DALIDataType.UINT64: ("int", int), # everything else fits into the Python int
    DALIDataType.FLOAT: ("float", float),
    DALIDataType.BOOL: ("bool", bool),
    DALIDataType.STRING: ("str", str),
    DALIDataType._BOOL_VEC: ("bool", _to_list(bool)),
    DALIDataType._INT32_VEC: ("int", _to_list(int)),
    DALIDataType._INT64_VEC: ("int", _to_list(int)),
    DALIDataType._STRING_VEC: ("str", _to_list(str)),
    DALIDataType._FLOAT_VEC: ("float", _to_list(float)),
    DALIDataType.IMAGE_TYPE: ("nvidia.dali.types.DALIImageType", lambda x: DALIImageType(int(x))),
    DALIDataType.DATA_TYPE: ("nvidia.dali.types.DALIDataType", lambda x: DALIDataType(int(x))),
    DALIDataType.INTERP_TYPE: (
        "nvidia.dali.types.DALIInterpType",
        lambda x: DALIInterpType(int(x)),
    ),
    DALIDataType.TENSOR_LAYOUT: (":ref:`layout str<layout_str_doc>`", lambda x: str(x)),
    DALIDataType.PYTHON_OBJECT: ("object", lambda x: x),
    DALIDataType._TENSOR_LAYOUT_VEC: (
        ":ref:`layout str<layout_str_doc>`",
        _to_list(lambda x: str(x)),
    ),
    DALIDataType._DATA_TYPE_VEC: (
        "nvidia.dali.types.DALIDataType",
        _to_list(lambda x: DALIDataType(int(x))),
    ),
}

_vector_types = {
    DALIDataType._BOOL_VEC: DALIDataType.BOOL,
    DALIDataType._INT32_VEC: DALIDataType.INT32,
    DALIDataType._INT64_VEC: DALIDataType.INT64,
    DALIDataType._STRING_VEC: DALIDataType.STRING,
    DALIDataType._FLOAT_VEC: DALIDataType.FLOAT,
    DALIDataType._TENSOR_LAYOUT_VEC: DALIDataType.TENSOR_LAYOUT,
    DALIDataType._DATA_TYPE_VEC: DALIDataType.DATA_TYPE,
}

if _tfrecord_support:
    _known_types[DALIDataType.FEATURE] = ("nvidia.dali.tfrecord.Feature", tfrec.Feature)
    _known_types[DALIDataType._FEATURE_VEC] = (
        "nvidia.dali.tfrecord.Feature or " "list of nvidia.dali.tfrecord.Feature",
        _to_list(tfrec.Feature),
    )
    _known_types[DALIDataType._FEATURE_DICT] = (
        "dict of (string, nvidia.dali.tfrecord.Feature)",
        _not_implemented,
    )


def _type_name_convert_to_string(dtype, allow_tensors, api="fn"):
    if dtype in _known_types:
        type_name = _known_types[dtype][0]
        if dtype in _enum_types:
            type_name = f":class:`{type_name}`"
        ret = type_name
        if dtype in _vector_types:
            ret += " or list of " + type_name
        if allow_tensors:
            if api == "dynamic":
                ret += " or Tensor/Batch of " + type_name
            else:
                ret += " or TensorList of " + type_name
        return ret
    else:
        raise RuntimeError(str(dtype) + " does not correspond to a known type.")


def _type_convert_value(dtype, val):
    if dtype not in _known_types:
        raise RuntimeError(str(dtype) + " does not correspond to a known type.")
    # handle non-0 numpy 1 element tensors that cannot be direclty converted to scalars
    if item := getattr(val, "item", None):
        val = item()
    return _known_types[dtype][1](val)


def _vector_element_type(dtype):
    if dtype not in _vector_types:
        raise RuntimeError(str(dtype) + " is not a vector type.")
    return _vector_types[dtype]


def _default_converter(dtype, default_value):
    if dtype in _enum_types:
        return str(_type_convert_value(dtype, default_value))
    else:
        return repr(_type_convert_value(dtype, default_value))


# avoid importing NumPy if to_numpy_type is not called to break strong NumPy dependency
_numpy_types = None


def to_numpy_type(dali_type):
    """
    Converts DALIDataType to NumPy type

    Args
    ----
    dali_type: DALIDataType
               Input type to convert
    """
    import numpy as np

    global _numpy_types
    if _numpy_types is None:
        _numpy_types = {
            DALIDataType.UINT8: np.uint8,
            DALIDataType.UINT16: np.uint16,
            DALIDataType.UINT32: np.uint32,
            DALIDataType.UINT64: np.uint64,
            DALIDataType.INT8: np.int8,
            DALIDataType.INT16: np.int16,
            DALIDataType.INT32: np.int32,
            DALIDataType.INT64: np.int64,
            DALIDataType.FLOAT16: np.float16,
            DALIDataType.FLOAT: np.float32,
            DALIDataType.FLOAT64: np.float64,
            DALIDataType.BOOL: np.bool_,
            DALIDataType.COMPLEX64: np.complex64,
            DALIDataType.COMPLEX128: np.complex128,
        }

    return _numpy_types[dali_type]


@unique
class PipelineAPIType(Enum):
    """Pipeline API type"""

    BASIC = 0
    ITERATOR = 1
    SCHEDULED = 2


class CUDAStream:
    """Wrapper class for a CUDA stream."""

    def __init__(self, ptr=0):
        self._ptr = ptr

    @property
    def ptr(self):
        """Raw CUDA stream pointer, stored as uint64."""
        return self._ptr


_bool_types = [DALIDataType.BOOL]
_int_types = [
    DALIDataType.INT8,
    DALIDataType.INT16,
    DALIDataType.INT32,
    DALIDataType.INT64,
    DALIDataType.UINT8,
    DALIDataType.UINT16,
    DALIDataType.UINT32,
    DALIDataType.UINT64,
]
_float_types = [DALIDataType.FLOAT16, DALIDataType.FLOAT, DALIDataType.FLOAT64]

_int_like_types = _bool_types + _int_types
_all_types = _bool_types + _int_types + _float_types

_enum_types = [DALIDataType.IMAGE_TYPE, DALIDataType.DATA_TYPE, DALIDataType.INTERP_TYPE]


class ScalarConstant(object):
    """
    .. note::
        This class should not be instantiated directly; use :func:`Constant` function
        with appropriate arguments to create instances of this class.

    Wrapper for a constant value that can be used in DALI :ref:`mathematical expressions`
    and applied element-wise to the results of DALI Operators representing Tensors in
    :meth:`nvidia.dali.Pipeline.define_graph` step.

    ScalarConstant indicates what type should the value be treated as with respect
    to type promotions. In mathematical expressions, integer values must fit both
    `dtype` and `int64`; floating point values are passed to the backend as `float32`.
    Python builtin types `bool`, `int` and `float` will be marked to indicate
    :const:`nvidia.dali.types.DALIDataType.BOOL`, :const:`nvidia.dali.types.DALIDataType.INT32`,
    and :const:`nvidia.dali.types.DALIDataType.FLOAT` respectively.

    Args
    ----
    value: bool or int or float
        The constant value to be passed to DALI expression.
    dtype: DALIDataType, optional
        Target type of the constant to be used in types promotions.
    """

    def __init__(self, value, dtype=None):
        self.shape = []
        value_dtype = getattr(value, "dtype", None)  # handle 0D tensors and numpy scalars
        if value_dtype is not None:
            dali_type = to_dali_type(value.dtype)
            if dali_type in _int_types:
                value = int(value.item())
            elif dali_type in _float_types:
                value = float(value.item())
            elif dali_type in _bool_types:
                value = bool(value.item())
            else:
                value = value.item()
            if dtype is None:
                dtype = dali_type

        if not isinstance(value, (bool, int, float)):
            raise TypeError(
                f"Expected scalar value of type 'bool', 'int' or 'float', got {type(value)}."
            )

        if dtype:
            self.dtype = dtype
            if self.dtype in _bool_types:
                self.value = bool(value)
            elif self.dtype in _int_types:
                self.value = int(value)
            elif self.dtype in _float_types:
                self.value = float(value)
            else:
                raise TypeError(f"DALI ScalarConstant can only hold one of: {_all_types} types.")
        elif isinstance(value, bool):
            self.value = value
            self.dtype = DALIDataType.BOOL
        elif isinstance(value, int):
            self.value = value
            self.dtype = DALIDataType.INT32
        elif isinstance(value, float):
            self.value = value
            self.dtype = DALIDataType.FLOAT

    def bool(self):
        return ScalarConstant(self.value, DALIDataType.BOOL)

    def int8(self):
        return ScalarConstant(self.value, DALIDataType.INT8)

    def int16(self):
        return ScalarConstant(self.value, DALIDataType.INT16)

    def int32(self):
        return ScalarConstant(self.value, DALIDataType.INT32)

    def int64(self):
        return ScalarConstant(self.value, DALIDataType.INT64)

    def uint8(self):
        return ScalarConstant(self.value, DALIDataType.UINT8)

    def uint16(self):
        return ScalarConstant(self.value, DALIDataType.UINT16)

    def uint32(self):
        return ScalarConstant(self.value, DALIDataType.UINT32)

    def uint64(self):
        return ScalarConstant(self.value, DALIDataType.UINT64)

    def float16(self):
        return ScalarConstant(self.value, DALIDataType.FLOAT16)

    def float32(self):
        return ScalarConstant(self.value, DALIDataType.FLOAT)

    def float64(self):
        return ScalarConstant(self.value, DALIDataType.FLOAT64)

    def __eq__(self, other):
        if isinstance(other, ScalarConstant):
            return self.value == other.value and self.dtype == other.dtype
        # Delegate the call to the `__eq__` of other object, most probably a `DataNode`
        return other.__eq__(self)

    def __ne__(self, other):
        if isinstance(other, ScalarConstant):
            return self.value != other.value or self.dtype != other.dtype
        # Delegate the call to the `__ne__` of other object, most probably a `DataNode`
        return other.__ne__(self)

    def __bool__(self):
        if self.dtype in _int_like_types:
            return bool(self.value)
        raise TypeError(
            f"DALI ScalarConstant must be converted to one of bool or int types: "
            f"({_int_like_types}) explicitly before casting to builtin `bool`."
        )

    def __int__(self):
        if self.dtype in _int_like_types:
            return int(self.value)
        raise TypeError(
            f"DALI ScalarConstant must be converted to one of bool or int types: "
            f"({_int_like_types}) explicitly before casting to builtin `int`."
        )

    def __float__(self):
        if self.dtype in _float_types:
            return self.value
        raise TypeError(
            f"DALI ScalarConstant must be converted to one of the float types: "
            f"({_float_types}) explicitly before casting to builtin `float`."
        )

    def __str__(self):
        return "{}:{}".format(self.value, self.dtype)

    def __repr__(self):
        return "{}".format(self.value)


def _is_scalar_shape(shape):
    return (
        shape is None or shape == () or shape == [] or shape == 1 or shape == [1] or shape == (1,)
    )  # legacy pseudo-scalars


def _is_true_scalar(value):
    return len(getattr(value, "shape", ())) == 0


def _is_mxnet_array(value):
    return "mxnet.ndarray.ndarray.NDArray" in str(type(value))


def _is_torch_tensor(value):
    return "torch.Tensor" in str(type(value))


def _is_numpy_array(value):
    type_name = str(type(value))
    return (
        "numpy.ndarray" in type_name
        or "numpy.int" in type_name
        or "numpy.uint" in type_name
        or "numpy.float" in type_name
    )


def _raw_cuda_stream(stream_obj):
    if stream_obj is None:
        return None
    elif isinstance(stream_obj, backend_impl.Stream):
        return stream_obj.handle
    elif x := getattr(stream_obj, "__cuda_stream__", None):  # __cuda_stream__ protocol
        return x()[1]
    elif (x := getattr(stream_obj, "cuda_stream", None)) is not None:  # torch
        return x
    elif isinstance(stream_obj, int):
        return stream_obj
    elif (x := getattr(stream_obj, "ptr", None)) is not None:  # cupy
        return stream_obj.ptr
    elif isinstance(stream_obj, ctypes.c_void_p):
        return stream_obj.value
    elif (x := getattr(stream_obj, "handle", None)) is not None:
        return x
    else:
        raise TypeError(f"Cannot interpret the object {stream_obj} as a CUDA stream.")


def _get_default_stream_for_array(array):
    if isinstance(array, list) and len(array):
        array = array[0]
    if isinstance(array, (backend_impl.TensorListGPU, backend_impl.TensorGPU)):
        return array.stream
    if _is_torch_tensor(array):
        if not array.is_cuda:
            return None
        import torch

        return _raw_cuda_stream(torch.cuda.current_stream())
    elif _is_cupy_array(array):
        import cupy

        return _raw_cuda_stream(cupy.cuda.get_current_stream())
    else:
        return None


def _raw_cuda_stream_ptr(stream_obj):
    raw_stream = _raw_cuda_stream(stream_obj)
    return None if raw_stream is None else ctypes.c_void_p(raw_stream)


def _get_device_id_for_array(array):
    if isinstance(array, list) and len(array):
        array = array[0]
    if _is_torch_tensor(array):
        return array.device.index
    elif _is_cupy_array(array):
        return array.device
    elif _is_mxnet_array(array):
        return array.context.device_id
    else:
        return None


_cupy_array_type_regex = re.compile(r".*cupy.*\..*ndarray.*")  # noqa: W605


def _is_cupy_array(value):
    return _cupy_array_type_regex.match(str(type(value)))


# common type names used by numpy, torch and possibly
_type_name_to_dali_type = {
    "bool": DALIDataType.BOOL,
    "bool_": DALIDataType.BOOL,
    "boolean": DALIDataType.BOOL,
    "int8": DALIDataType.INT8,
    "sbyte": DALIDataType.INT8,
    "uint8": DALIDataType.UINT8,
    "byte": DALIDataType.UINT8,
    "ubyte": DALIDataType.UINT8,
    "int16": DALIDataType.INT16,
    "short": DALIDataType.INT16,
    "uint16": DALIDataType.UINT16,
    "ushort": DALIDataType.UINT16,
    "int32": DALIDataType.INT32,
    "uint32": DALIDataType.UINT32,
    "int64": DALIDataType.INT64,
    "long": DALIDataType.INT64,
    "uint64": DALIDataType.UINT64,
    "ulong": DALIDataType.UINT64,
    "half": DALIDataType.FLOAT16,
    "float16": DALIDataType.FLOAT16,
    "float": DALIDataType.FLOAT,
    "float32": DALIDataType.FLOAT,
    "float64": DALIDataType.FLOAT64,
    "double": DALIDataType.FLOAT64,
    "complex": DALIDataType.COMPLEX64,
    "complex64": DALIDataType.COMPLEX64,
    "csingle": DALIDataType.COMPLEX64,
    "complex128": DALIDataType.COMPLEX128,
    "cdouble": DALIDataType.COMPLEX128,
}

dali_type_converters = []


def to_dali_type(framework_type):
    if isinstance(framework_type, type):
        t = framework_type.__qualname__  # handle np.int8, etc.
    else:
        t = str(framework_type)
    if t.startswith("torch."):
        t = t[6:]
    t = _type_name_to_dali_type.get(t)
    if t is None:
        raise TypeError(f"'{framework_type}' could not be converted into any known DALIDataType.")
    return t


def _is_compatible_array_type(value):
    return _is_numpy_array(value) or _is_mxnet_array(value) or _is_torch_tensor(value)


def _preprocess_constant_array_type(value, dtype=None):
    if _is_mxnet_array(value):
        # mxnet ndarray is not directly compatible with numpy.ndarray, but provides conversion
        value = value.asnumpy()
    if _is_numpy_array(value):
        import numpy as np

        # Double precision data is transported as float32.
        if value.dtype == np.float64:
            value = value.astype(np.float32)
        elif dtype is None and value.dtype in (np.int64, np.uint64):
            limits = np.iinfo(np.int32 if value.dtype == np.int64 else np.uint32)
            if value.size:
                min_value, max_value = value.min().item(), value.max().item()
                if min_value < limits.min or max_value > limits.max:
                    bad_value = min_value if min_value < limits.min else max_value
                    raise OverflowError(f"Integer {bad_value} out of range for {limits.dtype}")
            value = value.astype(limits.dtype)

    return value


def ConstantNode(device, value, dtype, shape, layout, **kwargs):
    data = value
    is_array = _is_compatible_array_type(value)
    if is_array:
        value = _preprocess_constant_array_type(value, dtype)

        # At this point value is a numpy array or a torch tensor. They have very similar API
        actual_type = to_dali_type(value.dtype)
        if dtype is None:
            dtype = actual_type
    else:

        def isseq(v):
            return isinstance(v, (list, tuple))

        if shape is None:
            shape = (len(value),) if isseq(value) else ()

        def _type_from_value_or_list(v):
            if not isseq(v):
                v = [v]

            has_floats = False
            has_ints = False
            has_bools = False
            has_enums = False
            enum_type = None
            for x in v:
                if isinstance(x, float):
                    has_floats = True
                elif isinstance(x, bool):
                    has_bools = True
                elif isinstance(x, int):
                    has_ints = True
                elif isinstance(x, (DALIDataType, DALIImageType, DALIInterpType)):
                    has_enums = True
                    enum_type = type(x)
                    break
                else:
                    raise TypeError("Unexpected type: " + str(type(x)))

            if has_enums:
                for x in v:
                    if not isinstance(x, enum_type):
                        raise TypeError(
                            f"Expected all elements of the input to be the "
                            f"same enum type: `{enum_type.__name__}` but got `{type(x).__name__}` "
                            f"for one of the elements."
                        )

            if has_enums:
                if issubclass(enum_type, DALIDataType):
                    return DALIDataType.DATA_TYPE
                elif issubclass(enum_type, DALIImageType):
                    return DALIDataType.IMAGE_TYPE
                elif issubclass(enum_type, DALIInterpType):
                    return DALIDataType.INTERP_TYPE
                else:
                    raise TypeError(
                        f"Unexpected enum type: `{enum_type.__name__}`, expected one of: "
                        "`nvidia.dali.types.DALIDataType`, `nvidia.dali.types.DALIImageType`, "
                        "or `nvidia.dali.types.DALIInterpType`."
                    )

            if has_floats:
                return DALIDataType.FLOAT
            if has_ints:
                return DALIDataType.INT32
            if has_bools:
                return DALIDataType.BOOL
            # empty list defaults to float
            return DALIDataType.FLOAT

        actual_type = _type_from_value_or_list(value)
        if dtype is None:
            dtype = actual_type

    if actual_type in (DALIDataType.COMPLEX64, DALIDataType.COMPLEX128) or dtype in (
        DALIDataType.COMPLEX64,
        DALIDataType.COMPLEX128,
    ):
        raise TypeError("Complex data types are not supported by Constant.")

    if is_array:
        if shape is not None:
            value = value.reshape(shape)
        else:
            shape = list(value.shape)  # torch uses torch.Size instead of list
        data = value.flatten().tolist()

    import nvidia.dali.fn as fn

    def _convert(x, type):
        if isinstance(x, (list, tuple)):
            return [type(y) for y in x]
        return type(x)

    isint = actual_type in _int_like_types
    idata = _convert(data, int) if isint else None
    fdata = None if isint else data
    if device is None:
        device = "cpu"

    return fn.constant(
        device=device, fdata=fdata, idata=idata, shape=shape, dtype=dtype, layout=layout, **kwargs
    )


def _is_scalar_value(value):
    if value is None:
        return True
    if isinstance(value, (bool, int, float)):
        return True
    return not _is_compatible_array_type(value) or _is_scalar_shape(value.shape)


def Constant(value, dtype=None, shape=None, layout=None, device=None, **kwargs):
    """Wraps a constant value which can then be used in
    :meth:`nvidia.dali.Pipeline.define_graph` pipeline definition step.

    If the `value` argument is a scalar and neither `shape`, `layout` nor
    `device` is provided, the function will return a :class:`ScalarConstant`
    wrapper object, which receives special, optimized treatment when used in
    :ref:`mathematical expressions`.

    Otherwise, the function creates a `dali.ops.Constant` node, which produces
    a batch of constant tensors.

    .. warning::
      Double precision arrays are not supported and will be silently downgraded to 32-bit.
      When `dtype` is not specified, 64-bit integer arrays are downgraded to 32 bits.

    Args
    ----
    value: `bool`, `int`, `float`, `DALIDataType` `DALIImageType`, `DALIInterpType`,
           a `list` or `tuple` thereof or a `numpy.ndarray`
        The constant value to wrap. If it is a scalar, it can be used as scalar
        value in mathematical expressions. Otherwise, it will produce a constant
        tensor node (optionally reshaped according to `shape` argument).
        If this argument is is a numpy array, a PyTorch tensor or an MXNet array,
        the values of `shape` and `dtype` will default to `value.shape` and `value.dtype`,
        respectively.
    dtype: DALIDataType, optional
        Target type of the constant.
    shape: list or tuple of int, optional
        Requested shape of the output. If `value` is a scalar, it is broadcast
        as to fill the requested shape. Otherwise, the number of elements in
        `value` must match the volume of the shape.
    layout: string, optional
        A string describing the layout of the constant tensor, e.g. "HWC"
    device: string, optional, "cpu" or "gpu"
        The device to place the constant tensor in. If specified, it forces
        the value to become a constant tensor node on given device,
        regardless of `value` type or `shape`.
    **kwargs: additional keyword arguments
        If present, it forces the constant to become a Constant tensor node
        and the arguments are passed to the `dali.ops.Constant` operator
    """

    def is_enum(value, dtype):
        # we force true scalar enums through a Constant node rather than using ScalarConstant
        # as they do not support any arithmetic operations
        if isinstance(value, (DALIDataType, DALIImageType, DALIInterpType)):
            return True
        elif dtype is not None and dtype in {
            DALIDataType.DATA_TYPE,
            DALIDataType.IMAGE_TYPE,
            DALIDataType.INTERP_TYPE,
        }:
            return True
        return False

    if (
        device is not None
        or (_is_compatible_array_type(value) and not _is_true_scalar(value))
        or isinstance(value, (list, tuple))
        or is_enum(value, dtype)
        or not _is_scalar_shape(shape)
        or kwargs
        or layout is not None
    ):
        return ConstantNode(device, value, dtype, shape, layout, **kwargs)
    else:
        return ScalarConstant(value, dtype)


class SampleInfo:
    """
    Describes the indices of a sample requested from :meth:`nvidia.dali.fn.external_source`

    :ivar idx_in_epoch: 0-based index of the sample within epoch
    :ivar idx_in_batch: 0-based index of the sample within batch
    :ivar iteration:    number of current batch within epoch
    :ivar epoch_idx:    number of current epoch
    """

    def __init__(self, idx_in_epoch, idx_in_batch, iteration, epoch_idx):
        self.idx_in_epoch = idx_in_epoch
        self.idx_in_batch = idx_in_batch
        self.iteration = iteration
        self.epoch_idx = epoch_idx


class BatchInfo:
    """
    Describes the batch requested from :meth:`nvidia.dali.fn.external_source`

    :ivar iteration:    number of current batch within epoch
    :ivar epoch_idx:    number of current epoch
    """

    def __init__(self, iteration, epoch_idx):
        self.iteration = iteration
        self.epoch_idx = epoch_idx
