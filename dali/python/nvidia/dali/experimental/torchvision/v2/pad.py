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

import collections
from types import NoneType
from typing import Sequence, Union, Literal

import nvidia.dali as dali
import nvidia.dali.fn as fn

from .operator import (
    Operator,
    get_HWC_from_layout_pipeline,
    ArgumentValidateRule,
    _ValidateIfNonNegative,
)


class _PadBase(Operator):
    """
    Base class for padding operators.

    Set ``border_type`` in child class to the desired border type.

    Parameters
    ----------
    padding : int or sequence
        Padding on each border. If a single int or a sequence of length 1 is provided this is
        used to pad all borders. If sequence of length 2 is provided this is the padding on
        left/right and top/bottom respectively. If a sequence of length 4 is provided this is the
        padding for the left, top, right and bottom borders respectively.
    fill : number or tuple or dict, optional, default = 0
        Pixel fill value used when the padding_mode is constant.
    device : Literal["cpu", "gpu"], optional, default = "cpu"
        Device to use for the padding. Can be ``"cpu"`` or ``"gpu"``.
    """

    preprocess_data = get_HWC_from_layout_pipeline
    border_type = ""

    @classmethod
    def get_padding(cls, padding):
        if isinstance(padding, int):
            return (
                padding,
                padding,
                padding,
                padding,
            )
        elif isinstance(padding, Sequence):
            if len(padding) == 1:
                return (padding[0], padding[0], padding[0], padding[0])
            elif len(padding) == 2:
                return (padding[0], padding[1], padding[0], padding[1])
            elif len(padding) == 4:
                return tuple(padding)

        raise TypeError(
            f"Padding must be an int or a sequence of length 1, 2 or 4, got {type(padding)}"
        )

    def __init__(
        self,
        padding: int | Sequence[int],
        fill: Union[
            int,
            float,
            Sequence[int],
            Sequence[float],
            None,
            dict[
                type | str,
                int
                | float
                | collections.abc.Sequence[int]
                | collections.abc.Sequence[float]
                | NoneType,
            ],
        ] = 0,
        device: Literal["cpu", "gpu"] = "cpu",
    ):
        super().__init__(device=device)
        self.pad_left, self.pad_top, self.pad_right, self.pad_bottom = _PadBase.get_padding(padding)
        self.fill = fill
        self.border_type = type(self).border_type

    def _kernel(self, data_input):
        """
        Applies the padding to the input data using the ``fn.slice`` operator.

        Parameters
        ----------
        data_input : Tensor
            Input data to apply the padding to.

        Returns
        -------
        Tensor
            Padded data.
        """
        input_height, input_width, _, data_input = data_input

        data_input = fn.slice(
            data_input,
            fn.stack(
                fn.cast(-self.pad_left, dtype=dali.types.INT64),
                fn.cast(-self.pad_top, dtype=dali.types.INT64),
            ),  # __anchor
            fn.stack(
                input_width + self.pad_right + self.pad_left,
                input_height + self.pad_bottom + self.pad_top,
            ),  # __shape
            out_of_bounds_policy=self.border_type,
            fill_values=self.fill,
            device=self.device,
            axis_names="WH",
        )

        return data_input


class PadConstant(_PadBase):
    """
    Implementation of padding with a constant value.
    """

    border_type = "pad"


class PadEdge(_PadBase):
    """
    Implementation of padding with edges,e.g.:
    input: [1, 2, 3, 4, 5, 6]
    padded: [1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6]
    """

    border_type = "clamp"


class PadSymmetric(_PadBase):
    """
    Implementation of symmetric padding:
    input: [1, 2, 3, 4, 5, 6]
    padded: [3, 2, 1, 1, 2, 3, 4, 5, 6, 6, 5, 4]
    notice, that the first value in padding is repeated
    """

    border_type = "reflect_1001"


class PadReflect(_PadBase):
    """
    Implementation of reflection padding:
    input: [1, 2, 3, 4, 5, 6]
    padded: [3, 2, 1,  2, 3, 4, 5, 6, 5, 4]
    notice, that the first value in padding is not repeated
    """

    border_type = "reflect_101"


PADDING_CLASS = {
    "constant": PadConstant,
    "edge": PadEdge,
    "reflect": PadReflect,
    "symmetric": PadSymmetric,
}


class _ValidatePaddingMode(ArgumentValidateRule):
    """
    Verifies the PaddingMode

    Parameters
    ----------
    padding_mode : Literal["constant", "edge", "reflect", "symmetric"], optional,
    """

    @classmethod
    def verify(cls, *, padding_mode, **_) -> None:
        if padding_mode not in PADDING_CLASS.keys():
            raise ValueError(
                f"Invalid padding mode, expected {list(PADDING_CLASS.keys())}"
                f", got {padding_mode}"
            )


class Pad:
    """
    Pad the input on all sides with the given ``padding_mode`` type and ``fill`` value.

    Parameters
    ----------
    padding : int or sequence
        Padding on each border. If a single int or a sequence of length 1 is provided this is
        used to pad all borders. If sequence of length 2 is provided this is the padding on
        left/right and top/bottom respectively. If a sequence of length 4 is provided this is the
        padding for the left, top, right and bottom borders respectively.
    fill : number or tuple or dict, optional, default = 0
        Pixel fill value used when the padding_mode is constant.
    padding_mode : Literal["constant", "edge", "reflect", "symmetric"], optional,
        Type of padding. Should be: constant, edge, reflect or symmetric. Default is “constant”.
            constant: pads with a constant value, this value is specified with ``fill``
            edge: pads with the last value at the edge of the image.
            reflect: pads with reflection of image without repeating the last value on the edge.
                For example, padding [1, 2, 3, 4] with 2 elements on both sides in reflect mode
                will result in [3, 2, 1, 2, 3, 4, 3, 2]
            symmetric: pads with reflection of image repeating the last value on the edge.
                For example, padding [1, 2, 3, 4] with 2 elements on both sides in symmetric mode
                will result in [2, 1, 1, 2, 3, 4, 4, 3]
    device : Literal["cpu", "gpu"], optional, default = "cpu"
    """

    def __init__(
        self,
        padding: int | Sequence[int],
        fill: Union[
            int,
            float,
            Sequence[int],
            Sequence[float],
            None,
            dict[
                type | str,
                Union[
                    int,
                    float,
                    collections.abc.Sequence[int],
                    collections.abc.Sequence[float],
                    NoneType,
                ],
            ],
        ] = 0,
        padding_mode: Literal["constant", "edge", "reflect", "symmetric"] = "constant",
        device: Literal["cpu", "gpu"] = "cpu",
    ):
        # This is not done in PaddingBase, because it is too late for that check there
        _ValidatePaddingMode.verify(padding_mode=padding_mode)
        _ValidateIfNonNegative.verify(values=padding, name="padding")

        self.device = device
        self.pad = PADDING_CLASS[padding_mode](padding, fill, device)

    def _invoke(self, data_input):
        """
        Private method is used to execute operator from a Compose pipeline

        Note: Do not call directly this is to unify the architecture with the Operator class
        """
        return self.pad._invoke(data_input)

    def __call__(self, data_input):
        """
        Torchvision creates callable objects, but DALI Torchvision needs to implement a pipeline.
        The pipeline is implemented in Compose class and uses _invoke to execute operators' logic.

        Note: this method is to unify the architecture with the Operator class
        """
        raise RuntimeError(
            f"Operator {self!r} is not directly callable. Use it only inside Compose pipeline."
        )
