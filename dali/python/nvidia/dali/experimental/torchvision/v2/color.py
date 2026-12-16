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

from typing import Sequence, Literal, Optional

from .operator import (
    ArgumentValidateRule,
    DataValidateRule,
    Operator,
    _ValidateIfRange,
    _ValidateIfNonNegative,
    _ValidateIfZeroOneRange,
    get_HWC_from_layout_pipeline,
)

import numpy as np
import nvidia.dali as dali
import nvidia.dali.fn as fn


class _ValidateBrightnessContrastSaturation(ArgumentValidateRule):
    """
    Verify Brightness, Contrast and Saturation values

    Parameters
    ----------
    brightness : float or tuple of float
        How much to jitter brightness.
    contrast : float or tuple of float
        How much to jitter contrast.
    saturation : float or tuple of float
        How much to jitter saturation.
    """

    @classmethod
    def _validate_param(cls, param: int | float | Sequence[int] | Sequence[float], name: str):
        if param is None:
            raise ValueError(f"{name} must not be None")

        _ValidateIfNonNegative.verify(values=param, name=name)

        if isinstance(param, (int, float)):
            param = (max(0, 1 - param), 1 + param)

        _ValidateIfRange.verify(values=param, name=name)

    @classmethod
    def verify(cls, *, saturation, brightness, contrast, **_) -> None:
        _ValidateBrightnessContrastSaturation._validate_param(brightness, "brightness")
        _ValidateBrightnessContrastSaturation._validate_param(saturation, "saturation")
        _ValidateBrightnessContrastSaturation._validate_param(contrast, "contrast")


class _ValidateHue(ArgumentValidateRule):
    """
    Verify Hue

    Parameters
    ----------
    hue : float or tuple of float
        How much to jitter hue.
    """

    @classmethod
    def verify(cls, *, hue, **_) -> None:
        if hue is None:
            raise ValueError("hue must not be None")

        if isinstance(hue, (int, float)):
            if hue < 0 or hue > 0.5:
                raise ValueError(
                    f"If hue is a single number, it must be non-negative and < 0.5, got {hue}"
                )
            hue = (-float(hue), float(hue))
        else:
            _ValidateIfRange.verify(values=hue, name="hue")

        if hue[0] < -0.5 or hue[1] > 0.5:
            raise ValueError(f"hue values should be between [-0.5, 0.5], but got {hue}")


class _ValidateGrayscaleInputLayout(DataValidateRule):
    """
    Verify if grayscale conversion is supported for the current input layout
    """

    @classmethod
    def verify(cls, data_input) -> None:

        layout = data_input.property("layout")[0]
        # If data layout is NHWC or NCHW, check the next character
        if layout == np.frombuffer(bytes("N", "utf-8"), dtype=np.uint8)[0]:
            layout = data_input.property("layout")[1]

        # CHW
        if layout == np.frombuffer(bytes("C", "utf-8"), dtype=np.uint8)[0]:
            raise NotImplementedError(
                "NCHW and CHW layout are not supported for Grayscale, expecting HWC or NHWC"
            )


def _get_BrightnessContrastSaturationHue(brightness, contrast, saturation, hue, random_function):
    """
    Gets random: brightness, contrast, saturation and hue.

    Parameters
    ----------
    brightness : float or tuple of float
        How much to jitter brightness.
    contrast : float or tuple of float
        How much to jitter contrast.
    saturation : float or tuple of float
        How much to jitter saturation.
    hue : float or tuple of float
        How much to jitter hue.
    """
    if brightness[0] == brightness[1]:
        brightness = brightness[0]
    else:
        brightness = random_function(range=brightness)

    if contrast[0] == contrast[1]:
        contrast = contrast[0]
    else:
        contrast = random_function(range=contrast)

    if saturation[0] == saturation[1]:
        saturation = saturation[0]
    else:
        saturation = random_function(range=saturation)

    if hue[0] == hue[1]:
        hue = hue[0]
    else:
        hue = random_function(range=hue)

    return brightness, contrast, saturation, hue


class ColorJitter(Operator):
    """
    Randomly change the brightness, contrast, saturation and hue of an image or video.

    Parameters
    ----------
    brightness : float or tuple of float (min, max)
        How much to jitter brightness. brightness_factor is chosen uniformly from
        [max(0, 1 - brightness), 1 + brightness] or the given [min, max]. Should be non negative
        numbers.
    contrast : float or tuple of float (min, max)
        How much to jitter contrast. contrast_factor is chosen uniformly from
        [max(0, 1 - contrast), 1 + contrast] or the given [min, max]. Should be non-negative
        numbers.
    saturation : float or tuple of float (min, max)
        How much to jitter saturation. saturation_factor is chosen uniformly from
        [max(0, 1 - saturation), 1 + saturation] or the given [min, max]. Should be non negative
        numbers.
    hue : float or tuple of float (min, max)
        How much to jitter hue. hue_factor is chosen uniformly from [-hue, hue] or the given
        [min, max]. Should have 0<= hue <= 0.5 or -0.5 <= min <= max <= 0.5. To jitter hue,
        the pixel values of the input image has to be non-negative for conversion to HSV space.
        DALI rotates hue linearly in YIQ, so results are close to but not identical to
        ``torchvision.transforms.v2.functional.adjust_hue``, which rotates in HSV. The gap
        grows with the angle, reaching roughly 24 degrees at a 90 degree rotation.
    device : Literal["cpu", "gpu"], optional, default = "cpu"
        Device to use for the color jitter. Can be ``"cpu"`` or ``"gpu"``.
    """

    arg_rules = [_ValidateBrightnessContrastSaturation, _ValidateHue]

    def _create_param(self, param: int | float | Sequence[int] | Sequence[float]):
        if isinstance(param, (int, float)):
            return (max(0.0, 1.0 - param), 1.0 + param)
        elif isinstance(param, Sequence):
            return tuple(float(x) for x in param)
        else:
            return float(param)

    def __init__(
        self,
        brightness: Optional[int | float | Sequence[float]] = 0.0,
        contrast: Optional[int | float | Sequence[int] | Sequence[float]] = 0.0,
        saturation: Optional[int | float | Sequence[int] | Sequence[float]] = 0.0,
        hue: Optional[int | float | Sequence[int] | Sequence[float]] = 0.0,
        device: Literal["cpu", "gpu"] = "cpu",
    ):
        super().__init__(
            device=device,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue,
        )

        self.brightness = self._create_param(brightness)
        self.contrast = self._create_param(contrast)
        self.saturation = self._create_param(saturation)

        self.hue = hue
        if isinstance(hue, (int, float)):
            self.hue = (-float(hue), float(hue))

    def _kernel(self, data_input):
        """
        Performs the color jitter using the ``fn.color_twist`` and ``fn.contrast`` operators.
        """
        # torchvision expresses hue as a fraction of a full turn (|hue| <= 0.5), while
        # fn.color_twist takes the hue delta in degrees.
        hue_degrees = tuple(float(h) * 360.0 for h in self.hue)
        brightness, contrast, saturation, hue = _get_BrightnessContrastSaturationHue(
            self.brightness, self.contrast, self.saturation, hue_degrees, fn.random.uniform
        )

        if self.brightness != (1.0, 1.0) or self.saturation != (1.0, 1.0) or any(hue_degrees):
            data_input = fn.color_twist(
                data_input,
                brightness=brightness,
                saturation=saturation,
                hue=hue,
                device=self.device,
            )

        if self.contrast != (1.0, 1.0):
            # torchvision blends towards the mean of the grayscale image, while fn.color_twist
            # uses the middle of the input range. coord_transform computes the grayscale image
            # for uint8 and float inputs alike (color_space_conversion accepts only uint8), and a
            # full reduction of it is faster than a per-channel reduction of the HWC image.
            gray = fn.coord_transform(data_input, M=[0.299, 0.587, 0.114], dtype=dali.types.FLOAT)
            # fn.reductions.mean rejects empty images on the GPU, so divide the sum by H x W
            # clamped to 1. Compose passes HWC samples.
            shape = gray.shape(dtype=dali.types.FLOAT)
            num_pixels = dali.math.max(shape[0] * shape[1], 1.0)
            gray_mean = fn.reductions.sum(gray).cpu() / num_pixels
            data_input = fn.contrast(data_input, contrast=contrast, contrast_center=gray_mean)

        return data_input


class _ValidateGrayscaleOutputChannels(ArgumentValidateRule):
    """
    Verify the number of output channels for the Grayscale operator.

    Parameters
    ----------
    num_output_channels : int
        Number of channels desired for output image. Should be 1 or 3.
    """

    @classmethod
    def verify(cls, *, num_output_channels, **_):
        if num_output_channels not in [1, 3]:
            raise ValueError(f"num_output_channels must be 1 or 3, got {num_output_channels}.")


class Grayscale(Operator):
    """
    Convert images or videos to grayscale.

    Parameters
    ----------
    num_output_channels : int
        Number of channels desired for output image. Should be 1 or 3.
    """

    arg_rules = [_ValidateGrayscaleOutputChannels]
    # TODO: it is currently useless since pipeline does not support raising exceptions
    # input_rules = [_ValidateGrayscaleInputLayout]
    preprocess_data = get_HWC_from_layout_pipeline

    def __init__(self, num_output_channels: int = 1, device: Literal["cpu", "gpu"] = "cpu"):
        super().__init__(device=device, num_output_channels=num_output_channels)

        self.num_output_channels = num_output_channels

    def _kernel(self, data_input):
        """
        Converts an image to a grayscale using the ``fn.color_space_conversion`` or ``fn.hsv``
        operators.
        """
        _, _, c, output = data_input

        if self.num_output_channels == 1 and c == 3:  # RGB (TODO: what if it is HSV?)
            output = fn.color_space_conversion(
                output,
                image_type=dali.types.RGB,
                output_type=dali.types.GRAY,
                device=self.device,
            )
        elif self.num_output_channels == 1 and c == 1:  # Already handled
            pass
        elif self.num_output_channels == 3 and c == 1:
            output = fn.cat(output, output, output, axis_name="C")
        else:
            output = fn.hsv(output, saturation=0, device=self.device)

        return output


class RandomGrayscale(Operator):
    """
    Randomly convert image or videos to grayscale with a probability of p (default 0.1)

    Parameters
    ----------
    p : float
        probability that image or video should be converted to grayscale.
    """

    arg_rules = [_ValidateIfZeroOneRange]
    preprocess_data = get_HWC_from_layout_pipeline

    def __init__(self, p: float = 0.1, device: Literal["cpu", "gpu"] = "cpu"):
        super().__init__(device=device, p=p)
        # Torchvision does not validate p!
        self.p = p
        self.grayscale = Grayscale(num_output_channels=3, device=device)

    def _kernel(self, data_input):
        """
        Randomly converts data_input to a grayscale
        """

        # Torchvision returns grayscale image with the same number of channels as the original
        _, _, c, output = data_input
        self.grayscale.num_output_channels = c

        convert = fn.random.coin_flip(dtype=dali.types.DALIDataType.BOOL, probability=self.p)

        if convert:
            output = self.grayscale._invoke(output)

        return output
