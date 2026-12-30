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

import gc
import multiprocessing
import os

import numpy as np
import nvidia.dali.experimental.dynamic as ndd
import nvidia.dali.backend as _backend
from nvidia.dali.backend_impl import _DisableCUDA
from nose_utils import SkipTest, assert_raises, attr
from nose2.tools import params


def test_default_device():
    if _backend.GetCUDADeviceCount() == 0:
        raise SkipTest("At least 1 device needed for the test")
    assert ndd.Device.current() == ndd.Device("gpu")


def test_device():
    if _backend.GetCUDADeviceCount() == 0:
        raise SkipTest("At least 1 device needed for the test")
    with ndd.Device("gpu"):
        assert ndd.Device.current().device_type == "gpu"
        assert ndd.Device.current().device_id == 0
    assert ndd.Device.current().device_type == "gpu"
    assert ndd.Device.current().device_id == 0


def test_device_with_id():
    other_device_id = 1 if _backend.GetCUDADeviceCount() > 1 else 0
    if other_device_id == 0:
        print("Warning: Only 1 GPU detected, weak test")
    with ndd.Device("gpu", other_device_id):
        assert ndd.Device.current().device_type == "gpu"
        assert ndd.Device.current().device_id == other_device_id
        with ndd.Device("gpu", 0):
            assert ndd.Device.current().device_type == "gpu"
            assert ndd.Device.current().device_id == 0
        assert ndd.Device.current().device_type == "gpu"
        assert ndd.Device.current().device_id == other_device_id
    assert ndd.Device.current().device_type == "gpu"
    assert ndd.Device.current().device_id == 0


def test_device_parse():
    if _backend.GetCUDADeviceCount() == 0:
        raise SkipTest("At least 1 device needed for the test")
    assert ndd.Device("gpu:0") == ndd.Device("gpu")
    assert ndd.Device("cpu") == ndd.Device("cpu", None)
    with assert_raises(ValueError, glob="Invalid device name"):
        ndd.Device("gpu:0", 0)  # double id specification
    with assert_raises(ValueError, glob="Invalid device id"):
        ndd.Device("cpu:99")  # invalid id
    with assert_raises(ValueError, glob="Invalid device id"):
        ndd.Device("gpu:10000000000")  # CUDA device id is 32-bit, so 10B is surely invalid


@attr("multi_gpu")
def test_device_parse_multi_gpu():
    if _backend.GetCUDADeviceCount() < 2:
        raise SkipTest("At least 2 devices needed for the test")
    assert ndd.Device("gpu:1") == ndd.Device("gpu", 1)


@attr("pytorch")
@attr("multi_gpu")
def test_device_same_as_in_torch_multi_gpu():
    if _backend.GetCUDADeviceCount() < 2:
        raise SkipTest("At least 2 devices needed for the test")
    import torch

    torch.cuda.set_device(1)
    assert ndd.Device("gpu").device_id == 1

    torch.cuda.set_device(0)
    assert ndd.Device("gpu").device_id == 0

    with ndd.Device("gpu", 1):
        assert torch.cuda.current_device() == 1

    assert torch.cuda.current_device() == 0


def test_invalid_device():
    with assert_raises(ValueError, glob="Invalid device"):
        ndd.readers.File(file_root=".", device="gpu")

    with assert_raises(ValueError, glob="Invalid device"):
        ndd.random_bbox_crop(0, device="gpu")


@attr("multi_gpu")
@params(False, True)
def test_different_input_device_ids(batch):
    if _backend.GetCUDADeviceCount() < 2:
        raise SkipTest("At least 2 devices needed for the test")
    make = ndd.batch if batch else ndd.tensor
    x = make([1, 2, 3], device="gpu:0")
    y = make([1, 2, 3], device="gpu:1")
    with assert_raises(RuntimeError, glob="different device"):
        (x + y).evaluate()


@attr("multi_gpu")
@params(False, True)
def test_ctx_vs_input_device_id_mismatch(batch):
    if _backend.GetCUDADeviceCount() < 2:
        raise SkipTest("At least 2 devices needed for the test")
    make = ndd.batch if batch else ndd.tensor
    x = make([1, 2, 3], device="gpu:1")
    y = make([1, 2, 3], device="gpu:1")
    with ndd.EvalMode.sync_cpu:
        with assert_raises(RuntimeError, glob="not the device associated with*EvalContext"):
            with ndd.Device("gpu:0"):
                (x + y).evaluate()


def test_cpu_ops_in_fork_of_gpu_process():
    if _backend.GetCUDADeviceCount() == 0:
        raise SkipTest("At least 1 device needed for the test")

    ndd.tensor([1.0], device="gpu").evaluate()

    def child():
        assert _backend.GetCUDADeviceCount() == 0
        np.testing.assert_array_equal(ndd.tensor([1.0]) + 1, [2.0])
        with assert_raises(RuntimeError, glob="*initialization error*"):
            ndd.tensor([1.0], device="gpu")

    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join()
    assert process.exitcode == 0


def test_release_gpu_memory_in_fork():
    if _backend.GetCUDADeviceCount() == 0:
        raise SkipTest("At least 1 device needed for the test")

    batch = ndd.batch([[1.0], [2.0]], device="gpu").evaluate()
    samples = batch.tensors  # shared buffers are released through a different path
    capsules = [samples[0].__dlpack__(), samples[0].cpu().__dlpack__()]  # GPU and pinned memory
    stream = ndd.stream(device_id=0)

    def child():
        nonlocal batch, samples, capsules, stream
        del batch, samples, capsules, stream
        gc.collect()

    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join()
    assert process.exitcode == 0
    np.testing.assert_array_equal(ndd.as_tensor(samples[1], device="cpu"), [2.0])


def _exit_in_fork():
    ndd.tensor([1.0], device="gpu").evaluate()
    pid = os.fork()  # multiprocessing would skip the cleanup at exit in the forked process
    if pid != 0:
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0


def test_exit_in_fork():
    if _backend.GetCUDADeviceCount() == 0:
        raise SkipTest("At least 1 device needed for the test")
    if os.environ.get("DALI_ENABLE_SANITIZERS"):
        raise SkipTest("Forked processes can confuse LeakSanitizer")

    process = multiprocessing.get_context("spawn").Process(target=_exit_in_fork)
    process.start()
    process.join()
    assert process.exitcode == 0


def _run_with_cuda_disabled():
    _DisableCUDA("disabled by the test")
    assert _backend.GetCUDADeviceCount() == 0
    np.testing.assert_array_equal(ndd.tensor([1.0]) + 1, [2.0])
    with assert_raises(RuntimeError, glob="disabled by the test"):
        ndd.tensor([1.0], device="gpu")


def test_disabled_cuda():
    process = multiprocessing.get_context("spawn").Process(target=_run_with_cuda_disabled)
    process.start()
    process.join()
    assert process.exitcode == 0
