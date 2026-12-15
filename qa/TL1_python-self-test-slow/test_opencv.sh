#!/bin/bash -e
# used pip packages
pip_packages='${python_test_runner_package} dataclasses numpy opencv-python-headless pillow librosa scipy nvidia-ml-py==11.450.51 numba lz4'
target_dir=./dali/test/python

source test_body.sh

test_body() {
    test_slow 'cv2'
}

pushd ../..
source ./qa/test_template.sh
popd
