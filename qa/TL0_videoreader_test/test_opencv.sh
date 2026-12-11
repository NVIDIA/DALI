#!/bin/bash -e

pip_packages='${python_test_runner_package} numpy opencv-python-headless'
target_dir=./docs/examples/sequence_processing/video

# test_body definition is in separate file so it can be used without setup
source test_body.sh

test_body() {
  test_opencv
}

pushd ../..
source ./qa/test_template.sh
popd
