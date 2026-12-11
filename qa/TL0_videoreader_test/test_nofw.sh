#!/bin/bash -e

pip_packages='${python_test_runner_package} numpy av'
target_dir=./docs/examples/sequence_processing/video

# test_body definition is in separate file so it can be used without setup
source test_body.sh

test_body() {
  test_no_fw
}

pushd ../..
source ./qa/test_template.sh
popd
