#!/bin/bash -e

test_py_with_framework() {
    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A '!slow,!cv2' -s operator_1
    else
        ${python_new_invoke_test} -A '!slow,!sanitizer_skip,!cv2' -s operator_1
    fi
}

test_opencv() {
    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A '!slow,cv2' -s operator_1
    else
        ${python_new_invoke_test} -A '!slow,!sanitizer_skip,cv2' -s operator_1
    fi
}

test_no_fw() {
    test_py_with_framework
}

run_all() {
  test_no_fw
  test_opencv
}
