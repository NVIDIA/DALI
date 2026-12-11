#!/bin/bash -e

test_slow() {
    local opencv_filter=$1
    local test_script
    for test_script in $(ls test_pipeline.py test_pipeline_debug.py test_pipeline_debug_resnet50.py \
                            test_pipeline_decorator.py test_pipeline_multichannel.py test_pipeline_segmentation.py \
                            test_functional_api.py); do
        ${python_new_invoke_test} -A "slow,$opencv_filter" "${test_script%.py}"
    done

    ${python_new_invoke_test} -A "slow,$opencv_filter" test_backend_impl

    ${python_new_invoke_test} --config unittest_slow.cfg -A "$opencv_filter" -s operator_1
    ${python_new_invoke_test} --config unittest_slow.cfg -A "$opencv_filter" -s operator_2
}
