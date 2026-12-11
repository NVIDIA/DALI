#!/bin/bash -e

test_different_numpy_versions() {
    # Testing with older numpy version as we mostly run tests with numpy 2.x
    # to check that we are still compatible with it
    # NumPy 1.x doesn't build for free-threaded Python
    if [[ $PYTHON_VERSION_SHORT == *t ]]; then
        return
    fi
    install_pip_pkg "pip install --upgrade numpy<2 -f /pip-packages"
    for test_script in $(ls test_pipeline.py \
                            test_pipeline_decorator.py \
                            test_pipeline_segmentation.py); do
        ${python_new_invoke_test} -A '!cv2' ${test_script%.py}
    done
}

test_core_modules() {
    local attributes="!slow,!pytorch,!cupy,$1"
    if [ -n "$DALI_ENABLE_SANITIZERS" ]; then
        attributes+=",!numba"
    fi

    local test_script
    for test_script in $(ls test_pipeline.py \
                            test_pipeline_debug.py \
                            test_pipeline_debug_resnet50.py \
                            test_pipeline_decorator.py \
                            test_pipeline_multichannel.py \
                            test_pipeline_segmentation.py \
                            test_triton_autoserialize.py \
                            test_functional_api.py \
                            test_random_state_arg.py \
                            test_external_source_impl_utils.py); do
        ${python_new_invoke_test} -A "$attributes" "${test_script%.py}"
    done
}

test_py_with_framework() {
    test_core_modules '!cv2'

    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A "!slow,!pytorch,!cupy" test_dali_variable_batch_size
    else
        ${python_new_invoke_test} -A "!slow,!pytorch,!cupy,!numba" test_dali_variable_batch_size
    fi

    ${python_new_invoke_test} -A '!slow,!pytorch,!cupy' test_backend_impl

    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A 'numba' -s type_annotations
        ${python_new_invoke_test} -A '!slow,numba' checkpointing.test_dali_checkpointing
        ${python_new_invoke_test} -A '!slow,numba' checkpointing.test_dali_stateless_operators
    fi
}

test_py() {
    python test_python_function_cleanup.py
    python test_detection_pipeline.py -i 300
    python test_RN50_data_pipeline.py -s -i 10
    python test_RN50_data_pipeline.py -s -i 10 --decoder_type "dynamic"
    python test_coco_tfrecord.py -i 64
    python test_data_containers.py -s -b 20
    python test_data_containers.py -s -b 20 -n
}

test_autograph() {
    ${python_new_invoke_test} -s autograph
    ${python_new_invoke_test} -s conditionals
    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -s auto_aug
    fi
}

test_type_annotations() {
    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A '!pytorch,!numba' -s type_annotations
    fi
}


test_dynamic_mode_torch() {
    ${python_new_invoke_test}  -A 'pytorch' -s experimental_mode
}

test_pytorch() {
    ${python_new_invoke_test} -A '!slow,pytorch' test_dali_variable_batch_size
    test_dynamic_mode_torch
    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A 'pytorch' -s type_annotations
        ${python_new_invoke_test} -A 'pytorch' -s dlpack
        ${python_new_invoke_test} -A '!slow' checkpointing.test_dali_checkpointing_fw_iterators.TestPytorch
        ${python_new_invoke_test} -A '!slow' checkpointing.test_dali_checkpointing_fw_iterators.TestPytorchRagged
    fi
    ${python_new_invoke_test} test_pytorch_loader_evaluator
}

test_checkpointing() {
    if [ -z "$DALI_ENABLE_SANITIZERS" ]; then
        ${python_new_invoke_test} -A '!slow,!pytorch,!cupy,!numba' checkpointing.test_dali_checkpointing
        ${python_new_invoke_test} -A '!slow,!pytorch,!cupy,!numba' checkpointing.test_dali_stateless_operators
    else
        ${python_new_invoke_test} -A '!slow,!pytorch,!cupy,!numba,!sanitizer_skip' checkpointing.test_dali_checkpointing

        # External source tests are slow and Python-side mostly, but let's run just one of them
        ${python_new_invoke_test} -A '!slow,!pytorch,!cupy,!numba' checkpointing.test_dali_checkpointing.test_external_source_checkpointing:1
    fi
}

test_dynamic_mode() {
    ${python_new_invoke_test}  -A '!slow,!pytorch,!cupy,!numba' -s experimental_mode
    CUDA_VISIBLE_DEVICES= ${python_new_invoke_test}  -A 'cpu_only,!slow,!pytorch,!cupy,!numba' -s experimental_mode
    ${python_new_invoke_test}  -A '!slow,!pytorch,!cupy,!numba' -s ndd_vs_fn
}


test_opencv() {
    test_core_modules 'cv2'
}

test_no_fw() {
    test_py_with_framework
    test_py
    test_autograph
    test_type_annotations
    test_checkpointing
    test_dynamic_mode
}

run_all() {
  test_no_fw
  test_pytorch
  test_opencv
}
