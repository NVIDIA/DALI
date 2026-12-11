// Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef DALI_CORE_CUDA_AVAILABILITY_H_
#define DALI_CORE_CUDA_AVAILABILITY_H_

#include <string_view>
#include "dali/core/api_helper.h"

namespace dali {

/**
 * @brief Returns the number of CUDA devices DALI can use in this process.
 *
 * Returns 0 when CUDA is unavailable, so that DALI behaves as on a machine without GPUs.
 */
DLL_PUBLIC int CUDADeviceCount();

/**
 * @brief Makes CUDA unavailable to DALI in this process from now on.
 *
 * CUDA is also unavailable when it can't be used, e.g. without a GPU or in a process forked from
 * one that initialized CUDA.
 *
 * @param reason Reported by the attempts to use CUDA, unless CUDA is already unavailable.
 */
DLL_PUBLIC void DisableCUDA(std::string_view reason);

/**
 * @brief Returns why DALI can't use CUDA in this process or nullptr if it can.
 *
 * The first call in each process, forked ones included, checks whether CUDA can be used.
 * Throws CUDAError on unexpected errors. The string lives as long as the process.
 */
DLL_PUBLIC const char *CUDAUnavailableReason();

}  // namespace dali

#endif  // DALI_CORE_CUDA_AVAILABILITY_H_
