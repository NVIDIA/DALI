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

#include "dali/core/cuda_availability.h"
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include "dali/core/cuda_error.h"

namespace dali {

namespace {

std::atomic<const char *> unavailable_reason{nullptr};
std::atomic<int> device_count{-1};

[[maybe_unused]] const int reset_on_fork = pthread_atfork(nullptr, nullptr, [] {
  device_count = -1;
});

}  // namespace

int CUDADeviceCount() {
  return CUDAUnavailableReason() ? 0 : device_count.load();
}

void DisableCUDA(std::string_view reason) {
  char *copy = strndup(reason.data(), reason.size());
  const char *none = nullptr;
  if (!unavailable_reason.compare_exchange_strong(none, copy)) {
    free(copy);  // already unavailable: keep the original reason
  }
  device_count = 0;
}

const char *CUDAUnavailableReason() {
  if (device_count < 0) {
    if (unavailable_reason) {
      return unavailable_reason;
    }
    int count = 0;
    if (cudaError_t err = cudaGetDeviceCount(&count); err != cudaSuccess) {
      if (err != cudaErrorInitializationError && err != cudaErrorInsufficientDriver &&
          err != cudaErrorNoDevice) {
        throw CUDAError(err);
      }
      DisableCUDA(CUDAError(err).what());
    } else if (CUresult err = cuInit(0); err != CUDA_SUCCESS) {
      // In a forked child, the runtime may return a cached count while the driver fails
      DisableCUDA(CUDAError(err).what());
    } else {
      device_count = count;
    }
  }
  return unavailable_reason;
}

}  // namespace dali
