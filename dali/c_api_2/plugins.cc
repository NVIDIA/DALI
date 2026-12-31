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

#include "dali/dali.h"
#include "dali/c_api_2/error_handling.h"
#include "dali/c_api_2/validation.h"
#include "dali/plugin/plugin_manager.h"

daliResult_t daliPluginLoadLibrary(const char *lib_path) {
  DALI_PROLOG();
  NOT_NULL(lib_path);
  dali::PluginManager::LoadLibrary(lib_path);
  DALI_EPILOG();
}

daliResult_t daliPluginLoadDirectory(const char *plugin_dir) {
  DALI_PROLOG();
  NOT_NULL(plugin_dir);
  dali::PluginManager::LoadDirectory(plugin_dir);
  DALI_EPILOG();
}

daliResult_t daliPluginLoadDefaults() {
  DALI_PROLOG();
  dali::PluginManager::LoadDefaultPlugins();
  DALI_EPILOG();
}
