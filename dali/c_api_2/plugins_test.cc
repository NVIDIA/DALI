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

#include <gtest/gtest.h>
#include <string>
#include "dali/dali.h"
#include "dali/c_api_2/test_utils.h"
#include "dali/pipeline/operator/op_schema.h"
#include "dali/test/dali_test_utils.h"

namespace dali {

TEST(CAPI2_PluginTest, LoadLibrary) {
  // The dummy plugin is built next to the test executable; installed builds find it by name.
  std::string path = test::CurrentExecutableDir() + "/libdali_customdummyplugin.so";
  if (daliPluginLoadLibrary(path.c_str()) != DALI_SUCCESS)
    path = "libdali_customdummyplugin.so";
  CHECK_DALI(daliPluginLoadLibrary(path.c_str()));
  EXPECT_NE(SchemaRegistry::TryGetSchema("CustomDummy"), nullptr);

  // Loading the same library again is fine.
  CHECK_DALI(daliPluginLoadLibrary(path.c_str()));
}

TEST(CAPI2_PluginTest, LoadLibraryErrors) {
  EXPECT_EQ(daliPluginLoadLibrary("not_a_dali_plugin.so"), DALI_ERROR_INVALID_OPERATION);
  EXPECT_NE(std::string(daliGetLastErrorMessage()).find("not_a_dali_plugin.so"),
            std::string::npos) << daliGetLastErrorMessage();

  EXPECT_EQ(daliPluginLoadLibrary(nullptr), DALI_ERROR_INVALID_ARGUMENT);
}

TEST(CAPI2_PluginTest, LoadDirectory) {
  // A path that is not a directory is ignored.
  CHECK_DALI(daliPluginLoadDirectory("/not/a/dali/plugin/directory"));
  EXPECT_EQ(daliPluginLoadDirectory(nullptr), DALI_ERROR_INVALID_ARGUMENT);
}

TEST(CAPI2_PluginTest, LoadDefaults) {
  CHECK_DALI(daliPluginLoadDefaults());
}

}  // namespace dali
