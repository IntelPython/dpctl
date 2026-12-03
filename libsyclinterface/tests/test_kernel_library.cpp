//===-- test_kernel_library.cpp - Shared library with SYCL kernels for
//    DPCTLKernelId_LoadLibrary tests                       -*-C++-*- ===//
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file defines the kernels of the shared library loaded by the tests in
/// test_sycl_kernel_library_interface.cpp.
///
//===----------------------------------------------------------------------===//

#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY(
    (syclexp::nd_range_kernel<1>)) void dpctl_test_library_scale(int *a,
                                                                 int factor)
{
    auto i =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_global_id(0);
    a[i] *= factor;
}
