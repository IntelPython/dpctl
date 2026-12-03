//===-- test_sycl_kernel_library_interface.cpp - Test cases for
//    DPCTLKernelId_LoadLibrary                              -*-C++-*- ===//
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
/// This file has unit test cases for DPCTLKernelId_LoadLibrary, using the
/// shared library built from test_kernel_library.cpp.
///
//===----------------------------------------------------------------------===//

#include "dpctl_sycl_context_interface.h"
#include "dpctl_sycl_device_interface.h"
#include "dpctl_sycl_device_manager.h"
#include "dpctl_sycl_device_selector_interface.h"
#include "dpctl_sycl_event_interface.h"
#include "dpctl_sycl_kernel_bundle_interface.h"
#include "dpctl_sycl_kernel_interface.h"
#include "dpctl_sycl_queue_interface.h"
#include "dpctl_sycl_usm_interface.h"
#include "dpctl_utils.h"

#include <array>
#include <gtest/gtest.h>
#include <string>

namespace
{
const std::string ScaleKernelName = "__sycl_kernel_dpctl_test_library_scale";

DPCTLSyclKernelIdRef find_kernel_id(DPCTLKernelIdVectorRef KIdVRef,
                                    const std::string &Name)
{
    size_t N = DPCTLKernelIdVector_Size(KIdVRef);
    for (size_t i = 0; i < N; ++i) {
        auto KIdRef = DPCTLKernelIdVector_GetAt(KIdVRef, i);
        auto KIdName = DPCTLKernelId_GetName(KIdRef);
        bool Found = (Name == KIdName);
        DPCTLCString_Delete(KIdName);
        if (Found)
            return KIdRef;
        DPCTLKernelId_Delete(KIdRef);
    }
    return nullptr;
}
} // namespace

struct TestKernelLibrary : public ::testing::TestWithParam<const char *>
{
    DPCTLSyclDeviceRef DRef = nullptr;
    DPCTLSyclQueueRef QRef = nullptr;

    TestKernelLibrary()
    {
        auto DS = DPCTLFilterSelector_Create(GetParam());
        DRef = DPCTLDevice_CreateFromSelector(DS);
        DPCTLDeviceSelector_Delete(DS);
        if (DRef)
            QRef = DPCTLQueue_CreateForDevice(DRef, nullptr, 0);
    }

    void SetUp()
    {
        if (!QRef) {
            auto message = "Skipping as no device of type " +
                           std::string(GetParam()) + ".";
            GTEST_SKIP_(message.c_str());
        }
    }

    ~TestKernelLibrary()
    {
        DPCTLQueue_Delete(QRef);
        DPCTLDevice_Delete(DRef);
    }
};

TEST_P(TestKernelLibrary, ChkLoadAndSubmit)
{
    auto KIds = DPCTLKernelId_LoadLibrary(DPCTL_TEST_KERNEL_LIBRARY);
    ASSERT_TRUE(KIds);
    auto KId = find_kernel_id(KIds, ScaleKernelName);
    ASSERT_TRUE(KId);

    auto KIdsAgain = DPCTLKernelId_LoadLibrary(DPCTL_TEST_KERNEL_LIBRARY);
    ASSERT_TRUE(KIdsAgain);
    EXPECT_EQ(DPCTLKernelIdVector_Size(KIdsAgain),
              DPCTLKernelIdVector_Size(KIds));
    DPCTLKernelIdVector_Delete(KIdsAgain);

    auto CRef = DPCTLQueue_GetContext(QRef);
    auto DVRef = DPCTLDeviceVector_CreateFromArray(1, &DRef);
    auto KBRef = DPCTLKernelBundle_CreateFromContext(CRef, DVRef, KIds);
    ASSERT_TRUE(KBRef);
    auto KRef = DPCTLKernelBundle_GetKernelById(KBRef, KId);
    ASSERT_TRUE(KRef);

    constexpr size_t N = 16;
    std::array<int, N> Host;
    for (size_t i = 0; i < N; ++i)
        Host[i] = static_cast<int>(i);
    auto Data = DPCTLmalloc_device(N * sizeof(int), QRef);
    ASSERT_TRUE(Data);
    DPCTLEvent_Delete(
        DPCTLQueue_Memcpy(QRef, Data, Host.data(), N * sizeof(int)));
    DPCTLQueue_Wait(QRef);

    int Factor = 3;
    void *Args[] = {Data, &Factor};
    DPCTLKernelArgType ArgTypes[] = {DPCTL_VOID_PTR, DPCTL_INT32_T};
    size_t GRange[] = {N, 1, 1};
    size_t LRange[] = {4, 1, 1};
    auto ERef = DPCTLQueue_SubmitNDRange(KRef, QRef, Args, ArgTypes, 2, GRange,
                                         LRange, 1, nullptr, 0);
    ASSERT_TRUE(ERef);
    DPCTLEvent_Wait(ERef);
    DPCTLEvent_Delete(ERef);

    std::array<int, N> Result;
    DPCTLEvent_Delete(
        DPCTLQueue_Memcpy(QRef, Result.data(), Data, N * sizeof(int)));
    DPCTLQueue_Wait(QRef);
    for (size_t i = 0; i < N; ++i)
        EXPECT_EQ(Result[i], 3 * static_cast<int>(i));

    DPCTLfree_with_queue(Data, QRef);
    DPCTLKernel_Delete(KRef);
    DPCTLKernelBundle_Delete(KBRef);
    DPCTLDeviceVector_Delete(DVRef);
    DPCTLContext_Delete(CRef);
    DPCTLKernelId_Delete(KId);
    DPCTLKernelIdVector_Delete(KIds);
}

TEST_P(TestKernelLibrary, ChkLoadInvalid)
{
    EXPECT_EQ(DPCTLKernelId_LoadLibrary(nullptr), nullptr);
    EXPECT_EQ(DPCTLKernelId_LoadLibrary("/nonexistent/libdpctl_nothing.so"),
              nullptr);
}

INSTANTIATE_TEST_SUITE_P(KernelLibrary,
                         TestKernelLibrary,
                         ::testing::Values("opencl:gpu",
                                           "opencl:cpu",
                                           "level_zero:gpu"));
