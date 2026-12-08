//===-- test_sycl_kernel_bundle_state_interface.cpp - Test cases for kernel
//    bundle states and kernel ids                            -*-C++-*- ===//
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
/// This file has unit test cases for the kernel_id functions and the
/// kernel_bundle functions for the input, object and executable states in
/// dpctl_sycl_kernel_bundle_interface.h.
///
//===----------------------------------------------------------------------===//

#include "dpctl_service.h"
#include "dpctl_sycl_context_interface.h"
#include "dpctl_sycl_device_interface.h"
#include "dpctl_sycl_device_manager.h"
#include "dpctl_sycl_device_selector_interface.h"
#include "dpctl_sycl_kernel_bundle_interface.h"
#include "dpctl_sycl_kernel_interface.h"
#include "dpctl_utils.h"

#include <cstring>
#include <gtest/gtest.h>
#include <string>
#include <sycl/sycl.hpp>

class BundleStateTestKernelA;
class BundleStateTestKernelB;

// Instantiates the kernels so that the test binary carries their device code.
void dpctl_test_bundle_state_kernels(sycl::queue &q, int *p)
{
    q.parallel_for<BundleStateTestKernelA>(
        sycl::range<1>(4), [=](sycl::id<1> i) { p[i] = static_cast<int>(i); });
    q.single_task<BundleStateTestKernelB>([=]() { p[0] += 1; });
}

namespace
{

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

struct SelectorData
{
    DPCTLSyclKernelIdRef KId = nullptr;
    bool Accept = true;
    size_t Calls = 0;
};

std::string kernel_id_name(DPCTLSyclKernelIdRef KIdRef)
{
    auto Name = DPCTLKernelId_GetName(KIdRef);
    std::string Res(Name ? Name : "");
    DPCTLCString_Delete(Name);
    return Res;
}

bool select_images(DPCTLSyclDeviceImageRef ImgRef, void *UserData)
{
    auto Data = static_cast<SelectorData *>(UserData);
    ++Data->Calls;
    return Data->Accept &&
           DPCTLDeviceImage_HasKernel(ImgRef, Data->KId, nullptr);
}

} // namespace

struct TestKernelBundleState : public ::testing::TestWithParam<const char *>
{
    DPCTLSyclDeviceRef DRef = nullptr;
    DPCTLSyclContextRef CRef = nullptr;
    DPCTLDeviceVectorRef DVRef = nullptr;
    DPCTLKernelIdVectorRef AllKIds = nullptr;
    DPCTLSyclKernelIdRef KIdA = nullptr;
    DPCTLSyclKernelIdRef KIdB = nullptr;

    TestKernelBundleState()
    {
        auto DS = DPCTLFilterSelector_Create(GetParam());
        DRef = DPCTLDevice_CreateFromSelector(DS);
        DPCTLDeviceSelector_Delete(DS);
        if (!DRef)
            return;
        CRef = DPCTLContext_Create(DRef, nullptr, 0);
        DVRef = DPCTLDeviceVector_CreateFromArray(1, &DRef);
        AllKIds = DPCTLKernelId_GetAll();
        KIdA = find_kernel_id(
            AllKIds, sycl::get_kernel_id<BundleStateTestKernelA>().get_name());
        KIdB = find_kernel_id(
            AllKIds, sycl::get_kernel_id<BundleStateTestKernelB>().get_name());
    }

    void SetUp()
    {
        if (!DRef) {
            auto message = "Skipping as no device of type " +
                           std::string(GetParam()) + ".";
            GTEST_SKIP_(message.c_str());
        }
    }

    ~TestKernelBundleState()
    {
        DPCTLKernelId_Delete(KIdA);
        DPCTLKernelId_Delete(KIdB);
        DPCTLKernelIdVector_Delete(AllKIds);
        DPCTLDeviceVector_Delete(DVRef);
        DPCTLContext_Delete(CRef);
        DPCTLDevice_Delete(DRef);
    }
};

TEST_P(TestKernelBundleState, ChkKernelIds)
{
    ASSERT_TRUE(AllKIds);
    ASSERT_TRUE(KIdA);
    ASSERT_TRUE(KIdB);
    EXPECT_FALSE(DPCTLKernelId_AreEq(KIdA, KIdB));

    auto KIdACopy = DPCTLKernelId_Copy(KIdA);
    ASSERT_TRUE(KIdACopy);
    EXPECT_TRUE(DPCTLKernelId_AreEq(KIdA, KIdACopy));
    EXPECT_EQ(DPCTLKernelId_Hash(KIdA), DPCTLKernelId_Hash(KIdACopy));
    DPCTLKernelId_Delete(KIdACopy);

    EXPECT_TRUE(DPCTLKernelId_IsCompatible(AllKIds, DRef));
}

TEST_P(TestKernelBundleState, ChkKernelIdNullArgs)
{
    EXPECT_EQ(DPCTLKernelId_GetName(nullptr), nullptr);
    EXPECT_FALSE(DPCTLKernelId_AreEq(KIdA, nullptr));
    EXPECT_EQ(DPCTLKernelId_Hash(nullptr), 0u);
    EXPECT_EQ(DPCTLKernelId_Copy(nullptr), nullptr);
    EXPECT_FALSE(DPCTLKernelId_IsCompatible(nullptr, DRef));
    EXPECT_FALSE(DPCTLKernelId_IsCompatible(AllKIds, nullptr));
    EXPECT_NO_FATAL_FAILURE(DPCTLKernelId_Delete(nullptr));
}

TEST_P(TestKernelBundleState, ChkExecutableFromContext)
{
    ASSERT_TRUE(KIdA);
    EXPECT_TRUE(DPCTLKernelBundle_CanCreateFromContext(CRef, DVRef, nullptr));
    auto KBRef = DPCTLKernelBundle_CreateFromContext(CRef, DVRef, nullptr);
    ASSERT_TRUE(KBRef);
    EXPECT_FALSE(DPCTLKernelBundle_IsEmpty(KBRef));
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(KBRef, KIdA, nullptr));
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(KBRef, KIdA, DRef));
    EXPECT_FALSE(DPCTLKernelBundle_ContainsSpecializationConstants(KBRef));
    EXPECT_NO_FATAL_FAILURE(
        DPCTLKernelBundle_NativeSpecializationConstant(KBRef));
    EXPECT_EQ(DPCTLKernelBundle_GetBackend(KBRef),
              DPCTLDevice_GetBackend(DRef));

    auto Ctx = DPCTLKernelBundle_GetContext(KBRef);
    ASSERT_TRUE(Ctx);
    EXPECT_TRUE(DPCTLContext_AreEq(Ctx, CRef));
    DPCTLContext_Delete(Ctx);

    auto Devs = DPCTLKernelBundle_GetDevices(KBRef);
    ASSERT_TRUE(Devs);
    ASSERT_EQ(DPCTLDeviceVector_Size(Devs), 1u);
    auto D = DPCTLDeviceVector_GetAt(Devs, 0);
    EXPECT_TRUE(DPCTLDevice_AreEq(D, DRef));
    DPCTLDevice_Delete(D);
    DPCTLDeviceVector_Delete(Devs);

    auto KIds = DPCTLKernelBundle_GetKernelIds(KBRef);
    ASSERT_TRUE(KIds);
    EXPECT_GE(DPCTLKernelIdVector_Size(KIds), 2u);
    DPCTLKernelIdVector_Delete(KIds);

    size_t NumImages = DPCTLKernelBundle_GetNumDeviceImages(KBRef);
    ASSERT_GE(NumImages, 1u);
    bool InSomeImage = false;
    for (size_t i = 0; i < NumImages; ++i)
        InSomeImage |=
            DPCTLKernelBundle_DeviceImageHasKernel(KBRef, i, KIdA, nullptr);
    EXPECT_TRUE(InSomeImage);
    EXPECT_FALSE(
        DPCTLKernelBundle_DeviceImageHasKernel(KBRef, NumImages, KIdA, DRef));

    auto KRef = DPCTLKernelBundle_GetKernelById(KBRef, KIdA);
    ASSERT_TRUE(KRef);
    EXPECT_GT(DPCTLKernel_GetWorkGroupSize(KRef), 0u);
    // num_args is only defined for interoperability and built-in kernels
    EXPECT_EQ(DPCTLKernel_GetNumArgs(KRef), static_cast<size_t>(-1));
    DPCTLKernel_Delete(KRef);

    DPCTLKernelBundle_Delete(KBRef);
}

TEST_P(TestKernelBundleState, ChkFromContextWithKernelIds)
{
    ASSERT_TRUE(KIdA);
    auto KIdVRef = DPCTLKernelIdVector_CreateFromArray(1, &KIdA);
    auto KBRef = DPCTLKernelBundle_CreateFromContext(CRef, nullptr, KIdVRef);
    ASSERT_TRUE(KBRef);
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(KBRef, KIdA, DRef));
    DPCTLKernelBundle_Delete(KBRef);
    DPCTLKernelIdVector_Delete(KIdVRef);

    auto NoKIds = DPCTLKernelIdVector_Create();
    auto EmptyKB = DPCTLKernelBundle_CreateFromContext(CRef, DVRef, NoKIds);
    ASSERT_TRUE(EmptyKB);
    EXPECT_TRUE(DPCTLKernelBundle_IsEmpty(EmptyKB));
    EXPECT_EQ(DPCTLKernelBundle_GetNumDeviceImages(EmptyKB), 0u);
    DPCTLKernelBundle_Delete(EmptyKB);
    DPCTLKernelIdVector_Delete(NoKIds);
}

TEST_P(TestKernelBundleState, ChkCompileLinkBuild)
{
    ASSERT_TRUE(KIdA);
    EXPECT_TRUE(
        DPCTLInputKernelBundle_CanCreateFromContext(CRef, DVRef, nullptr));
    auto InKB = DPCTLInputKernelBundle_CreateFromContext(CRef, DVRef, nullptr);
    ASSERT_TRUE(InKB);
    EXPECT_FALSE(DPCTLInputKernelBundle_IsEmpty(InKB));
    EXPECT_TRUE(DPCTLInputKernelBundle_HasKernelId(InKB, KIdA, DRef));
    EXPECT_GE(DPCTLInputKernelBundle_GetNumDeviceImages(InKB), 1u);

    auto ObjKB = DPCTLInputKernelBundle_Compile(InKB, nullptr);
    ASSERT_TRUE(ObjKB);
    EXPECT_TRUE(DPCTLObjectKernelBundle_HasKernelId(ObjKB, KIdA, nullptr));
    auto ObjCtx = DPCTLObjectKernelBundle_GetContext(ObjKB);
    EXPECT_TRUE(DPCTLContext_AreEq(ObjCtx, CRef));
    DPCTLContext_Delete(ObjCtx);

    auto LinkedKB = DPCTLObjectKernelBundle_Link(1, &ObjKB, DVRef);
    ASSERT_TRUE(LinkedKB);
    auto KRef = DPCTLKernelBundle_GetKernelById(LinkedKB, KIdA);
    EXPECT_TRUE(KRef);
    DPCTLKernel_Delete(KRef);

    auto BuiltKB = DPCTLInputKernelBundle_Build(InKB, DVRef);
    ASSERT_TRUE(BuiltKB);
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(BuiltKB, KIdB, DRef));

    DPCTLKernelBundle_Delete(BuiltKB);
    DPCTLKernelBundle_Delete(LinkedKB);
    DPCTLObjectKernelBundle_Delete(ObjKB);
    DPCTLInputKernelBundle_Delete(InKB);
}

TEST_P(TestKernelBundleState, ChkObjectFromContext)
{
    ASSERT_TRUE(KIdB);
    auto KIdVRef = DPCTLKernelIdVector_CreateFromArray(1, &KIdB);
    EXPECT_TRUE(
        DPCTLObjectKernelBundle_CanCreateFromContext(CRef, DVRef, KIdVRef));
    auto ObjKB =
        DPCTLObjectKernelBundle_CreateFromContext(CRef, DVRef, KIdVRef);
    ASSERT_TRUE(ObjKB);
    EXPECT_TRUE(DPCTLObjectKernelBundle_HasKernelId(ObjKB, KIdB, DRef));
    EXPECT_EQ(DPCTLObjectKernelBundle_GetBackend(ObjKB),
              DPCTLDevice_GetBackend(DRef));
    auto ExeKB = DPCTLObjectKernelBundle_Link(1, &ObjKB, nullptr);
    ASSERT_TRUE(ExeKB);
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(ExeKB, KIdB, DRef));
    DPCTLKernelBundle_Delete(ExeKB);
    DPCTLObjectKernelBundle_Delete(ObjKB);
    DPCTLKernelIdVector_Delete(KIdVRef);
}

TEST_P(TestKernelBundleState, ChkCopyAndJoin)
{
    auto InKB = DPCTLInputKernelBundle_CreateFromContext(CRef, DVRef, nullptr);
    ASSERT_TRUE(InKB);
    auto InCopy = DPCTLInputKernelBundle_Copy(InKB);
    ASSERT_TRUE(InCopy);
    DPCTLSyclInputKernelBundleRef InKBs[] = {InKB, InCopy};
    auto InJoined = DPCTLInputKernelBundle_Join(2, InKBs);
    ASSERT_TRUE(InJoined);
    EXPECT_FALSE(DPCTLInputKernelBundle_IsEmpty(InJoined));

    auto ObjKB = DPCTLInputKernelBundle_Compile(InKB, DVRef);
    ASSERT_TRUE(ObjKB);
    auto ObjCopy = DPCTLObjectKernelBundle_Copy(ObjKB);
    ASSERT_TRUE(ObjCopy);
    DPCTLSyclObjectKernelBundleRef ObjKBs[] = {ObjKB, ObjCopy};
    auto ObjJoined = DPCTLObjectKernelBundle_Join(2, ObjKBs);
    ASSERT_TRUE(ObjJoined);
    EXPECT_FALSE(DPCTLObjectKernelBundle_IsEmpty(ObjJoined));

    auto ExeA = DPCTLKernelBundle_CreateFromContext(CRef, DVRef, nullptr);
    ASSERT_TRUE(ExeA);
    auto ExeB = DPCTLKernelBundle_Copy(ExeA);
    ASSERT_TRUE(ExeB);
    DPCTLSyclKernelBundleRef ExeKBs[] = {ExeA, ExeB};
    auto ExeJoined = DPCTLKernelBundle_Join(2, ExeKBs);
    ASSERT_TRUE(ExeJoined);
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(ExeJoined, KIdA, DRef));

    DPCTLKernelBundle_Delete(ExeJoined);
    DPCTLKernelBundle_Delete(ExeB);
    DPCTLKernelBundle_Delete(ExeA);
    DPCTLObjectKernelBundle_Delete(ObjJoined);
    DPCTLObjectKernelBundle_Delete(ObjCopy);
    DPCTLObjectKernelBundle_Delete(ObjKB);
    DPCTLInputKernelBundle_Delete(InJoined);
    DPCTLInputKernelBundle_Delete(InCopy);
    DPCTLInputKernelBundle_Delete(InKB);
}

TEST_P(TestKernelBundleState, ChkNullArgs)
{
    EXPECT_EQ(DPCTLKernelBundle_CreateFromContext(nullptr, DVRef, nullptr),
              nullptr);
    EXPECT_FALSE(
        DPCTLInputKernelBundle_CanCreateFromContext(nullptr, nullptr, nullptr));
    EXPECT_EQ(DPCTLKernelBundle_Join(0, nullptr), nullptr);
    EXPECT_EQ(DPCTLObjectKernelBundle_Link(0, nullptr, nullptr), nullptr);
    DPCTLSyclObjectKernelBundleRef NullObj = nullptr;
    EXPECT_EQ(DPCTLObjectKernelBundle_Link(1, &NullObj, nullptr), nullptr);
    EXPECT_EQ(DPCTLInputKernelBundle_Compile(nullptr, DVRef), nullptr);
    EXPECT_EQ(DPCTLInputKernelBundle_Build(nullptr, nullptr), nullptr);
    EXPECT_EQ(DPCTLInputKernelBundle_Copy(nullptr), nullptr);
    EXPECT_EQ(DPCTLObjectKernelBundle_GetContext(nullptr), nullptr);
    EXPECT_EQ(DPCTLKernelBundle_GetDevices(nullptr), nullptr);
    EXPECT_EQ(DPCTLKernelBundle_GetKernelIds(nullptr), nullptr);
    EXPECT_EQ(DPCTLKernelBundle_GetBackend(nullptr), DPCTL_UNKNOWN_BACKEND);
    EXPECT_FALSE(DPCTLKernelBundle_IsEmpty(nullptr));
    EXPECT_EQ(DPCTLKernelBundle_GetNumDeviceImages(nullptr), 0u);
    EXPECT_EQ(DPCTLKernelBundle_GetKernelById(nullptr, KIdA), nullptr);

    auto KBRef = DPCTLKernelBundle_CreateFromContext(CRef, DVRef, nullptr);
    ASSERT_TRUE(KBRef);
    EXPECT_FALSE(DPCTLKernelBundle_HasKernelId(KBRef, nullptr, nullptr));
    EXPECT_FALSE(
        DPCTLKernelBundle_DeviceImageHasKernel(KBRef, 0, nullptr, nullptr));
    EXPECT_EQ(DPCTLKernelBundle_GetKernelById(KBRef, nullptr), nullptr);
    DPCTLKernelBundle_Delete(KBRef);

    EXPECT_NO_FATAL_FAILURE(DPCTLInputKernelBundle_Delete(nullptr));
    EXPECT_NO_FATAL_FAILURE(DPCTLObjectKernelBundle_Delete(nullptr));
}

TEST_P(TestKernelBundleState, ChkDeviceNotInContext)
{
    auto Devs = DPCTLDeviceMgr_GetDevices(DPCTLSyclDeviceType::DPCTL_ALL);
    size_t N = DPCTLDeviceVector_Size(Devs);
    DPCTLSyclDeviceRef Other = nullptr;
    for (size_t i = 0; i < N && !Other; ++i) {
        auto D = DPCTLDeviceVector_GetAt(Devs, i);
        if (!DPCTLDevice_AreEq(D, DRef))
            Other = D;
        else
            DPCTLDevice_Delete(D);
    }
    DPCTLDeviceVector_Delete(Devs);
    if (!Other)
        GTEST_SKIP_("Needs a second device");
    auto OtherV = DPCTLDeviceVector_CreateFromArray(1, &Other);
    EXPECT_EQ(DPCTLKernelBundle_CreateFromContext(CRef, OtherV, nullptr),
              nullptr);
    EXPECT_FALSE(DPCTLKernelBundle_CanCreateFromContext(CRef, OtherV, nullptr));
    DPCTLDeviceVector_Delete(OtherV);
    DPCTLDevice_Delete(Other);
}

TEST_P(TestKernelBundleState, ChkCreateWithSelector)
{
    ASSERT_TRUE(KIdA);
    SelectorData Data;
    Data.KId = KIdA;

    auto ExeKB = DPCTLKernelBundle_CreateFromContextWithSelector(
        CRef, DVRef, select_images, &Data);
    ASSERT_TRUE(ExeKB);
    EXPECT_GE(Data.Calls, 1u);
    EXPECT_TRUE(DPCTLKernelBundle_HasKernelId(ExeKB, KIdA, DRef));
    DPCTLKernelBundle_Delete(ExeKB);

    Data.Calls = 0;
    auto InKB = DPCTLInputKernelBundle_CreateFromContextWithSelector(
        CRef, nullptr, select_images, &Data);
    ASSERT_TRUE(InKB);
    EXPECT_GE(Data.Calls, 1u);
    EXPECT_TRUE(DPCTLInputKernelBundle_HasKernelId(InKB, KIdA, DRef));
    DPCTLInputKernelBundle_Delete(InKB);

    Data.Accept = false;
    auto ObjKB = DPCTLObjectKernelBundle_CreateFromContextWithSelector(
        CRef, DVRef, select_images, &Data);
    ASSERT_TRUE(ObjKB);
    EXPECT_TRUE(DPCTLObjectKernelBundle_IsEmpty(ObjKB));
    DPCTLObjectKernelBundle_Delete(ObjKB);
}

TEST_P(TestKernelBundleState, ChkCreateWithSelectorNullArgs)
{
    SelectorData Data;
    EXPECT_EQ(DPCTLKernelBundle_CreateFromContextWithSelector(CRef, DVRef,
                                                              nullptr, &Data),
              nullptr);
    EXPECT_EQ(DPCTLInputKernelBundle_CreateFromContextWithSelector(
                  nullptr, DVRef, select_images, &Data),
              nullptr);
    EXPECT_EQ(Data.Calls, 0u);
    EXPECT_FALSE(DPCTLDeviceImage_HasKernel(nullptr, KIdA, nullptr));
}

TEST_P(TestKernelBundleState, ChkKernelInfoWithDevice)
{
    ASSERT_TRUE(KIdA);
    auto KBRef = DPCTLKernelBundle_CreateFromContext(CRef, DVRef, nullptr);
    ASSERT_TRUE(KBRef);
    auto KRef = DPCTLKernelBundle_GetKernelById(KBRef, KIdA);
    ASSERT_TRUE(KRef);
    auto KDevs = DPCTLKernel_GetDevices(KRef);
    ASSERT_TRUE(KDevs);
    EXPECT_EQ(DPCTLDeviceVector_Size(KDevs), 1u);
    DPCTLDeviceVector_Delete(KDevs);
    EXPECT_EQ(DPCTLKernel_GetWorkGroupSizeForDevice(KRef, DRef),
              DPCTLKernel_GetWorkGroupSize(KRef));
    EXPECT_EQ(
        DPCTLKernel_GetPreferredWorkGroupSizeMultipleForDevice(KRef, DRef),
        DPCTLKernel_GetPreferredWorkGroupSizeMultiple(KRef));
    EXPECT_EQ(DPCTLKernel_GetPrivateMemSizeForDevice(KRef, DRef),
              DPCTLKernel_GetPrivateMemSize(KRef));
    EXPECT_EQ(DPCTLKernel_GetMaxNumSubGroupsForDevice(KRef, DRef),
              DPCTLKernel_GetMaxNumSubGroups(KRef));
    EXPECT_EQ(DPCTLKernel_GetMaxSubGroupSizeForDevice(KRef, DRef),
              DPCTLKernel_GetMaxSubGroupSize(KRef));
    EXPECT_EQ(DPCTLKernel_GetCompileNumSubGroupsForDevice(KRef, DRef),
              DPCTLKernel_GetCompileNumSubGroups(KRef));
    EXPECT_EQ(DPCTLKernel_GetCompileSubGroupSizeForDevice(KRef, DRef),
              DPCTLKernel_GetCompileSubGroupSize(KRef));
    EXPECT_GT(DPCTLKernel_GetWorkGroupSizeForDevice(KRef, DRef), 0u);
    EXPECT_EQ(DPCTLKernel_GetMaxSubGroupSizeForDevice(nullptr, DRef), 0u);
    DPCTLKernel_Delete(KRef);
    DPCTLKernelBundle_Delete(KBRef);
}

TEST_P(TestKernelBundleState, ChkInputQueries)
{
    ASSERT_TRUE(KIdA);
    auto KIdVRef = DPCTLKernelIdVector_CreateFromArray(1, &KIdA);
    auto InKB = DPCTLInputKernelBundle_CreateFromContext(CRef, DVRef, KIdVRef);
    DPCTLKernelIdVector_Delete(KIdVRef);
    ASSERT_TRUE(InKB);
    EXPECT_EQ(DPCTLInputKernelBundle_GetBackend(InKB),
              DPCTLDevice_GetBackend(DRef));
    EXPECT_FALSE(DPCTLInputKernelBundle_ContainsSpecializationConstants(InKB));
    EXPECT_NO_FATAL_FAILURE(
        DPCTLInputKernelBundle_NativeSpecializationConstant(InKB));

    auto Ctx = DPCTLInputKernelBundle_GetContext(InKB);
    ASSERT_TRUE(Ctx);
    EXPECT_TRUE(DPCTLContext_AreEq(Ctx, CRef));
    DPCTLContext_Delete(Ctx);

    auto Devs = DPCTLInputKernelBundle_GetDevices(InKB);
    ASSERT_TRUE(Devs);
    ASSERT_EQ(DPCTLDeviceVector_Size(Devs), 1u);
    auto D = DPCTLDeviceVector_GetAt(Devs, 0);
    EXPECT_TRUE(DPCTLDevice_AreEq(D, DRef));
    DPCTLDevice_Delete(D);
    DPCTLDeviceVector_Delete(Devs);

    auto KIds = DPCTLInputKernelBundle_GetKernelIds(InKB);
    ASSERT_TRUE(KIds);
    auto Found = find_kernel_id(KIds, kernel_id_name(KIdA));
    EXPECT_TRUE(Found);
    DPCTLKernelId_Delete(Found);
    DPCTLKernelIdVector_Delete(KIds);

    size_t NumImages = DPCTLInputKernelBundle_GetNumDeviceImages(InKB);
    ASSERT_GE(NumImages, 1u);
    bool InSomeImage = false;
    for (size_t i = 0; i < NumImages; ++i)
        InSomeImage |=
            DPCTLInputKernelBundle_DeviceImageHasKernel(InKB, i, KIdA, DRef);
    EXPECT_TRUE(InSomeImage);
    EXPECT_FALSE(DPCTLInputKernelBundle_DeviceImageHasKernel(InKB, NumImages,
                                                             KIdA, nullptr));

    DPCTLInputKernelBundle_Delete(InKB);
}

TEST_P(TestKernelBundleState, ChkObjectQueries)
{
    ASSERT_TRUE(KIdB);
    auto KIdVRef = DPCTLKernelIdVector_CreateFromArray(1, &KIdB);
    auto ObjKB =
        DPCTLObjectKernelBundle_CreateFromContext(CRef, DVRef, KIdVRef);
    DPCTLKernelIdVector_Delete(KIdVRef);
    ASSERT_TRUE(ObjKB);
    EXPECT_FALSE(DPCTLObjectKernelBundle_IsEmpty(ObjKB));
    EXPECT_FALSE(
        DPCTLObjectKernelBundle_ContainsSpecializationConstants(ObjKB));
    EXPECT_NO_FATAL_FAILURE(
        DPCTLObjectKernelBundle_NativeSpecializationConstant(ObjKB));

    auto Devs = DPCTLObjectKernelBundle_GetDevices(ObjKB);
    ASSERT_TRUE(Devs);
    ASSERT_EQ(DPCTLDeviceVector_Size(Devs), 1u);
    auto D = DPCTLDeviceVector_GetAt(Devs, 0);
    EXPECT_TRUE(DPCTLDevice_AreEq(D, DRef));
    DPCTLDevice_Delete(D);
    DPCTLDeviceVector_Delete(Devs);

    auto KIds = DPCTLObjectKernelBundle_GetKernelIds(ObjKB);
    ASSERT_TRUE(KIds);
    auto Found = find_kernel_id(KIds, kernel_id_name(KIdB));
    EXPECT_TRUE(Found);
    DPCTLKernelId_Delete(Found);
    DPCTLKernelIdVector_Delete(KIds);

    size_t NumImages = DPCTLObjectKernelBundle_GetNumDeviceImages(ObjKB);
    ASSERT_GE(NumImages, 1u);
    bool InSomeImage = false;
    for (size_t i = 0; i < NumImages; ++i)
        InSomeImage |=
            DPCTLObjectKernelBundle_DeviceImageHasKernel(ObjKB, i, KIdB, DRef);
    EXPECT_TRUE(InSomeImage);
    EXPECT_FALSE(DPCTLObjectKernelBundle_DeviceImageHasKernel(ObjKB, NumImages,
                                                              KIdB, nullptr));

    DPCTLObjectKernelBundle_Delete(ObjKB);
}

TEST_P(TestKernelBundleState, ChkStateQueriesNullArgs)
{
    EXPECT_EQ(DPCTLInputKernelBundle_GetBackend(nullptr),
              DPCTL_UNKNOWN_BACKEND);
    EXPECT_EQ(DPCTLInputKernelBundle_GetContext(nullptr), nullptr);
    EXPECT_EQ(DPCTLInputKernelBundle_GetDevices(nullptr), nullptr);
    EXPECT_EQ(DPCTLInputKernelBundle_GetKernelIds(nullptr), nullptr);
    EXPECT_FALSE(
        DPCTLInputKernelBundle_ContainsSpecializationConstants(nullptr));
    EXPECT_FALSE(DPCTLInputKernelBundle_NativeSpecializationConstant(nullptr));
    EXPECT_FALSE(
        DPCTLInputKernelBundle_DeviceImageHasKernel(nullptr, 0, KIdA, DRef));
    EXPECT_EQ(DPCTLObjectKernelBundle_GetDevices(nullptr), nullptr);
    EXPECT_EQ(DPCTLObjectKernelBundle_GetKernelIds(nullptr), nullptr);
    EXPECT_EQ(DPCTLObjectKernelBundle_GetNumDeviceImages(nullptr), 0u);
    EXPECT_FALSE(
        DPCTLObjectKernelBundle_ContainsSpecializationConstants(nullptr));
    EXPECT_FALSE(DPCTLObjectKernelBundle_NativeSpecializationConstant(nullptr));
    EXPECT_FALSE(
        DPCTLObjectKernelBundle_DeviceImageHasKernel(nullptr, 0, KIdA, DRef));
    EXPECT_FALSE(DPCTLKernelBundle_NativeSpecializationConstant(nullptr));
}

INSTANTIATE_TEST_SUITE_P(KernelBundleStates,
                         TestKernelBundleState,
                         ::testing::Values("opencl:gpu",
                                           "opencl:cpu",
                                           "level_zero:gpu"));
