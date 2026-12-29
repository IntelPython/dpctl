//===--- test_sycl_device_interface.cpp - Test cases for device interface  ===//
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2020 Intel Corporation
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
/// This file has unit test cases for functions defined in
/// dpctl_sycl_device_interface.h.
///
//===----------------------------------------------------------------------===//

#include "dpctl_sycl_device_interface.h"
#include "dpctl_sycl_device_selector_interface.h"
#include "dpctl_sycl_platform_interface.h"
#include "dpctl_sycl_type_casters.hpp"
#include "dpctl_utils.h"
#include "dpctl_utils_helper.h"

#include <algorithm>
#include <stddef.h>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

using namespace sycl;

struct TestDPCTLSyclDeviceInterface
    : public ::testing::TestWithParam<const char *>
{
    DPCTLSyclDeviceRef DRef = nullptr;

    TestDPCTLSyclDeviceInterface()
    {
        auto DS = DPCTLFilterSelector_Create(GetParam());
        if (DS) {
            EXPECT_NO_FATAL_FAILURE(DRef = DPCTLDevice_CreateFromSelector(DS));
        }
        DPCTLDeviceSelector_Delete(DS);
    }

    void SetUp()
    {
        if (!DRef) {
            auto message = "Skipping as no device of type " +
                           std::string(GetParam()) + ".";
            GTEST_SKIP_(message.c_str());
        }
    }

    ~TestDPCTLSyclDeviceInterface() { DPCTLDevice_Delete(DRef); }
};

TEST_P(TestDPCTLSyclDeviceInterface, ChkCopy)
{
    DPCTLSyclDeviceRef Copied_DRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(Copied_DRef = DPCTLDevice_Copy(DRef));
    EXPECT_TRUE(bool(Copied_DRef));
    EXPECT_TRUE(DPCTLDevice_AreEq(DRef, Copied_DRef));
    EXPECT_TRUE(DPCTLDevice_Hash(DRef) == DPCTLDevice_Hash(Copied_DRef));
    EXPECT_NO_FATAL_FAILURE(DPCTLDevice_Delete(Copied_DRef));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetBackend)
{
    DPCTLSyclBackendType BTy = DPCTLSyclBackendType::DPCTL_UNKNOWN_BACKEND;
    EXPECT_NO_FATAL_FAILURE(BTy = DPCTLDevice_GetBackend(DRef));
    EXPECT_TRUE([BTy] {
        switch (BTy) {
        case DPCTLSyclBackendType::DPCTL_CUDA:
            return true;
        case DPCTLSyclBackendType::DPCTL_HIP:
            return true;
        case DPCTLSyclBackendType::DPCTL_LEVEL_ZERO:
            return true;
        case DPCTLSyclBackendType::DPCTL_OPENCL:
            return true;
#ifdef __ADAPTIVECPP__
        case DPCTLSyclBackendType::DPCTL_OPENMP:
            return true;
#endif
        default:
            return false;
        }
    }());
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetDeviceType)
{
    DPCTLSyclDeviceType DTy = DPCTLSyclDeviceType::DPCTL_UNKNOWN_DEVICE;
    EXPECT_NO_FATAL_FAILURE(DTy = DPCTLDevice_GetDeviceType(DRef));
    EXPECT_TRUE(DTy != DPCTLSyclDeviceType::DPCTL_UNKNOWN_DEVICE);
    EXPECT_TRUE(DTy != DPCTLSyclDeviceType::DPCTL_ALL);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetDriverInfo)
{
    const char *DriverInfo = nullptr;
    EXPECT_NO_FATAL_FAILURE(DriverInfo = DPCTLDevice_GetDriverVersion(DRef));
    EXPECT_TRUE(DriverInfo != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLCString_Delete(DriverInfo));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetName)
{
    const char *Name = nullptr;
    EXPECT_NO_FATAL_FAILURE(Name = DPCTLDevice_GetName(DRef));
    EXPECT_TRUE(Name != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLCString_Delete(Name));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetVendorName)
{
    const char *VendorName = nullptr;
    EXPECT_NO_FATAL_FAILURE(VendorName = DPCTLDevice_GetVendor(DRef));
    EXPECT_TRUE(VendorName != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLCString_Delete(VendorName));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxComputeUnits)
{
    size_t n = 0;
    EXPECT_NO_FATAL_FAILURE(n = DPCTLDevice_GetMaxComputeUnits(DRef));
    EXPECT_TRUE(n > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetGlobalMemSize)
{
    size_t gm_sz = 0;
    EXPECT_NO_FATAL_FAILURE(gm_sz = DPCTLDevice_GetGlobalMemSize(DRef));
    EXPECT_TRUE(gm_sz > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetLocalMemSize)
{
    size_t lm_sz = 0;
    EXPECT_NO_FATAL_FAILURE(lm_sz = DPCTLDevice_GetLocalMemSize(DRef));
    EXPECT_TRUE(lm_sz > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxWorkItemDims)
{
    size_t n = 0;
    EXPECT_NO_FATAL_FAILURE(n = DPCTLDevice_GetMaxWorkItemDims(DRef));
    EXPECT_TRUE(n > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxWorkItemSizes1d)
{
    size_t *sizes = nullptr;
    EXPECT_NO_FATAL_FAILURE(sizes = DPCTLDevice_GetMaxWorkItemSizes1d(DRef));
    EXPECT_TRUE(sizes != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLSize_t_Array_Delete(sizes));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxWorkItemSizes2d)
{
    size_t *sizes = nullptr;
    EXPECT_NO_FATAL_FAILURE(sizes = DPCTLDevice_GetMaxWorkItemSizes2d(DRef));
    EXPECT_TRUE(sizes != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLSize_t_Array_Delete(sizes));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxWorkItemSizes3d)
{
    size_t *sizes = nullptr;
    EXPECT_NO_FATAL_FAILURE(sizes = DPCTLDevice_GetMaxWorkItemSizes3d(DRef));
    EXPECT_TRUE(sizes != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLSize_t_Array_Delete(sizes));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxWorkGroupSize)
{
    size_t n = 0;
    EXPECT_NO_FATAL_FAILURE(n = DPCTLDevice_GetMaxWorkGroupSize(DRef));
    // accelerators may report 0, all other devices must report a positive value
    if (!DPCTLDevice_IsAccelerator(DRef))
        EXPECT_TRUE(n > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxNumSubGroups)
{
    size_t n = 0;
    EXPECT_NO_FATAL_FAILURE(n = DPCTLDevice_GetMaxNumSubGroups(DRef));
    // accelerators may report 0, all other devices must report a positive value
    if (!DPCTLDevice_IsAccelerator(DRef))
        EXPECT_TRUE(n > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetSubGroupSizes)
{
    size_t sg_sizes_len = 0;
    size_t *sg_sizes = nullptr;
    EXPECT_NO_FATAL_FAILURE(
        sg_sizes = DPCTLDevice_GetSubGroupSizes(DRef, &sg_sizes_len));
    // accelerators may report 0, all other devices must report a positive value
    if (!DPCTLDevice_IsAccelerator(DRef))
        EXPECT_TRUE(sg_sizes_len > 0);
    for (size_t i = 0; i < sg_sizes_len; ++i) {
        EXPECT_TRUE(sg_sizes[i] > 0);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLSize_t_Array_Delete(sg_sizes));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPlatform)
{
    DPCTLSyclPlatformRef PRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(PRef = DPCTLDevice_GetPlatform(DRef));
    ASSERT_TRUE(PRef);
    EXPECT_NO_FATAL_FAILURE(DPCTLPlatform_Delete(PRef));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkIsAccelerator)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDevice_IsAccelerator(DRef));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkIsCPU)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDevice_IsCPU(DRef));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkIsGPU)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDevice_IsGPU(DRef));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthChar)
{
    uint32_t vector_width_char = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_char =
                                DPCTLDevice_GetPreferredVectorWidthChar(DRef));
    EXPECT_TRUE(vector_width_char != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthShort)
{
    uint32_t vector_width_short = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_short =
                                DPCTLDevice_GetPreferredVectorWidthShort(DRef));
    EXPECT_TRUE(vector_width_short != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthInt)
{
    uint32_t vector_width_int = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_int =
                                DPCTLDevice_GetPreferredVectorWidthInt(DRef));
    EXPECT_TRUE(vector_width_int != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthLong)
{
    uint32_t vector_width_long = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_long =
                                DPCTLDevice_GetPreferredVectorWidthLong(DRef));
    EXPECT_TRUE(vector_width_long != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthFloat)
{
    uint32_t vector_width_float = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_float =
                                DPCTLDevice_GetPreferredVectorWidthFloat(DRef));
    EXPECT_TRUE(vector_width_float != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthDouble)
{
    uint32_t vector_width_double = 0;
    EXPECT_NO_FATAL_FAILURE(
        vector_width_double = DPCTLDevice_GetPreferredVectorWidthDouble(DRef));
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("fp64"))))
    {
        EXPECT_TRUE(vector_width_double != 0);
    }
    else {
        EXPECT_TRUE(vector_width_double == 0);
    }
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPreferredVectorWidthHalf)
{
    uint32_t vector_width_half = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_half =
                                DPCTLDevice_GetPreferredVectorWidthHalf(DRef));
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("fp16"))))
    {
        // FIXME: zero value incorrectly returned for CPU in 2024.1,
        // even though aspect::fp16 is true
        EXPECT_TRUE(vector_width_half != 0 || DPCTLDevice_IsCPU(DRef));
    }
    else {
#ifndef __ADAPTIVECPP__
        // AdaptiveCpp reports nonzero widths without aspect::fp16
        EXPECT_TRUE(vector_width_half == 0);
#endif
    }
}

//
TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthChar)
{
    uint32_t vector_width_char = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_char =
                                DPCTLDevice_GetNativeVectorWidthChar(DRef));
    EXPECT_TRUE(vector_width_char != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthShort)
{
    uint32_t vector_width_short = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_short =
                                DPCTLDevice_GetNativeVectorWidthShort(DRef));
    EXPECT_TRUE(vector_width_short != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthInt)
{
    uint32_t vector_width_int = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_int =
                                DPCTLDevice_GetNativeVectorWidthInt(DRef));
    EXPECT_TRUE(vector_width_int != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthLong)
{
    uint32_t vector_width_long = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_long =
                                DPCTLDevice_GetNativeVectorWidthLong(DRef));
    EXPECT_TRUE(vector_width_long != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthFloat)
{
    uint32_t vector_width_float = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_float =
                                DPCTLDevice_GetNativeVectorWidthFloat(DRef));
    EXPECT_TRUE(vector_width_float != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthDouble)
{
    uint32_t vector_width_double = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_double =
                                DPCTLDevice_GetNativeVectorWidthDouble(DRef));
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("fp64"))))
    {
        EXPECT_TRUE(vector_width_double != 0);
    }
    else {
        // FIXME: DPC++ 2023 RT must have a bug, since it returns 1 for
        // devices without aspect::fp64
        // EXPECT_TRUE(vector_width_double == 0);
    }
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetNativeVectorWidthHalf)
{
    uint32_t vector_width_half = 0;
    EXPECT_NO_FATAL_FAILURE(vector_width_half =
                                DPCTLDevice_GetNativeVectorWidthHalf(DRef));
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("fp16"))))
    {
        // FIXME: zero value incorrectly returned for CPU in 2024.1,
        // even though aspect::fp16 is true
        EXPECT_TRUE(vector_width_half != 0 || DPCTLDevice_IsCPU(DRef));
    }
    else {
#ifndef __ADAPTIVECPP__
        // AdaptiveCpp reports nonzero widths without aspect::fp16
        EXPECT_TRUE(vector_width_half == 0);
#endif
    }
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxReadImageArgs)
{
    size_t max_read_image_args = 0;
    EXPECT_NO_FATAL_FAILURE(max_read_image_args =
                                DPCTLDevice_GetMaxReadImageArgs(DRef));
    size_t min_val = 128;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(max_read_image_args >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxWriteImageArgs)
{
    size_t max_write_image_args = 0;
    EXPECT_NO_FATAL_FAILURE(max_write_image_args =
                                DPCTLDevice_GetMaxWriteImageArgs(DRef));
    size_t min_val = 8;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(max_write_image_args >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetImage2dMaxWidth)
{
    size_t image_2d_max_width = 0;
    EXPECT_NO_FATAL_FAILURE(image_2d_max_width =
                                DPCTLDevice_GetImage2dMaxWidth(DRef));
    size_t min_val = 8192;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(image_2d_max_width >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetImage2dMaxHeight)
{
    size_t image_2d_max_height = 0;
    EXPECT_NO_FATAL_FAILURE(image_2d_max_height =
                                DPCTLDevice_GetImage2dMaxHeight(DRef));
    size_t min_val = 8192;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(image_2d_max_height >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetImage3dMaxWidth)
{
    size_t image_3d_max_width = 0;
    EXPECT_NO_FATAL_FAILURE(image_3d_max_width =
                                DPCTLDevice_GetImage3dMaxWidth(DRef));
    size_t min_val = 2048;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(image_3d_max_width >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetImage3dMaxHeight)
{
    size_t image_3d_max_height = 0;
    EXPECT_NO_FATAL_FAILURE(image_3d_max_height =
                                DPCTLDevice_GetImage3dMaxHeight(DRef));
    size_t min_val = 2048;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(image_3d_max_height >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetImage3dMaxDepth)
{
    size_t image_3d_max_depth = 0;
    EXPECT_NO_FATAL_FAILURE(image_3d_max_depth =
                                DPCTLDevice_GetImage3dMaxDepth(DRef));
    size_t min_val = 2048;
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(image_3d_max_depth >= min_val);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetImageMaxBufferSize)
{
    size_t image_max_buffer_size = 0;
    EXPECT_NO_FATAL_FAILURE(image_max_buffer_size =
                                DPCTLDevice_GetImageMaxBufferSize(DRef));
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("image"))))
        EXPECT_TRUE(image_max_buffer_size > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetParentDevice)
{
    DPCTLSyclDeviceRef pDRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(pDRef = DPCTLDevice_GetParentDevice(DRef));
    EXPECT_TRUE(pDRef == nullptr);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPartitionMaxSubDevices)
{
    uint32_t max_part = 0;
    size_t max_cu = 0;
    EXPECT_NO_FATAL_FAILURE(max_part =
                                DPCTLDevice_GetPartitionMaxSubDevices(DRef));
    EXPECT_NO_FATAL_FAILURE(max_cu = DPCTLDevice_GetMaxComputeUnits(DRef));
    EXPECT_TRUE(max_part <= max_cu);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetProfilingTimerResolution)
{
    size_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res =
                                DPCTLDevice_GetProfilingTimerResolution(DRef));
    EXPECT_TRUE(res != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxMemAllocSize)
{
    uint64_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxMemAllocSize(DRef));
    EXPECT_TRUE(res != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetGlobalMemCacheSize)
{
    uint64_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetGlobalMemCacheSize(DRef));
    EXPECT_TRUE(res != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetGlobalMemCacheLineSize)
{
    uint32_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetGlobalMemCacheLineSize(DRef));
    EXPECT_TRUE(res != 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetGetMaxClockFrequency)
{
    uint32_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxClockFrequency(DRef));
    EXPECT_TRUE(res >= 0);
    // FIXME: DPC++ may return 0 for some CPUs
    // unknown whether bug or expected behavior
    // EXPECT_TRUE(res > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetGlobalMemCacheType)
{
    DPCTLGlobalMemCacheType res = DPCTL_MEM_CACHE_TYPE_INDETERMINATE;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetGlobalMemCacheType(DRef));
    EXPECT_TRUE(res != DPCTL_MEM_CACHE_TYPE_INDETERMINATE);
    EXPECT_TRUE((res == DPCTL_MEM_CACHE_TYPE_NONE ||
                 res == DPCTL_MEM_CACHE_TYPE_READ_ONLY ||
                 res == DPCTL_MEM_CACHE_TYPE_READ_WRITE));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetCompositeDevice)
{
    DPCTLSyclDeviceRef CDRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(CDRef = DPCTLDevice_GetCompositeDevice(DRef));
    if (DPCTLDevice_HasAspect(DRef, DPCTLSyclAspectType::is_component)) {
        EXPECT_TRUE(CDRef != nullptr);
    }
    else {
        EXPECT_TRUE(CDRef == nullptr);
    }
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetVendorId)
{
    uint32_t vid = 0;
    EXPECT_NO_FATAL_FAILURE(vid = DPCTLDevice_GetVendorId(DRef));
    EXPECT_TRUE(vid > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetAddressBits)
{
    uint32_t ab = 0;
    EXPECT_NO_FATAL_FAILURE(ab = DPCTLDevice_GetAddressBits(DRef));
    EXPECT_TRUE(ab == 32 || ab == 64);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxSamplers)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDevice_GetMaxSamplers(DRef));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMaxParameterSize)
{
    size_t mps = 0;
    EXPECT_NO_FATAL_FAILURE(mps = DPCTLDevice_GetMaxParameterSize(DRef));
    EXPECT_TRUE(mps > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetMemBaseAddrAlign)
{
    uint32_t align = 0;
    EXPECT_NO_FATAL_FAILURE(align = DPCTLDevice_GetMemBaseAddrAlign(DRef));
    EXPECT_TRUE(align > 0);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetErrorCorrectionSupport)
{
    bool ecs = false;
    EXPECT_NO_FATAL_FAILURE(ecs = DPCTLDevice_GetErrorCorrectionSupport(DRef));
    (void)ecs;
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkIsAvailable)
{
    bool avail = false;
    EXPECT_NO_FATAL_FAILURE(avail = DPCTLDevice_IsAvailable(DRef));
    EXPECT_TRUE(avail);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetVersion)
{
    const char *ver = nullptr;
    EXPECT_NO_FATAL_FAILURE(ver = DPCTLDevice_GetVersion(DRef));
    EXPECT_TRUE(ver != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLCString_Delete(ver));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetBackendVersion)
{
#ifdef __ADAPTIVECPP__
    EXPECT_TRUE(DPCTLDevice_GetBackendVersion(DRef) == nullptr);
    return;
#endif
    const char *ver = nullptr;
    EXPECT_NO_FATAL_FAILURE(ver = DPCTLDevice_GetBackendVersion(DRef));
    EXPECT_TRUE(ver != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLCString_Delete(ver));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetLocalMemType)
{
    DPCTLLocalMemType lmt = DPCTL_LOCAL_MEM_TYPE_UNKNOWN;
    EXPECT_NO_FATAL_FAILURE(lmt = DPCTLDevice_GetLocalMemType(DRef));
    EXPECT_TRUE(lmt == DPCTL_LOCAL_MEM_TYPE_NONE ||
                lmt == DPCTL_LOCAL_MEM_TYPE_LOCAL ||
                lmt == DPCTL_LOCAL_MEM_TYPE_GLOBAL);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPartitionTypeProperty)
{
    DPCTLPartitionPropertyType ptp = DPCTL_PARTITION_UNKNOWN;
    EXPECT_NO_FATAL_FAILURE(ptp = DPCTLDevice_GetPartitionTypeProperty(DRef));
    EXPECT_TRUE(
        ptp == DPCTL_PARTITION_UNKNOWN || ptp == DPCTL_PARTITION_NO_PARTITION ||
        ptp == DPCTL_PARTITION_EQUALLY || ptp == DPCTL_PARTITION_BY_COUNTS ||
        ptp == DPCTL_PARTITION_BY_AFFINITY_DOMAIN);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetHalfFPConfig)
{
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(arr = DPCTLDevice_GetHalfFPConfig(DRef, &len));
    // half_fp_config is empty for devices without aspect::fp16
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("fp16"))))
    {
        EXPECT_TRUE(len > 0);
        EXPECT_TRUE(arr != nullptr);
    }
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_FP_DENORM && arr[i] <= DPCTL_FP_SOFT_FLOAT);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetSingleFPConfig)
{
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(arr = DPCTLDevice_GetSingleFPConfig(DRef, &len));
    EXPECT_TRUE(len > 0);
    EXPECT_TRUE(arr != nullptr);
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_FP_DENORM && arr[i] <= DPCTL_FP_SOFT_FLOAT);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetDoubleFPConfig)
{
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(arr = DPCTLDevice_GetDoubleFPConfig(DRef, &len));
    // double_fp_config is empty for devices without aspect::fp64
    if (DPCTLDevice_HasAspect(DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                        DPCTL_StrToAspectType("fp64"))))
    {
        EXPECT_TRUE(len > 0);
        EXPECT_TRUE(arr != nullptr);
    }
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_FP_DENORM && arr[i] <= DPCTL_FP_SOFT_FLOAT);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetAtomicMemoryOrderCapabilities)
{
#ifdef __ADAPTIVECPP__
    size_t n = 1;
    EXPECT_TRUE(DPCTLDevice_GetAtomicMemoryOrderCapabilities(DRef, &n) ==
                nullptr);
    EXPECT_EQ(n, 0u);
    return;
#endif
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicMemoryOrderCapabilities(DRef, &len));
    EXPECT_TRUE(len > 0);
    EXPECT_TRUE(arr != nullptr);
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_MEMORY_ORDER_RELAXED &&
                    arr[i] <= DPCTL_MEMORY_ORDER_SEQ_CST);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetAtomicFenceOrderCapabilities)
{
#ifdef __ADAPTIVECPP__
    size_t n = 1;
    EXPECT_TRUE(DPCTLDevice_GetAtomicFenceOrderCapabilities(DRef, &n) ==
                nullptr);
    EXPECT_EQ(n, 0u);
    return;
#endif
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicFenceOrderCapabilities(DRef, &len));
    EXPECT_TRUE(len > 0);
    EXPECT_TRUE(arr != nullptr);
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_MEMORY_ORDER_RELAXED &&
                    arr[i] <= DPCTL_MEMORY_ORDER_SEQ_CST);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetAtomicMemoryScopeCapabilities)
{
#ifdef __ADAPTIVECPP__
    size_t n = 1;
    EXPECT_TRUE(DPCTLDevice_GetAtomicMemoryScopeCapabilities(DRef, &n) ==
                nullptr);
    EXPECT_EQ(n, 0u);
    return;
#endif
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicMemoryScopeCapabilities(DRef, &len));
    EXPECT_TRUE(len > 0);
    EXPECT_TRUE(arr != nullptr);
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_MEMORY_SCOPE_WORK_ITEM &&
                    arr[i] <= DPCTL_MEMORY_SCOPE_SYSTEM);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetAtomicFenceScopeCapabilities)
{
#ifdef __ADAPTIVECPP__
    size_t n = 1;
    EXPECT_TRUE(DPCTLDevice_GetAtomicFenceScopeCapabilities(DRef, &n) ==
                nullptr);
    EXPECT_EQ(n, 0u);
    return;
#endif
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicFenceScopeCapabilities(DRef, &len));
    EXPECT_TRUE(len > 0);
    EXPECT_TRUE(arr != nullptr);
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_MEMORY_SCOPE_WORK_ITEM &&
                    arr[i] <= DPCTL_MEMORY_SCOPE_SYSTEM);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPartitionProperties)
{
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(arr =
                                DPCTLDevice_GetPartitionProperties(DRef, &len));
    // may be empty if device doesn't support partitioning
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(arr[i] >= DPCTL_PARTITION_NO_PARTITION &&
                    arr[i] <= DPCTL_PARTITION_BY_AFFINITY_DOMAIN);
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPartitionAffinityDomains)
{
    int *arr = nullptr;
    size_t len = 0;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetPartitionAffinityDomains(DRef, &len));
    // may be empty if device doesn't support partitioning by affinity
    for (size_t i = 0; i < len; ++i) {
        EXPECT_TRUE(
            arr[i] >= DPCTLPartitionAffinityDomainType::not_applicable &&
            arr[i] <= DPCTLPartitionAffinityDomainType::next_partitionable)
            << "Unrecognized partition affinity domain reported";
    }
    EXPECT_NO_FATAL_FAILURE(DPCTLInt_Array_Delete(arr));
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetPartitionTypeAffinityDomain)
{
    DPCTLPartitionAffinityDomainType ptad =
        DPCTL_PARTITION_AFFINITY_DOMAIN_UNKNOWN;
    EXPECT_NO_FATAL_FAILURE(
        ptad = DPCTLDevice_GetPartitionTypeAffinityDomain(DRef));
    EXPECT_TRUE(ptad == DPCTLPartitionAffinityDomainType::not_applicable ||
                ptad == DPCTLPartitionAffinityDomainType::numa ||
                ptad == DPCTLPartitionAffinityDomainType::L4_cache ||
                ptad == DPCTLPartitionAffinityDomainType::L3_cache ||
                ptad == DPCTLPartitionAffinityDomainType::L2_cache ||
                ptad == DPCTLPartitionAffinityDomainType::L1_cache ||
                ptad == DPCTLPartitionAffinityDomainType::next_partitionable);
}

TEST_P(TestDPCTLSyclDeviceInterface, ChkGetUUID)
{
    uint8_t uuid[16] = {};
    bool found = false;
    EXPECT_NO_FATAL_FAILURE(found = DPCTLDevice_GetUUID(DRef, uuid));
#ifdef __ADAPTIVECPP__
    EXPECT_FALSE(found);
#else
    auto D = dpctl::syclinterface::unwrap<device>(DRef);
    EXPECT_EQ(found, D->has(aspect::ext_intel_device_info_uuid));
    if (found) {
        auto expected = D->get_info<ext::intel::info::device::uuid>();
        EXPECT_TRUE(std::equal(expected.begin(), expected.end(), uuid));
    }
#endif
    EXPECT_FALSE(DPCTLDevice_GetUUID(DRef, nullptr));
}

INSTANTIATE_TEST_SUITE_P(DPCTLDeviceFns,
                         TestDPCTLSyclDeviceInterface,
                         ::testing::Values("opencl",
                                           "opencl:gpu",
                                           "opencl:cpu",
                                           "opencl:gpu:0",
                                           "gpu",
                                           "cpu",
                                           "level_zero",
                                           "level_zero:gpu",
                                           "opencl:cpu:0",
                                           "level_zero:gpu:0",
                                           "gpu:0",
                                           "gpu:1",
                                           "1"));

struct TestDPCTLSyclDeviceNullArgs : public ::testing::Test
{
    DPCTLSyclDeviceRef Null_DRef = nullptr;
    DPCTLSyclDeviceSelectorRef Null_DSRef = nullptr;
};

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkCopy)
{
    DPCTLSyclDeviceRef Copied_DRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(Copied_DRef = DPCTLDevice_Copy(Null_DRef));
    ASSERT_FALSE(bool(Copied_DRef));
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkCreateFromSelector)
{
    DPCTLSyclDeviceRef Created_DRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(Created_DRef =
                                DPCTLDevice_CreateFromSelector(Null_DSRef));
    ASSERT_FALSE(bool(Created_DRef));
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkDelete)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDevice_Delete(Null_DRef));
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetDeviceType)
{
    DPCTLSyclDeviceType DTy = DPCTLSyclDeviceType::DPCTL_UNKNOWN_DEVICE;
    EXPECT_NO_FATAL_FAILURE(DTy = DPCTLDevice_GetDeviceType(Null_DRef));
    ASSERT_TRUE(DTy == DPCTLSyclDeviceType::DPCTL_UNKNOWN_DEVICE);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkIsAccelerator)
{
    bool is_acc = true;
    EXPECT_NO_FATAL_FAILURE(is_acc = DPCTLDevice_IsAccelerator(Null_DRef));
    ASSERT_FALSE(is_acc);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkIsCPU)
{
    bool is_cpu = true;
    EXPECT_NO_FATAL_FAILURE(is_cpu = DPCTLDevice_IsCPU(Null_DRef));
    ASSERT_FALSE(is_cpu);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkIsGPU)
{
    bool is_gpu = true;
    EXPECT_NO_FATAL_FAILURE(is_gpu = DPCTLDevice_IsGPU(Null_DRef));
    ASSERT_FALSE(is_gpu);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxComputeUnits)
{
    uint32_t mcu = -1;
    EXPECT_NO_FATAL_FAILURE(mcu = DPCTLDevice_GetMaxComputeUnits(Null_DRef));
    ASSERT_TRUE(mcu == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetGlobalMemSize)
{
    uint64_t gmsz = -1;
    EXPECT_NO_FATAL_FAILURE(gmsz = DPCTLDevice_GetGlobalMemSize(Null_DRef));
    ASSERT_TRUE(gmsz == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetLocalMemSize)
{
    uint64_t lmsz = -1;
    EXPECT_NO_FATAL_FAILURE(lmsz = DPCTLDevice_GetLocalMemSize(Null_DRef));
    ASSERT_TRUE(lmsz == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxWorkItemDims)
{
    uint32_t md = -1;
    EXPECT_NO_FATAL_FAILURE(md = DPCTLDevice_GetMaxWorkItemDims(Null_DRef));
    ASSERT_TRUE(md == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxWorkItemSizes1d)
{
    size_t *sz = nullptr;
    EXPECT_NO_FATAL_FAILURE(sz = DPCTLDevice_GetMaxWorkItemSizes1d(Null_DRef));
    ASSERT_TRUE(sz == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxWorkItemSizes2d)
{
    size_t *sz = nullptr;
    EXPECT_NO_FATAL_FAILURE(sz = DPCTLDevice_GetMaxWorkItemSizes2d(Null_DRef));
    ASSERT_TRUE(sz == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxWorkItemSizes3d)
{
    size_t *sz = nullptr;
    EXPECT_NO_FATAL_FAILURE(sz = DPCTLDevice_GetMaxWorkItemSizes3d(Null_DRef));
    ASSERT_TRUE(sz == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxWorkGroupSize)
{
    size_t m = -1;
    EXPECT_NO_FATAL_FAILURE(m = DPCTLDevice_GetMaxWorkGroupSize(Null_DRef));
    ASSERT_TRUE(m == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxNumSubGroups)
{
    uint32_t nsg = -1;
    EXPECT_NO_FATAL_FAILURE(nsg = DPCTLDevice_GetMaxNumSubGroups(Null_DRef));
    ASSERT_TRUE(nsg == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPlatform)
{
    DPCTLSyclPlatformRef PRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(PRef = DPCTLDevice_GetPlatform(Null_DRef));
    ASSERT_TRUE(PRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkName)
{
    const char *name = nullptr;
    EXPECT_NO_FATAL_FAILURE(name = DPCTLDevice_GetName(Null_DRef));
    ASSERT_TRUE(name == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkVendor)
{
    const char *vendor = nullptr;
    EXPECT_NO_FATAL_FAILURE(vendor = DPCTLDevice_GetVendor(Null_DRef));
    ASSERT_TRUE(vendor == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkDriverVersion)
{
    const char *driver_version = nullptr;
    EXPECT_NO_FATAL_FAILURE(driver_version =
                                DPCTLDevice_GetDriverVersion(Null_DRef));
    ASSERT_TRUE(driver_version == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkAreEq)
{
    bool are_eq = true;
    EXPECT_NO_FATAL_FAILURE(are_eq = DPCTLDevice_AreEq(Null_DRef, Null_DRef));
    ASSERT_FALSE(are_eq);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkHasAspect)
{
    bool has_fp64 = true;
    EXPECT_NO_FATAL_FAILURE(has_fp64 = DPCTLDevice_HasAspect(
                                Null_DRef, DPCTL_SyclAspectToDPCTLAspectType(
                                               DPCTL_StrToAspectType("fp64"))));
    ASSERT_FALSE(has_fp64);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxReadWriteImageArgs)
{
    uint32_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxReadImageArgs(Null_DRef));
    ASSERT_TRUE(res == 0);
    uint32_t wes = 0;
    EXPECT_NO_FATAL_FAILURE(wes = DPCTLDevice_GetMaxWriteImageArgs(Null_DRef));
    ASSERT_TRUE(wes == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxImageDims)
{
    size_t res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetImage2dMaxWidth(Null_DRef));
    ASSERT_TRUE(res == 0);

    res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetImage2dMaxHeight(Null_DRef));
    ASSERT_TRUE(res == 0);

    res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetImage3dMaxHeight(Null_DRef));
    ASSERT_TRUE(res == 0);

    res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetImage3dMaxWidth(Null_DRef));
    ASSERT_TRUE(res == 0);

    res = 0;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetImage3dMaxDepth(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPreferredVectorWidth)
{
    uint32_t w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthChar(Null_DRef));
    ASSERT_TRUE(w == 0);

    w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthShort(Null_DRef));
    ASSERT_TRUE(w == 0);

    w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthInt(Null_DRef));
    ASSERT_TRUE(w == 0);

    w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthLong(Null_DRef));
    ASSERT_TRUE(w == 0);

    w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthHalf(Null_DRef));
    ASSERT_TRUE(w == 0);

    w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthFloat(Null_DRef));
    ASSERT_TRUE(w == 0);

    w = -1;
    EXPECT_NO_FATAL_FAILURE(
        w = DPCTLDevice_GetPreferredVectorWidthDouble(Null_DRef));
    ASSERT_TRUE(w == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetParentDevice)
{
    DPCTLSyclDeviceRef pDRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(pDRef = DPCTLDevice_GetParentDevice(Null_DRef));
    ASSERT_TRUE(pDRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPartitionMaxSubDevices)
{
    uint32_t max_part = 0;
    EXPECT_NO_FATAL_FAILURE(
        max_part = DPCTLDevice_GetPartitionMaxSubDevices(Null_DRef));
    ASSERT_TRUE(max_part == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkCreateSubDevicesEqually)
{
    DPCTLDeviceVectorRef DVRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(
        DVRef = DPCTLDevice_CreateSubDevicesEqually(Null_DRef, 2));
    ASSERT_TRUE(DVRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkCreateSubDevicesByCounts)
{
    DPCTLDeviceVectorRef DVRef = nullptr;
    size_t counts[2] = {1, 1};
    EXPECT_NO_FATAL_FAILURE(
        DVRef = DPCTLDevice_CreateSubDevicesByCounts(Null_DRef, counts, 2));
    ASSERT_TRUE(DVRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkCreateSubDevicesByAffinity)
{
    DPCTLDeviceVectorRef DVRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(
        DVRef = DPCTLDevice_CreateSubDevicesByAffinity(
            Null_DRef, DPCTLPartitionAffinityDomainType::not_applicable));
    ASSERT_TRUE(DVRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkHash)
{
    size_t hash = 0;
    EXPECT_NO_FATAL_FAILURE(hash = DPCTLDevice_Hash(Null_DRef));
    ASSERT_TRUE(hash == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetProfilingTimerResolution)
{
    size_t res = 1;
    EXPECT_NO_FATAL_FAILURE(
        res = DPCTLDevice_GetProfilingTimerResolution(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxMemAllocSize)
{
    uint64_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxMemAllocSize(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetGlobalMemCacheSize)
{
    uint64_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetGlobalMemCacheSize(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetGlobalMemCacheLineSize)
{
    uint32_t res = 1;
    EXPECT_NO_FATAL_FAILURE(
        res = DPCTLDevice_GetGlobalMemCacheLineSize(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxClockFrequency)
{
    uint32_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxClockFrequency(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetGlobalMemCacheType)
{
    DPCTLGlobalMemCacheType res = DPCTL_MEM_CACHE_TYPE_NONE;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetGlobalMemCacheType(Null_DRef));
    ASSERT_TRUE(res == DPCTL_MEM_CACHE_TYPE_INDETERMINATE);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetSubGroupSizes)
{
    size_t *sg_sizes = nullptr;
    size_t sg_sizes_len = 0;
    EXPECT_NO_FATAL_FAILURE(
        sg_sizes = DPCTLDevice_GetSubGroupSizes(Null_DRef, &sg_sizes_len));
    ASSERT_TRUE(sg_sizes == nullptr);
    ASSERT_TRUE(sg_sizes_len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetComponentDevices)
{
    DPCTLDeviceVectorRef cDVRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(cDVRef =
                                DPCTLDevice_GetComponentDevices(Null_DRef));
    ASSERT_TRUE(cDVRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetCompositeDevice)
{
    DPCTLSyclDeviceRef CDRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(CDRef = DPCTLDevice_GetCompositeDevice(Null_DRef));
    EXPECT_TRUE(CDRef == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetImageMaxBufferSize)
{
    size_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetImageMaxBufferSize(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetHalfFPConfig)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(arr = DPCTLDevice_GetHalfFPConfig(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetDoubleFPConfig)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(arr =
                                DPCTLDevice_GetDoubleFPConfig(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetAtomicFenceOrderCapabilities)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicFenceOrderCapabilities(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetAtomicFenceScopeCapabilities)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicFenceScopeCapabilities(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPartitionAffinityDomains)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetPartitionAffinityDomains(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPartitionTypeAffinityDomain)
{
    DPCTLPartitionAffinityDomainType res =
        DPCTLPartitionAffinityDomainType::numa;
    EXPECT_NO_FATAL_FAILURE(
        res = DPCTLDevice_GetPartitionTypeAffinityDomain(Null_DRef));
    ASSERT_TRUE(res == DPCTLPartitionAffinityDomainType::
                           DPCTL_PARTITION_AFFINITY_DOMAIN_UNKNOWN);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetVendorId)
{
    uint32_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetVendorId(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetAddressBits)
{
    uint32_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetAddressBits(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxSamplers)
{
    uint32_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxSamplers(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMaxParameterSize)
{
    size_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMaxParameterSize(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetMemBaseAddrAlign)
{
    uint32_t res = 1;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetMemBaseAddrAlign(Null_DRef));
    ASSERT_TRUE(res == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetErrorCorrectionSupport)
{
    bool res = true;
    EXPECT_NO_FATAL_FAILURE(
        res = DPCTLDevice_GetErrorCorrectionSupport(Null_DRef));
    ASSERT_FALSE(res);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkIsAvailable)
{
    bool res = true;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_IsAvailable(Null_DRef));
    ASSERT_FALSE(res);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetVersion)
{
    const char *version = nullptr;
    EXPECT_NO_FATAL_FAILURE(version = DPCTLDevice_GetVersion(Null_DRef));
    ASSERT_TRUE(version == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetBackendVersion)
{
    const char *version = nullptr;
    EXPECT_NO_FATAL_FAILURE(version = DPCTLDevice_GetBackendVersion(Null_DRef));
    ASSERT_TRUE(version == nullptr);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetLocalMemType)
{
    DPCTLLocalMemType res = DPCTL_LOCAL_MEM_TYPE_LOCAL;
    EXPECT_NO_FATAL_FAILURE(res = DPCTLDevice_GetLocalMemType(Null_DRef));
    ASSERT_TRUE(res == DPCTL_LOCAL_MEM_TYPE_UNKNOWN);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPartitionTypeProperty)
{
    DPCTLPartitionPropertyType res = DPCTL_PARTITION_EQUALLY;
    EXPECT_NO_FATAL_FAILURE(
        res = DPCTLDevice_GetPartitionTypeProperty(Null_DRef));
    ASSERT_TRUE(res == DPCTL_PARTITION_UNKNOWN);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetSingleFPConfig)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(arr =
                                DPCTLDevice_GetSingleFPConfig(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetAtomicMemoryOrderCapabilities)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicMemoryOrderCapabilities(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetAtomicMemoryScopeCapabilities)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetAtomicMemoryScopeCapabilities(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetPartitionProperties)
{
    int *arr = nullptr;
    size_t len = 1;
    EXPECT_NO_FATAL_FAILURE(
        arr = DPCTLDevice_GetPartitionProperties(Null_DRef, &len));
    ASSERT_TRUE(arr == nullptr);
    ASSERT_TRUE(len == 0);
}

TEST_F(TestDPCTLSyclDeviceNullArgs, ChkGetUUID)
{
    uint8_t uuid[16] = {};
    bool found = true;
    EXPECT_NO_FATAL_FAILURE(found = DPCTLDevice_GetUUID(Null_DRef, uuid));
    ASSERT_FALSE(found);
}
