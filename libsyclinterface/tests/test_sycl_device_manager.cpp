//===------- test_sycl_device_manager.cpp - Test cases for device manager  ===//
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2021 Intel Corporation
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
/// dpctl_sycl_device_manager.h.
///
//===----------------------------------------------------------------------===//

#include "dpctl_device_selection.hpp"
#include "dpctl_sycl_device_interface.h"
#include "dpctl_sycl_device_manager.h"
#include "dpctl_sycl_device_selector_interface.h"
#include "dpctl_utils.h"
#include "dpctl_utils_helper.h"

#include <stddef.h>

#include <gtest/gtest.h>
#include <optional>
#include <string>

using dpctl::syclinterface::dpctl_default_selector;

struct TestDPCTLDeviceManager : public ::testing::TestWithParam<const char *>
{
    DPCTLSyclDeviceSelectorRef DSRef = nullptr;
    DPCTLSyclDeviceRef DRef = nullptr;

    TestDPCTLDeviceManager()
    {
        EXPECT_NO_FATAL_FAILURE(DSRef = DPCTLFilterSelector_Create(GetParam()));
        EXPECT_NO_FATAL_FAILURE(DRef = DPCTLDevice_CreateFromSelector(DSRef));
    }

    void SetUp()
    {
        if (!DRef) {
            auto message = "Skipping as no device of type " +
                           std::string(GetParam()) + ".";
            GTEST_SKIP_(message.c_str());
        }
    }

    ~TestDPCTLDeviceManager()
    {
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceSelector_Delete(DSRef));
        EXPECT_NO_FATAL_FAILURE(DPCTLDevice_Delete(DRef));
    }
};

TEST_P(TestDPCTLDeviceManager, ChkGetRelativeId)
{
    int64_t rel_id = -1;
    EXPECT_NO_FATAL_FAILURE(rel_id = DPCTLDeviceMgr_GetRelativeId(DRef));
    EXPECT_FALSE(rel_id == -1);
}

TEST_P(TestDPCTLDeviceManager, ChkPrintDeviceInfo)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDeviceMgr_PrintDeviceInfo(DRef));
}

TEST_P(TestDPCTLDeviceManager, ChkGetDeviceInfoStr)
{
    const char *info_str = nullptr;
    EXPECT_NO_FATAL_FAILURE(info_str = DPCTLDeviceMgr_GetDeviceInfoStr(DRef));
    ASSERT_TRUE(info_str != nullptr);
    EXPECT_NO_FATAL_FAILURE(DPCTLCString_Delete(info_str));
}

TEST_P(TestDPCTLDeviceManager, ChkGetCachedContext)
{
    DPCTLSyclContextRef CRef = nullptr;
    EXPECT_NO_FATAL_FAILURE(CRef = DPCTLDeviceMgr_GetCachedContext(DRef));
    ASSERT_TRUE(CRef != nullptr);
}

INSTANTIATE_TEST_SUITE_P(DeviceMgrFunctions,
                         TestDPCTLDeviceManager,
                         ::testing::Values("opencl:gpu:0",
                                           "opencl:cpu:0",
                                           "level_zero:gpu:0"));

struct TestDPCTLGetDevices : public ::testing::TestWithParam<int>
{
    DPCTLDeviceVectorRef DV = nullptr;
    size_t nDevices = 0;

    TestDPCTLGetDevices()
    {
        EXPECT_NO_FATAL_FAILURE(DV = DPCTLDeviceMgr_GetDevices(GetParam()));
        EXPECT_TRUE(DV != nullptr);
        EXPECT_NO_FATAL_FAILURE(nDevices = DPCTLDeviceVector_Size(DV));
        EXPECT_TRUE(nDevices == DPCTLDeviceMgr_GetNumDevices(GetParam()));
    }

    void SetUp()
    {
        if (!nDevices) {
            GTEST_SKIP_("Skipping as no devices returned for identifier");
        }
    }

    ~TestDPCTLGetDevices()
    {
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Clear(DV));
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Delete(DV));
    }
};

TEST_P(TestDPCTLGetDevices, ChkGetAt)
{
    for (auto i = 0ul; i < nDevices; ++i) {
        DPCTLSyclDeviceRef DRef = nullptr;
        EXPECT_NO_FATAL_FAILURE(DRef = DPCTLDeviceVector_GetAt(DV, i));
        ASSERT_TRUE(DRef != nullptr);
    }
}

INSTANTIATE_TEST_SUITE_P(
    GetDevices,
    TestDPCTLGetDevices,
    ::testing::Values(DPCTLSyclBackendType::DPCTL_LEVEL_ZERO,
                      DPCTLSyclBackendType::DPCTL_OPENCL,
                      DPCTLSyclBackendType::DPCTL_OPENCL |
                          DPCTLSyclDeviceType::DPCTL_GPU));

struct TestGetNumDevicesForDTy : public ::testing::TestWithParam<int>
{
    int param;
    sycl::info::device_type sycl_dty;

    TestGetNumDevicesForDTy()
    {
        param = GetParam();
        DPCTLSyclDeviceType DTy = DPCTLSyclDeviceType(param);
        sycl_dty = DPCTL_DPCTLDeviceTypeToSyclDeviceType(DTy);
    }
};

TEST_P(TestGetNumDevicesForDTy, ChkGetNumDevices)
{
    auto devices = sycl::device::get_devices(sycl_dty);
    size_t nDevices = 0;
    dpctl_default_selector mRanker;
    for (const sycl::device &d : devices) {
        if (mRanker(d) < 0)
            continue;
        ++nDevices;
    }
    EXPECT_TRUE(nDevices == DPCTLDeviceMgr_GetNumDevices(param));
}

INSTANTIATE_TEST_SUITE_P(
    GetDevices,
    TestGetNumDevicesForDTy,
    ::testing::Values(DPCTLSyclDeviceType::DPCTL_ACCELERATOR,
                      DPCTLSyclDeviceType::DPCTL_ALL,
                      DPCTLSyclDeviceType::DPCTL_CPU,
                      DPCTLSyclDeviceType::DPCTL_GPU));

struct TestGetNumDevicesForBTy : public ::testing::TestWithParam<int>
{
    int param;
    // empty for DPCTL_ALL_BACKENDS
    std::optional<sycl::backend> sycl_bty;
    TestGetNumDevicesForBTy()
    {
        param = GetParam();
        if (param != DPCTLSyclBackendType::DPCTL_ALL_BACKENDS)
            sycl_bty = DPCTL_DPCTLBackendTypeToSyclBackend(
                DPCTLSyclBackendType(param));
    }
};

TEST_P(TestGetNumDevicesForBTy, ChkGetNumDevices)
{
    auto platforms = sycl::platform::get_platforms();
    size_t nDevices = 0;
    dpctl_default_selector mRanker;
    for (const auto &P : platforms) {
        if (!sycl_bty || (P.get_backend() == *sycl_bty)) {
            auto devices = P.get_devices();
            for (const sycl::device &d : devices) {
                if (mRanker(d) < 0)
                    continue;
                ++nDevices;
            }
        }
    }
    EXPECT_TRUE(nDevices == DPCTLDeviceMgr_GetNumDevices(param));
}

static const int backend_types[] = {
    DPCTLSyclBackendType::DPCTL_CUDA,
    DPCTLSyclBackendType::DPCTL_HIP,
    DPCTLSyclBackendType::DPCTL_ALL_BACKENDS,
    DPCTLSyclBackendType::DPCTL_LEVEL_ZERO,
    DPCTLSyclBackendType::DPCTL_OPENCL,
#ifdef __ADAPTIVECPP__
    DPCTLSyclBackendType::DPCTL_OPENMP,
#endif
};

INSTANTIATE_TEST_SUITE_P(GetDevices,
                         TestGetNumDevicesForBTy,
                         ::testing::ValuesIn(backend_types));

struct TestDPCTLDeviceVector : public ::testing::Test
{
};

TEST_F(TestDPCTLDeviceVector, ChkDPCTLDeviceVectorCreate)
{
    DPCTLDeviceVectorRef DVRef = nullptr;
    size_t nDevices = 0;
    EXPECT_NO_FATAL_FAILURE(DVRef = DPCTLDeviceVector_Create());
    ASSERT_TRUE(DVRef != nullptr);
    EXPECT_NO_FATAL_FAILURE(nDevices = DPCTLDeviceVector_Size(DVRef));
    EXPECT_TRUE(nDevices == 0);
    EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Delete(DVRef));
}

struct TestDPCTLGetDevicesOrdering : public ::testing::TestWithParam<int>
{
    DPCTLDeviceVectorRef DV = nullptr;
    size_t nDevices = 0;
    int device_type_mask;

    TestDPCTLGetDevicesOrdering()
    {
        device_type_mask = (GetParam() & DPCTLSyclDeviceType::DPCTL_ALL) |
                           DPCTLSyclBackendType::DPCTL_ALL_BACKENDS;
        EXPECT_NO_FATAL_FAILURE(
            DV = DPCTLDeviceMgr_GetDevices(device_type_mask));
        EXPECT_TRUE(DV != nullptr);
        EXPECT_NO_FATAL_FAILURE(nDevices = DPCTLDeviceVector_Size(DV));
    }

    void SetUp()
    {
        if (!nDevices) {
            GTEST_SKIP_("Skipping as no devices returned for identifier");
        }
    }

    ~TestDPCTLGetDevicesOrdering()
    {
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Clear(DV));
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Delete(DV));
    }
};

TEST_P(TestDPCTLGetDevicesOrdering, ChkConsistencyWithFilterSelector)
{
    for (auto i = 0ul; i < nDevices; ++i) {
        DPCTLSyclDeviceType Dty;
        std::string fs_device_type, fs;
        DPCTLSyclDeviceRef DRef = nullptr, D0Ref = nullptr;
        DPCTLSyclDeviceSelectorRef DSRef = nullptr;
        int j = -1;
        EXPECT_NO_FATAL_FAILURE(DRef = DPCTLDeviceVector_GetAt(DV, i));
        EXPECT_NO_FATAL_FAILURE(Dty = DPCTLDevice_GetDeviceType(DRef));
        EXPECT_NO_FATAL_FAILURE(
            fs_device_type = DPCTL_DeviceTypeToStr(
                DPCTL_DPCTLDeviceTypeToSyclDeviceType(Dty)));
        EXPECT_NO_FATAL_FAILURE(fs = fs_device_type + ":" + std::to_string(i));
        EXPECT_NO_FATAL_FAILURE(DSRef = DPCTLFilterSelector_Create(fs.c_str()));
        EXPECT_NO_FATAL_FAILURE(D0Ref = DPCTLDevice_CreateFromSelector(DSRef));
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceSelector_Delete(DSRef));
        EXPECT_TRUE(DPCTLDevice_AreEq(DRef, D0Ref));
        EXPECT_NO_FATAL_FAILURE(
            j = DPCTLDeviceMgr_GetPositionInDevices(DRef, device_type_mask));
        EXPECT_TRUE(j >= 0);
        EXPECT_TRUE(i == static_cast<decltype(i)>(j));
        EXPECT_NO_FATAL_FAILURE(DPCTLDevice_Delete(D0Ref));
        EXPECT_NO_FATAL_FAILURE(DPCTLDevice_Delete(DRef));
    }
}

INSTANTIATE_TEST_SUITE_P(
    GetDevices,
    TestDPCTLGetDevicesOrdering,
    ::testing::Values(DPCTLSyclDeviceType::DPCTL_ACCELERATOR,
                      DPCTLSyclDeviceType::DPCTL_GPU,
                      DPCTLSyclDeviceType::DPCTL_CPU));

struct TestDPCTLDeviceMgrNullReference : public ::testing::Test
{
    DPCTLSyclDeviceRef nullDRef = nullptr;
};

TEST_F(TestDPCTLDeviceMgrNullReference, ChkPrintDeviceInfo)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDeviceMgr_PrintDeviceInfo(nullDRef));
}

TEST_F(TestDPCTLDeviceMgrNullReference, ChkGetRelativeId)
{
    EXPECT_NO_FATAL_FAILURE(DPCTLDeviceMgr_GetRelativeId(nullDRef));
}

TEST_F(TestDPCTLDeviceMgrNullReference, ChkGetPositionInDevices)
{
    int mask = DPCTLSyclDeviceType::DPCTL_ALL |
               DPCTLSyclBackendType::DPCTL_ALL_BACKENDS;
    EXPECT_NO_FATAL_FAILURE(
        DPCTLDeviceMgr_GetPositionInDevices(nullDRef, mask));
}

struct TestDPCTLGetCompositeDevices : public ::testing::Test
{
    DPCTLDeviceVectorRef DV = nullptr;
    size_t nDevices = 0;

    TestDPCTLGetCompositeDevices()
    {
        EXPECT_NO_FATAL_FAILURE(DV = DPCTLDeviceMgr_GetCompositeDevices());
        EXPECT_TRUE(DV != nullptr);
        EXPECT_NO_FATAL_FAILURE(nDevices = DPCTLDeviceVector_Size(DV));
    }

    void SetUp()
    {
        if (!nDevices) {
            GTEST_SKIP_("Skipping as no composite devices available");
        }
    }

    ~TestDPCTLGetCompositeDevices()
    {
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Clear(DV));
        EXPECT_NO_FATAL_FAILURE(DPCTLDeviceVector_Delete(DV));
    }
};

TEST_F(TestDPCTLGetCompositeDevices, ChkGetAt)
{
    for (auto i = 0ul; i < nDevices; ++i) {
        DPCTLSyclDeviceRef DRef = nullptr;
        EXPECT_NO_FATAL_FAILURE(DRef = DPCTLDeviceVector_GetAt(DV, i));
        ASSERT_TRUE(DRef != nullptr);
    }
}

TEST_F(TestDPCTLGetCompositeDevices, ChkCompositeAspect)
{
    for (auto i = 0ul; i < nDevices; ++i) {
        DPCTLSyclDeviceRef DRef = nullptr;
        EXPECT_NO_FATAL_FAILURE(DRef = DPCTLDeviceVector_GetAt(DV, i));
        ASSERT_TRUE(DRef != nullptr);
        ASSERT_TRUE(
            DPCTLDevice_HasAspect(DRef, DPCTLSyclAspectType::is_composite));
    }
}
