//===--- dpctl_sycl_kernel_interface.cpp - Implements C API for sycl::kernel =//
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
/// This file implements the functions declared in
/// dpctl_sycl_kernel_interface.h.
///
//===----------------------------------------------------------------------===//

#include "dpctl_sycl_kernel_interface.h"
#include "Config/dpctl_config.h"
#include "dpctl_error_handlers.h"
#include "dpctl_string_utils.hpp"
#include "dpctl_sycl_type_casters.hpp"
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stddef.h>
#include <sycl/sycl.hpp> /* Sycl headers */
#include <vector>

using namespace sycl;

namespace
{
#ifndef __ADAPTIVECPP__
static_assert(__SYCL_COMPILER_VERSION >= __SYCL_COMPILER_VERSION_REQUIRED,
              "The compiler does not meet minimum version requirement");
#endif

using namespace dpctl::syclinterface;

std::vector<device> kernel_devices(const kernel &Kernel)
{
#ifndef __ADAPTIVECPP__
    return Kernel.get_kernel_bundle().get_devices();
#else
    return Kernel.get_context().get_devices();
#endif
}

template <typename Param, typename RetT>
RetT get_device_specific_info(DPCTLSyclKernelRef KRef,
                              DPCTLSyclDeviceRef DRef,
                              bool RequireDevice,
                              const char *Fn)
{
    if (!KRef) {
        error_handler("Input DPCTKSyclKernelRef is nullptr.", __FILE__, Fn,
                      __LINE__);
        return 0;
    }
    if (RequireDevice && !DRef) {
        error_handler("Input DPCTLSyclDeviceRef is nullptr.", __FILE__, Fn,
                      __LINE__);
        return 0;
    }
    auto sycl_kern = unwrap<kernel>(KRef);
    try {
        auto devs = kernel_devices(*sycl_kern);
        if (devs.empty()) {
            error_handler("Input DPCTKSyclKernelRef has no associated device.",
                          __FILE__, Fn, __LINE__);
            return 0;
        }
        if (!DRef)
            return static_cast<RetT>(sycl_kern->get_info<Param>(devs[0]));
        const device &Dev = *unwrap<device>(DRef);
        // the SYCL runtime does not check the device, and a device of another
        // backend can crash it
        if (std::find(devs.begin(), devs.end(), Dev) == devs.end()) {
            error_handler("The device is not a device of the kernel bundle of "
                          "the kernel.",
                          __FILE__, Fn, __LINE__);
            return 0;
        }
        return static_cast<RetT>(sycl_kern->get_info<Param>(Dev));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return 0;
    }
}
} // end of anonymous namespace

size_t DPCTLKernel_GetNumArgs(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    if (!KRef) {
        error_handler("Cannot get the number of arguments from "
                      "DPCTLSyclKernelRef as input is a nullptr.",
                      __FILE__, __func__, __LINE__);
        return -1;
    }

    auto sycl_kernel = unwrap<kernel>(KRef);
    try {
        auto num_args = sycl_kernel->get_info<info::kernel::num_args>();
        return static_cast<size_t>(num_args);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return -1;
    }
}

void DPCTLKernel_Delete(__dpctl_take DPCTLSyclKernelRef KRef)
{
    delete unwrap<kernel>(KRef);
}

__dpctl_give DPCTLSyclKernelRef
DPCTLKernel_Copy(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    auto Kernel = unwrap<kernel>(KRef);
    if (!Kernel) {
        error_handler("Cannot copy DPCTLSyclKernelRef as input is a nullptr",
                      __FILE__, __func__, __LINE__);
        return nullptr;
    }
    try {
        auto CopiedKernel = new kernel(*Kernel);
        return wrap<kernel>(CopiedKernel);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

__dpctl_give DPCTLDeviceVectorRef
DPCTLKernel_GetDevices(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    if (!KRef) {
        error_handler("Input DPCTKSyclKernelRef is nullptr.", __FILE__,
                      __func__, __LINE__);
        return nullptr;
    }
    try {
        auto devs = kernel_devices(*unwrap<kernel>(KRef));
        auto DV = std::make_unique<std::vector<DPCTLSyclDeviceRef>>();
        DV->reserve(devs.size());
        for (const auto &D : devs)
            DV->push_back(wrap<device>(new device(D)));
        return wrap<std::vector<DPCTLSyclDeviceRef>>(DV.release());
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

size_t DPCTLKernel_GetWorkGroupSize(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::work_group_size, size_t>(KRef, nullptr,
                                                               false, __func__);
}

size_t DPCTLKernel_GetWorkGroupSizeForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::work_group_size, size_t>(KRef, DRef, true,
                                                               __func__);
}

size_t DPCTLKernel_GetPreferredWorkGroupSizeMultiple(
    __dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::preferred_work_group_size_multiple,
        size_t>(KRef, nullptr, false, __func__);
}

size_t DPCTLKernel_GetPreferredWorkGroupSizeMultipleForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::preferred_work_group_size_multiple,
        size_t>(KRef, DRef, true, __func__);
}

size_t DPCTLKernel_GetPrivateMemSize(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::private_mem_size, size_t>(
        KRef, nullptr, false, __func__);
}

size_t DPCTLKernel_GetPrivateMemSizeForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::private_mem_size, size_t>(KRef, DRef,
                                                                true, __func__);
}

uint32_t
DPCTLKernel_GetMaxNumSubGroups(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::max_num_sub_groups, uint32_t>(
        KRef, nullptr, false, __func__);
}

uint32_t DPCTLKernel_GetMaxNumSubGroupsForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::max_num_sub_groups, uint32_t>(
        KRef, DRef, true, __func__);
}

uint32_t
DPCTLKernel_GetMaxSubGroupSize(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::max_sub_group_size, uint32_t>(
        KRef, nullptr, false, __func__);
}

uint32_t DPCTLKernel_GetMaxSubGroupSizeForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::max_sub_group_size, uint32_t>(
        KRef, DRef, true, __func__);
}

uint32_t
DPCTLKernel_GetCompileNumSubGroups(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::compile_num_sub_groups, uint32_t>(
        KRef, nullptr, false, __func__);
}

uint32_t DPCTLKernel_GetCompileNumSubGroupsForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::compile_num_sub_groups, uint32_t>(
        KRef, DRef, true, __func__);
}

uint32_t
DPCTLKernel_GetCompileSubGroupSize(__dpctl_keep const DPCTLSyclKernelRef KRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::compile_sub_group_size, uint32_t>(
        KRef, nullptr, false, __func__);
}

uint32_t DPCTLKernel_GetCompileSubGroupSizeForDevice(
    __dpctl_keep const DPCTLSyclKernelRef KRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return get_device_specific_info<
        info::kernel_device_specific::compile_sub_group_size, uint32_t>(
        KRef, DRef, true, __func__);
}
