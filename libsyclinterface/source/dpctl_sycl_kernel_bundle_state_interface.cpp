//===- dpctl_sycl_kernel_bundle_state_interface.cpp - Implements C API for
//     sycl::kernel_bundle states and sycl::kernel_id         -*-C++-*- ===//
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
/// This file implements the kernel_id functions and the kernel_bundle
/// functions for the input, object and executable bundle states declared in
/// dpctl_sycl_kernel_bundle_interface.h.
///
//===----------------------------------------------------------------------===//

#include "dpctl_sycl_kernel_bundle_interface.h"

#include "Config/dpctl_config.h"
#include "dpctl_error_handlers.h"
#include "dpctl_string_utils.hpp"
#include "dpctl_sycl_type_casters.hpp"
#include "dpctl_utils_helper.h"
#include <cstddef>
#include <functional>
#include <iterator>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sycl/sycl.hpp>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#ifndef __ADAPTIVECPP__

using namespace sycl;

namespace
{
static_assert(__SYCL_COMPILER_VERSION >= __SYCL_COMPILER_VERSION_REQUIRED,
              "The compiler does not meet minimum version requirement");

using namespace dpctl::syclinterface;

template <bundle_state S> struct bundle_ref;
template <> struct bundle_ref<bundle_state::input>
{
    using type = DPCTLSyclInputKernelBundleRef;
};
template <> struct bundle_ref<bundle_state::object>
{
    using type = DPCTLSyclObjectKernelBundleRef;
};
template <> struct bundle_ref<bundle_state::executable>
{
    using type = DPCTLSyclKernelBundleRef;
};
template <bundle_state S> using bundle_ref_t = typename bundle_ref<S>::type;

std::vector<device> unwrap_devices(DPCTLDeviceVectorRef DVRef)
{
    auto DV = unwrap<std::vector<DPCTLSyclDeviceRef>>(DVRef);
    std::vector<device> Devs;
    Devs.reserve(DV->size());
    for (auto DRef : *DV) {
        auto D = unwrap<device>(DRef);
        if (!D)
            throw std::invalid_argument("Device vector has a nullptr element");
        Devs.push_back(*D);
    }
    return Devs;
}

std::vector<kernel_id> unwrap_kernel_ids(DPCTLKernelIdVectorRef KIdVRef)
{
    auto KIdV = unwrap<std::vector<DPCTLSyclKernelIdRef>>(KIdVRef);
    std::vector<kernel_id> KIds;
    KIds.reserve(KIdV->size());
    for (auto KIdRef : *KIdV) {
        auto KId = unwrap<kernel_id>(KIdRef);
        if (!KId)
            throw std::invalid_argument(
                "Kernel id vector has a nullptr element");
        KIds.push_back(*KId);
    }
    return KIds;
}

__dpctl_give DPCTLDeviceVectorRef wrap_devices(const std::vector<device> &Devs)
{
    auto DV = std::make_unique<std::vector<DPCTLSyclDeviceRef>>();
    DV->reserve(Devs.size());
    for (const auto &D : Devs)
        DV->push_back(wrap<device>(new device(D)));
    return wrap<std::vector<DPCTLSyclDeviceRef>>(DV.release());
}

__dpctl_give DPCTLKernelIdVectorRef
wrap_kernel_ids(const std::vector<kernel_id> &KIds)
{
    auto KIdV = std::make_unique<std::vector<DPCTLSyclKernelIdRef>>();
    KIdV->reserve(KIds.size());
    for (const auto &KId : KIds)
        KIdV->push_back(wrap<kernel_id>(new kernel_id(KId)));
    return wrap<std::vector<DPCTLSyclKernelIdRef>>(KIdV.release());
}

template <bundle_state S>
__dpctl_give bundle_ref_t<S> wrap_bundle(kernel_bundle<S> &&KB)
{
    return wrap<kernel_bundle<S>>(new kernel_bundle<S>(std::move(KB)));
}

template <bundle_state S>
__dpctl_give bundle_ref_t<S>
create_from_context_impl(DPCTLSyclContextRef CRef,
                         DPCTLDeviceVectorRef DVRef,
                         DPCTLKernelIdVectorRef KIdVRef,
                         const char *Fn)
{
    auto Ctx = unwrap<context>(CRef);
    if (!Ctx) {
        error_handler("Input CRef is nullptr", __FILE__, Fn, __LINE__);
        return nullptr;
    }
    try {
        auto Devs = DVRef ? unwrap_devices(DVRef) : Ctx->get_devices();
        if (KIdVRef)
            return wrap_bundle<S>(sycl::get_kernel_bundle<S>(
                *Ctx, Devs, unwrap_kernel_ids(KIdVRef)));
        return wrap_bundle<S>(sycl::get_kernel_bundle<S>(*Ctx, Devs));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

template <bundle_state S>
bool can_create_from_context_impl(DPCTLSyclContextRef CRef,
                                  DPCTLDeviceVectorRef DVRef,
                                  DPCTLKernelIdVectorRef KIdVRef,
                                  const char *Fn)
{
    auto Ctx = unwrap<context>(CRef);
    if (!Ctx) {
        error_handler("Input CRef is nullptr", __FILE__, Fn, __LINE__);
        return false;
    }
    try {
        auto Devs = DVRef ? unwrap_devices(DVRef) : Ctx->get_devices();
        if (KIdVRef)
            return sycl::has_kernel_bundle<S>(*Ctx, Devs,
                                              unwrap_kernel_ids(KIdVRef));
        return sycl::has_kernel_bundle<S>(*Ctx, Devs);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return false;
    }
}

template <bundle_state S>
const kernel_bundle<S> *get_bundle_impl(bundle_ref_t<S> KBRef, const char *Fn)
{
    auto KB = unwrap<kernel_bundle<S>>(KBRef);
    if (!KB)
        error_handler("Input KBRef is nullptr", __FILE__, Fn, __LINE__);
    return KB;
}

template <bundle_state S>
__dpctl_give bundle_ref_t<S> copy_bundle_impl(bundle_ref_t<S> KBRef,
                                              const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return nullptr;
    try {
        return wrap<kernel_bundle<S>>(new kernel_bundle<S>(*KB));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

template <bundle_state S>
__dpctl_give DPCTLSyclContextRef get_context_impl(bundle_ref_t<S> KBRef,
                                                  const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return nullptr;
    try {
        return wrap<context>(new context(KB->get_context()));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

template <bundle_state S>
__dpctl_give DPCTLDeviceVectorRef get_devices_impl(bundle_ref_t<S> KBRef,
                                                   const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return nullptr;
    try {
        return wrap_devices(KB->get_devices());
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

template <bundle_state S>
DPCTLSyclBackendType get_backend_impl(bundle_ref_t<S> KBRef, const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return DPCTL_UNKNOWN_BACKEND;
    try {
        return DPCTL_SyclBackendToDPCTLBackendType(KB->get_backend());
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return DPCTL_UNKNOWN_BACKEND;
    }
}

template <bundle_state S>
bool is_empty_impl(bundle_ref_t<S> KBRef, const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    return KB ? KB->empty() : false;
}

template <bundle_state S>
__dpctl_give DPCTLKernelIdVectorRef get_kernel_ids_impl(bundle_ref_t<S> KBRef,
                                                        const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return nullptr;
    try {
        return wrap_kernel_ids(KB->get_kernel_ids());
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

template <bundle_state S>
bool has_kernel_id_impl(bundle_ref_t<S> KBRef,
                        DPCTLSyclKernelIdRef KIdRef,
                        DPCTLSyclDeviceRef DRef,
                        const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return false;
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!KId) {
        error_handler("Input KIdRef is nullptr", __FILE__, Fn, __LINE__);
        return false;
    }
    try {
        if (auto D = unwrap<device>(DRef))
            return KB->has_kernel(*KId, *D);
        return KB->has_kernel(*KId);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return false;
    }
}

template <bundle_state S>
bool contains_specialization_constants_impl(bundle_ref_t<S> KBRef,
                                            const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    return KB ? KB->contains_specialization_constants() : false;
}

template <bundle_state S>
bool native_specialization_constant_impl(bundle_ref_t<S> KBRef, const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    return KB ? KB->native_specialization_constant() : false;
}

template <bundle_state S>
size_t get_num_device_images_impl(bundle_ref_t<S> KBRef, const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return 0;
    return static_cast<size_t>(std::distance(KB->begin(), KB->end()));
}

template <bundle_state S>
bool device_image_has_kernel_impl(bundle_ref_t<S> KBRef,
                                  size_t Index,
                                  DPCTLSyclKernelIdRef KIdRef,
                                  DPCTLSyclDeviceRef DRef,
                                  const char *Fn)
{
    auto KB = get_bundle_impl<S>(KBRef, Fn);
    if (!KB)
        return false;
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!KId) {
        error_handler("Input KIdRef is nullptr", __FILE__, Fn, __LINE__);
        return false;
    }
    auto NumImages = static_cast<size_t>(std::distance(KB->begin(), KB->end()));
    if (Index >= NumImages) {
        error_handler("Device image index " + std::to_string(Index) +
                          " is out of range for a kernel bundle with " +
                          std::to_string(NumImages) + " device images",
                      __FILE__, Fn, __LINE__);
        return false;
    }
    try {
        auto It = KB->begin();
        std::advance(It, Index);
        if (auto D = unwrap<device>(DRef))
            return It->has_kernel(*KId, *D);
        return It->has_kernel(*KId);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return false;
    }
}

template <bundle_state S>
std::vector<kernel_bundle<S>> unwrap_bundles(size_t NumKBRefs,
                                             const bundle_ref_t<S> *KBRefs)
{
    if (NumKBRefs == 0 || !KBRefs)
        throw std::invalid_argument("No kernel bundles were given");
    std::vector<kernel_bundle<S>> Bundles;
    Bundles.reserve(NumKBRefs);
    for (size_t i = 0; i < NumKBRefs; ++i) {
        auto KB = unwrap<kernel_bundle<S>>(KBRefs[i]);
        if (!KB)
            throw std::invalid_argument(
                "Kernel bundle array has a nullptr element");
        Bundles.push_back(*KB);
    }
    return Bundles;
}

template <bundle_state S>
__dpctl_give bundle_ref_t<S> join_bundles_impl(size_t NumKBRefs,
                                               const bundle_ref_t<S> *KBRefs,
                                               const char *Fn)
{
    try {
        return wrap_bundle<S>(sycl::join(unwrap_bundles<S>(NumKBRefs, KBRefs)));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

struct device_image_view
{
    std::function<bool(const kernel_id &, const device *)> has_kernel;
};

template <bundle_state S>
__dpctl_give bundle_ref_t<S>
create_with_selector_impl(DPCTLSyclContextRef CRef,
                          DPCTLDeviceVectorRef DVRef,
                          DPCTLDeviceImageSelectorFn Selector,
                          void *UserData,
                          const char *Fn)
{
    auto Ctx = unwrap<context>(CRef);
    if (!Ctx) {
        error_handler("Input CRef is nullptr", __FILE__, Fn, __LINE__);
        return nullptr;
    }
    if (!Selector) {
        error_handler("Input Selector is nullptr", __FILE__, Fn, __LINE__);
        return nullptr;
    }
    try {
        auto Devs = DVRef ? unwrap_devices(DVRef) : Ctx->get_devices();
        auto Sel = [Selector, UserData](const device_image<S> &Img) {
            device_image_view View{
                [&Img](const kernel_id &KId, const device *D) {
                    return D ? Img.has_kernel(KId, *D) : Img.has_kernel(KId);
                }};
            return Selector(reinterpret_cast<DPCTLSyclDeviceImageRef>(&View),
                            UserData);
        };
        return wrap_bundle<S>(sycl::get_kernel_bundle<S>(*Ctx, Devs, Sel));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, Fn, __LINE__);
        return nullptr;
    }
}

// Kernel ids registered by each library loaded with DPCTLKernelId_LoadLibrary
struct loaded_kernel_libraries
{
    std::mutex Mutex;
    std::unordered_map<void *, std::vector<kernel_id>> KernelIds;
};

loaded_kernel_libraries &get_loaded_kernel_libraries()
{
    // never destroyed, as the libraries are never unloaded
    static auto *Libs = new loaded_kernel_libraries;
    return *Libs;
}

#ifdef _WIN32
std::wstring utf8_to_wide(const char *Str)
{
    int N =
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, Str, -1, nullptr, 0);
    if (N <= 0)
        return std::wstring{};
    std::wstring W(static_cast<size_t>(N), L'\0');
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, Str, -1, W.data(),
                            N) <= 0)
        return std::wstring{};
    W.resize(static_cast<size_t>(N) - 1);
    return W;
}
#endif

void *open_library(const char *Path, std::string &Error)
{
#ifdef _WIN32
    std::wstring WPath = utf8_to_wide(Path);
    if (WPath.empty()) {
        Error = "the path is not valid UTF-8";
        return nullptr;
    }
    // a bare name is looked up in the default directories, as ctypes does,
    // then on PATH, as LoadLibrary does
    if (WPath.find_first_of(L"\\/:") == std::wstring::npos) {
        void *Handle = LoadLibraryExW(WPath.c_str(), nullptr,
                                      LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        if (!Handle)
            Handle = LoadLibraryExW(WPath.c_str(), nullptr, 0);
        if (!Handle)
            Error = "LoadLibraryExW failed with error code " +
                    std::to_string(GetLastError());
        return Handle;
    }
    // the search flags require an absolute path with backslashes
    DWORD N = GetFullPathNameW(WPath.c_str(), 0, nullptr, nullptr);
    if (N == 0) {
        Error = "GetFullPathNameW failed with error code " +
                std::to_string(GetLastError());
        return nullptr;
    }
    std::wstring FullPath(N, L'\0');
    N = GetFullPathNameW(WPath.c_str(), N, FullPath.data(), nullptr);
    if (N == 0 || N >= FullPath.size()) {
        Error = "GetFullPathNameW failed with error code " +
                std::to_string(GetLastError());
        return nullptr;
    }
    FullPath.resize(N);
    void *Handle = LoadLibraryExW(FullPath.c_str(), nullptr,
                                  LOAD_LIBRARY_SEARCH_DEFAULT_DIRS |
                                      LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR);
    if (!Handle)
        Error = "LoadLibraryExW failed with error code " +
                std::to_string(GetLastError());
#else
    void *Handle = dlopen(Path, RTLD_NOW | RTLD_LOCAL);
    if (!Handle) {
        const char *Msg = dlerror();
        Error = Msg ? Msg : "dlopen failed";
    }
#endif
    return Handle;
}

} // end of anonymous namespace

#undef EL
#undef EL_SYCL_TYPE
#define EL KernelId
#define EL_SYCL_TYPE sycl::kernel_id
#include "dpctl_vector_templ.cpp"
#undef EL
#undef EL_SYCL_TYPE

__dpctl_give const char *
DPCTLKernelId_GetName(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!KId) {
        error_handler("Input KIdRef is nullptr", __FILE__, __func__, __LINE__);
        return nullptr;
    }
    return dpctl::helper::cstring_from_string(KId->get_name());
}

bool DPCTLKernelId_AreEq(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef1,
                         __dpctl_keep const DPCTLSyclKernelIdRef KIdRef2)
{
    auto KId1 = unwrap<kernel_id>(KIdRef1);
    auto KId2 = unwrap<kernel_id>(KIdRef2);
    if (!(KId1 && KId2)) {
        error_handler("At least one of the inputs is nullptr", __FILE__,
                      __func__, __LINE__);
        return false;
    }
    return *KId1 == *KId2;
}

size_t DPCTLKernelId_Hash(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!KId) {
        error_handler("Input KIdRef is nullptr", __FILE__, __func__, __LINE__);
        return 0;
    }
    std::hash<kernel_id> hash_fn;
    return hash_fn(*KId);
}

__dpctl_give DPCTLSyclKernelIdRef
DPCTLKernelId_Copy(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!KId) {
        error_handler("Cannot copy DPCTLSyclKernelIdRef as input is a nullptr",
                      __FILE__, __func__, __LINE__);
        return nullptr;
    }
    try {
        return wrap<kernel_id>(new kernel_id(*KId));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

void DPCTLKernelId_Delete(__dpctl_take DPCTLSyclKernelIdRef KIdRef)
{
    delete unwrap<kernel_id>(KIdRef);
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelId_GetAll(void)
{
    try {
        return wrap_kernel_ids(sycl::get_kernel_ids());
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

__dpctl_give DPCTLKernelIdVectorRef
DPCTLKernelId_LoadLibrary(__dpctl_keep const char *Path)
{
    if (!Path) {
        error_handler("Input Path is nullptr", __FILE__, __func__, __LINE__);
        return nullptr;
    }
    auto &Libs = get_loaded_kernel_libraries();
    try {
        std::lock_guard<std::mutex> Lock(Libs.Mutex);
        auto Before = sycl::get_kernel_ids();
        std::string Error;
        void *Handle = open_library(Path, Error);
        if (!Handle) {
            error_handler("Could not load " + std::string(Path) + ": " + Error,
                          __FILE__, __func__, __LINE__);
            return nullptr;
        }
        auto It = Libs.KernelIds.find(Handle);
        if (It == Libs.KernelIds.end()) {
            std::unordered_set<kernel_id> Known(Before.begin(), Before.end());
            std::vector<kernel_id> New;
            for (const auto &KId : sycl::get_kernel_ids()) {
                if (Known.count(KId) == 0)
                    New.push_back(KId);
            }
            It = Libs.KernelIds.emplace(Handle, std::move(New)).first;
        }
        return wrap_kernel_ids(It->second);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

bool DPCTLKernelId_IsCompatible(__dpctl_keep const DPCTLKernelIdVectorRef
                                    KIdVRef,
                                __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    auto D = unwrap<device>(DRef);
    if (!(KIdVRef && D)) {
        error_handler("At least one of the inputs is nullptr", __FILE__,
                      __func__, __LINE__);
        return false;
    }
    try {
        return sycl::is_compatible(unwrap_kernel_ids(KIdVRef), *D);
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return false;
    }
}

__dpctl_give DPCTLSyclKernelBundleRef DPCTLKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    return create_from_context_impl<bundle_state::executable>(
        CRef, DVRef, KIdVRef, __func__);
}

bool DPCTLKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    return can_create_from_context_impl<bundle_state::executable>(
        CRef, DVRef, KIdVRef, __func__);
}

__dpctl_give DPCTLSyclContextRef
DPCTLKernelBundle_GetContext(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return get_context_impl<bundle_state::executable>(KBRef, __func__);
}

__dpctl_give DPCTLDeviceVectorRef
DPCTLKernelBundle_GetDevices(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return get_devices_impl<bundle_state::executable>(KBRef, __func__);
}

DPCTLSyclBackendType
DPCTLKernelBundle_GetBackend(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return get_backend_impl<bundle_state::executable>(KBRef, __func__);
}

bool DPCTLKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return is_empty_impl<bundle_state::executable>(KBRef, __func__);
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return get_kernel_ids_impl<bundle_state::executable>(KBRef, __func__);
}

bool DPCTLKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return has_kernel_id_impl<bundle_state::executable>(KBRef, KIdRef, DRef,
                                                        __func__);
}

bool DPCTLKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return contains_specialization_constants_impl<bundle_state::executable>(
        KBRef, __func__);
}

bool DPCTLKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return native_specialization_constant_impl<bundle_state::executable>(
        KBRef, __func__);
}

size_t DPCTLKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    return get_num_device_images_impl<bundle_state::executable>(KBRef,
                                                                __func__);
}

bool DPCTLKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return device_image_has_kernel_impl<bundle_state::executable>(
        KBRef, Index, KIdRef, DRef, __func__);
}

__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_Join(size_t NumKBRefs,
                       __dpctl_keep const DPCTLSyclKernelBundleRef *KBRefs)
{
    return join_bundles_impl<bundle_state::executable>(NumKBRefs, KBRefs,
                                                       __func__);
}

__dpctl_give DPCTLSyclKernelRef DPCTLKernelBundle_GetKernelById(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    auto KB = get_bundle_impl<bundle_state::executable>(KBRef, __func__);
    if (!KB)
        return nullptr;
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!KId) {
        error_handler("Input KIdRef is nullptr", __FILE__, __func__, __LINE__);
        return nullptr;
    }
    try {
        return wrap<kernel>(new kernel(KB->get_kernel(*KId)));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

__dpctl_give DPCTLSyclInputKernelBundleRef
DPCTLInputKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    return create_from_context_impl<bundle_state::input>(CRef, DVRef, KIdVRef,
                                                         __func__);
}

bool DPCTLInputKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    return can_create_from_context_impl<bundle_state::input>(CRef, DVRef,
                                                             KIdVRef, __func__);
}

__dpctl_give DPCTLSyclInputKernelBundleRef DPCTLInputKernelBundle_Copy(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return copy_bundle_impl<bundle_state::input>(KBRef, __func__);
}

void DPCTLInputKernelBundle_Delete(
    __dpctl_take DPCTLSyclInputKernelBundleRef KBRef)
{
    delete unwrap<kernel_bundle<bundle_state::input>>(KBRef);
}

__dpctl_give DPCTLSyclContextRef DPCTLInputKernelBundle_GetContext(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return get_context_impl<bundle_state::input>(KBRef, __func__);
}

__dpctl_give DPCTLDeviceVectorRef DPCTLInputKernelBundle_GetDevices(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return get_devices_impl<bundle_state::input>(KBRef, __func__);
}

DPCTLSyclBackendType DPCTLInputKernelBundle_GetBackend(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return get_backend_impl<bundle_state::input>(KBRef, __func__);
}

bool DPCTLInputKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return is_empty_impl<bundle_state::input>(KBRef, __func__);
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLInputKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return get_kernel_ids_impl<bundle_state::input>(KBRef, __func__);
}

bool DPCTLInputKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return has_kernel_id_impl<bundle_state::input>(KBRef, KIdRef, DRef,
                                                   __func__);
}

bool DPCTLInputKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return contains_specialization_constants_impl<bundle_state::input>(
        KBRef, __func__);
}

bool DPCTLInputKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return native_specialization_constant_impl<bundle_state::input>(KBRef,
                                                                    __func__);
}

size_t DPCTLInputKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    return get_num_device_images_impl<bundle_state::input>(KBRef, __func__);
}

bool DPCTLInputKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return device_image_has_kernel_impl<bundle_state::input>(
        KBRef, Index, KIdRef, DRef, __func__);
}

__dpctl_give DPCTLSyclInputKernelBundleRef DPCTLInputKernelBundle_Join(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclInputKernelBundleRef *KBRefs)
{
    return join_bundles_impl<bundle_state::input>(NumKBRefs, KBRefs, __func__);
}

__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLInputKernelBundle_Compile(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef)
{
    auto KB = get_bundle_impl<bundle_state::input>(KBRef, __func__);
    if (!KB)
        return nullptr;
    try {
        if (DVRef)
            return wrap_bundle<bundle_state::object>(
                sycl::compile(*KB, unwrap_devices(DVRef)));
        return wrap_bundle<bundle_state::object>(sycl::compile(*KB));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

__dpctl_give DPCTLSyclKernelBundleRef DPCTLInputKernelBundle_Build(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef)
{
    auto KB = get_bundle_impl<bundle_state::input>(KBRef, __func__);
    if (!KB)
        return nullptr;
    try {
        if (DVRef)
            return wrap_bundle<bundle_state::executable>(
                sycl::build(*KB, unwrap_devices(DVRef)));
        return wrap_bundle<bundle_state::executable>(sycl::build(*KB));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

__dpctl_give DPCTLSyclObjectKernelBundleRef
DPCTLObjectKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    return create_from_context_impl<bundle_state::object>(CRef, DVRef, KIdVRef,
                                                          __func__);
}

bool DPCTLObjectKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    return can_create_from_context_impl<bundle_state::object>(
        CRef, DVRef, KIdVRef, __func__);
}

__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLObjectKernelBundle_Copy(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return copy_bundle_impl<bundle_state::object>(KBRef, __func__);
}

void DPCTLObjectKernelBundle_Delete(
    __dpctl_take DPCTLSyclObjectKernelBundleRef KBRef)
{
    delete unwrap<kernel_bundle<bundle_state::object>>(KBRef);
}

__dpctl_give DPCTLSyclContextRef DPCTLObjectKernelBundle_GetContext(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return get_context_impl<bundle_state::object>(KBRef, __func__);
}

__dpctl_give DPCTLDeviceVectorRef DPCTLObjectKernelBundle_GetDevices(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return get_devices_impl<bundle_state::object>(KBRef, __func__);
}

DPCTLSyclBackendType DPCTLObjectKernelBundle_GetBackend(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return get_backend_impl<bundle_state::object>(KBRef, __func__);
}

bool DPCTLObjectKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return is_empty_impl<bundle_state::object>(KBRef, __func__);
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLObjectKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return get_kernel_ids_impl<bundle_state::object>(KBRef, __func__);
}

bool DPCTLObjectKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return has_kernel_id_impl<bundle_state::object>(KBRef, KIdRef, DRef,
                                                    __func__);
}

bool DPCTLObjectKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return contains_specialization_constants_impl<bundle_state::object>(
        KBRef, __func__);
}

bool DPCTLObjectKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return native_specialization_constant_impl<bundle_state::object>(KBRef,
                                                                     __func__);
}

size_t DPCTLObjectKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    return get_num_device_images_impl<bundle_state::object>(KBRef, __func__);
}

bool DPCTLObjectKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    return device_image_has_kernel_impl<bundle_state::object>(
        KBRef, Index, KIdRef, DRef, __func__);
}

__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLObjectKernelBundle_Join(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef *KBRefs)
{
    return join_bundles_impl<bundle_state::object>(NumKBRefs, KBRefs, __func__);
}

__dpctl_give DPCTLSyclKernelBundleRef DPCTLObjectKernelBundle_Link(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef *KBRefs,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef)
{
    try {
        auto Bundles = unwrap_bundles<bundle_state::object>(NumKBRefs, KBRefs);
        if (DVRef)
            return wrap_bundle<bundle_state::executable>(
                sycl::link(Bundles, unwrap_devices(DVRef)));
        return wrap_bundle<bundle_state::executable>(sycl::link(Bundles));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return nullptr;
    }
}

bool DPCTLDeviceImage_HasKernel(__dpctl_keep const DPCTLSyclDeviceImageRef
                                    ImgRef,
                                __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
                                __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    auto View = reinterpret_cast<const device_image_view *>(ImgRef);
    auto KId = unwrap<kernel_id>(KIdRef);
    if (!(View && KId)) {
        error_handler("At least one of the inputs is nullptr", __FILE__,
                      __func__, __LINE__);
        return false;
    }
    try {
        return View->has_kernel(*KId, unwrap<device>(DRef));
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        return false;
    }
}

__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData)
{
    return create_with_selector_impl<bundle_state::executable>(
        CRef, DVRef, Selector, UserData, __func__);
}

__dpctl_give DPCTLSyclInputKernelBundleRef
DPCTLInputKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData)
{
    return create_with_selector_impl<bundle_state::input>(CRef, DVRef, Selector,
                                                          UserData, __func__);
}

__dpctl_give DPCTLSyclObjectKernelBundleRef
DPCTLObjectKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData)
{
    return create_with_selector_impl<bundle_state::object>(
        CRef, DVRef, Selector, UserData, __func__);
}

#else /* #ifndef __ADAPTIVECPP__ */

// AdaptiveCpp has no kernel_bundle or kernel_id

namespace
{
void report_unsupported(const char *Fn)
{
    error_handler("Kernel bundles are not supported in AdaptiveCpp", __FILE__,
                  Fn, __LINE__, error_level::error);
}
} // end of anonymous namespace

__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelIdVector_Create()
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLKernelIdVectorRef
DPCTLKernelIdVector_CreateFromArray(size_t n,
                                    __dpctl_keep DPCTLSyclKernelIdRef *elems)
{
    report_unsupported(__func__);
    return nullptr;
}

void DPCTLKernelIdVector_Delete(__dpctl_take DPCTLKernelIdVectorRef VRef) {}

void DPCTLKernelIdVector_Clear(__dpctl_keep DPCTLKernelIdVectorRef VRef) {}

size_t DPCTLKernelIdVector_Size(__dpctl_keep DPCTLKernelIdVectorRef VRef)
{
    report_unsupported(__func__);
    return 0;
}

__dpctl_give DPCTLSyclKernelIdRef
DPCTLKernelIdVector_GetAt(__dpctl_keep DPCTLKernelIdVectorRef VRef,
                          size_t index)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give const char *
DPCTLKernelId_GetName(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLKernelId_AreEq(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef1,
                         __dpctl_keep const DPCTLSyclKernelIdRef KIdRef2)
{
    report_unsupported(__func__);
    return false;
}

size_t DPCTLKernelId_Hash(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    report_unsupported(__func__);
    return 0;
}

__dpctl_give DPCTLSyclKernelIdRef
DPCTLKernelId_Copy(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    report_unsupported(__func__);
    return nullptr;
}

void DPCTLKernelId_Delete(__dpctl_take DPCTLSyclKernelIdRef KIdRef) {}

__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelId_GetAll(void)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLKernelIdVectorRef
DPCTLKernelId_LoadLibrary(__dpctl_keep const char *Path)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLKernelId_IsCompatible(__dpctl_keep const DPCTLKernelIdVectorRef
                                    KIdVRef,
                                __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclKernelBundleRef DPCTLKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclContextRef
DPCTLKernelBundle_GetContext(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLDeviceVectorRef
DPCTLKernelBundle_GetDevices(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

DPCTLSyclBackendType
DPCTLKernelBundle_GetBackend(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return DPCTL_UNKNOWN_BACKEND;
}

bool DPCTLKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

bool DPCTLKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

bool DPCTLKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

size_t DPCTLKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return 0;
}

bool DPCTLKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_Join(size_t NumKBRefs,
                       __dpctl_keep const DPCTLSyclKernelBundleRef *KBRefs)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclKernelRef DPCTLKernelBundle_GetKernelById(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclInputKernelBundleRef
DPCTLInputKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLInputKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclInputKernelBundleRef DPCTLInputKernelBundle_Copy(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

void DPCTLInputKernelBundle_Delete(
    __dpctl_take DPCTLSyclInputKernelBundleRef KBRef)
{
}

__dpctl_give DPCTLSyclContextRef DPCTLInputKernelBundle_GetContext(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLDeviceVectorRef DPCTLInputKernelBundle_GetDevices(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

DPCTLSyclBackendType DPCTLInputKernelBundle_GetBackend(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return DPCTL_UNKNOWN_BACKEND;
}

bool DPCTLInputKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLInputKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLInputKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

bool DPCTLInputKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

bool DPCTLInputKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

size_t DPCTLInputKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return 0;
}

bool DPCTLInputKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclInputKernelBundleRef DPCTLInputKernelBundle_Join(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclInputKernelBundleRef *KBRefs)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLInputKernelBundle_Compile(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclKernelBundleRef DPCTLInputKernelBundle_Build(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclObjectKernelBundleRef
DPCTLObjectKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLObjectKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLObjectKernelBundle_Copy(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

void DPCTLObjectKernelBundle_Delete(
    __dpctl_take DPCTLSyclObjectKernelBundleRef KBRef)
{
}

__dpctl_give DPCTLSyclContextRef DPCTLObjectKernelBundle_GetContext(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLDeviceVectorRef DPCTLObjectKernelBundle_GetDevices(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

DPCTLSyclBackendType DPCTLObjectKernelBundle_GetBackend(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return DPCTL_UNKNOWN_BACKEND;
}

bool DPCTLObjectKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLKernelIdVectorRef DPCTLObjectKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLObjectKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

bool DPCTLObjectKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

bool DPCTLObjectKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return false;
}

size_t DPCTLObjectKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef)
{
    report_unsupported(__func__);
    return 0;
}

bool DPCTLObjectKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLObjectKernelBundle_Join(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef *KBRefs)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclKernelBundleRef DPCTLObjectKernelBundle_Link(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef *KBRefs,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef)
{
    report_unsupported(__func__);
    return nullptr;
}

bool DPCTLDeviceImage_HasKernel(__dpctl_keep const DPCTLSyclDeviceImageRef
                                    ImgRef,
                                __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
                                __dpctl_keep const DPCTLSyclDeviceRef DRef)
{
    report_unsupported(__func__);
    return false;
}

__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclInputKernelBundleRef
DPCTLInputKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData)
{
    report_unsupported(__func__);
    return nullptr;
}

__dpctl_give DPCTLSyclObjectKernelBundleRef
DPCTLObjectKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData)
{
    report_unsupported(__func__);
    return nullptr;
}

#endif /* #ifndef __ADAPTIVECPP__ */
