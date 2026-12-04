//===- dpctl_sycl_kernel_bundle_interface.h - C API for
//     sycl::kernel_bundle and sycl::kernel_id                  -*-C++-*- ===//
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
/// This header declares a C API for SYCL kernel bundles in all bundle states
/// and for kernel ids.
///
//===----------------------------------------------------------------------===//

#pragma once

#include "Support/DllExport.h"
#include "Support/ExternC.h"
#include "Support/MemOwnershipAttrs.h"
#include "dpctl_data_types.h"
#include "dpctl_sycl_device_manager.h"
#include "dpctl_sycl_enum_types.h"
#include "dpctl_sycl_types.h"
#include "dpctl_vector.h"

DPCTL_C_EXTERN_C_BEGIN

typedef struct DPCTLSpecConstTy
{
    uint32_t id;
    size_t size;
    const void *value;
} DPCTLSpecConst;

/**
 * @defgroup KernelBundleInterface Kernel_bundle class C wrapper
 */

/*!
 * @brief Create a Sycl kernel_bundle from an OpenCL SPIR-V binary file.
 *
 * Uses SYCL2020 interoperability layer to create sycl::kernel_bundle object
 * in executable state for OpenCL and Level-Zero backends from SPIR-V binary.
 *
 * @param    Ctx            An opaque pointer to a sycl::context
 * @param    Dev            An opaque pointer to a sycl::device
 * @param    IL             SPIR-V binary
 * @param    Length         The size of the IL binary in bytes.
 * @param    CompileOpts    Optional compiler flags used when compiling the
 *                          SPIR-V binary, or NULL for none.
 * @param    NumSpecConsts  The number of specialization constants.
 * @param    SpecConsts     An array of specialization constants, or NULL if
 *                          NumSpecConsts is 0.
 * @return   A new SyclKernelBundleRef pointer if the kernel_bundle creation
 * succeeded, else returns NULL.
 *
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef DPCTLKernelBundle_CreateFromSpirv(
    __dpctl_keep const DPCTLSyclContextRef Ctx,
    __dpctl_keep const DPCTLSyclDeviceRef Dev,
    __dpctl_keep const void *IL,
    size_t Length,
    const char *CompileOpts,
    size_t NumSpecConsts,
    __dpctl_keep const DPCTLSpecConst *SpecConsts);

/*!
 * @brief Create a Sycl kernel bundle from an OpenCL kernel source string.
 *
 * @param    Ctx            An opaque pointer to a sycl::context
 * @param    Dev            An opaque pointer to a sycl::device
 * @param    Source         OpenCL source string
 * @param    CompileOpts    Extra compiler flags (refer Sycl spec.), or NULL
 *                          for none
 * @return   A new SyclKernelBundleRef pointer if the kernel bundle creation
 * succeeded, else returns NULL.
 *
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef DPCTLKernelBundle_CreateFromOCLSource(
    __dpctl_keep const DPCTLSyclContextRef Ctx,
    __dpctl_keep const DPCTLSyclDeviceRef Dev,
    __dpctl_keep const char *Source,
    __dpctl_keep const char *CompileOpts);

/*!
 * @brief Returns the SyclKernel with given name from the kernel bundle, if
 * not found then return NULL.
 *
 * @param    KBRef          Opaque pointer to a sycl::kernel_bundle
 * @param    KernelName     Name of kernel
 * @return   A SyclKernel reference if the kernel exists, else NULL
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelRef
DPCTLKernelBundle_GetKernel(__dpctl_keep DPCTLSyclKernelBundleRef KBRef,
                            __dpctl_keep const char *KernelName);

/*!
 * @brief Return True if a SyclKernel with given name exists in the kernel
 * bundle, if not found then returns False.
 *
 * @param    KBRef          Opaque pointer to a sycl::kernel_bundle
 * @param    KernelName     Name of kernel
 * @return   True if the kernel exists, else False
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_HasKernel(__dpctl_keep DPCTLSyclKernelBundleRef KBRef,
                                 __dpctl_keep const char *KernelName);

/*!
 * @brief Frees the DPCTLSyclKernelBundleRef pointer.
 *
 * @param   KBRef           Opaque pointer to a sycl::kernel_bundle
 * @ingroup KernelBundleInterface
 */
DPCTL_API
void DPCTLKernelBundle_Delete(__dpctl_take DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns a copy of the DPCTLSyclKernelBundleRef object.
 *
 * @param    KBRef           DPCTLSyclKernelBundleRef object to be copied.
 * @return   A new DPCTLSyclKernelBundleRef created by copying the passed in
 * DPCTLSyclKernelBundleRef object.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_Copy(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

typedef struct DPCTLBuildOptionList *DPCTLBuildOptionListRef;
typedef struct DPCTLKernelNameList *DPCTLKernelNameListRef;
typedef struct DPCTLVirtualHeaderList *DPCTLVirtualHeaderListRef;
typedef struct DPCTLKernelBuildLog *DPCTLKernelBuildLogRef;

/*!
 * @brief Create an empty list of build options.
 *
 * @return Opaque pointer to the build option file list.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLBuildOptionListRef DPCTLBuildOptionList_Create();

/*!
 * @brief Frees the DPCTLBuildOptionListRef pointer.
 *
 * @param   Ref           Opaque pointer to a list of build options
 * @ingroup KernelBundleInterface
 */
DPCTL_API void
DPCTLBuildOptionList_Delete(__dpctl_take DPCTLBuildOptionListRef Ref);

/*!
 * @brief Append a build option to the list of build options
 *
 * @param Ref Opaque pointer to the list of build options
 * @param Option Option to append
 */
DPCTL_API
void DPCTLBuildOptionList_Append(__dpctl_keep DPCTLBuildOptionListRef Ref,
                                 __dpctl_keep const char *Option);

/*!
 * @brief Create an empty list of kernel names to register.
 *
 * @return Opaque pointer to the list of kernel names to register.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLKernelNameListRef DPCTLKernelNameList_Create();

/*!
 * @brief Frees the DPCTLKernelNameListRef pointer.
 *
 * @param   Ref           Opaque pointer to a list of kernels to register
 * @ingroup KernelBundleInterface
 */
DPCTL_API void
DPCTLKernelNameList_Delete(__dpctl_take DPCTLKernelNameListRef Ref);

/*!
 * @brief Append a kernel name to register to the list of build options
 *
 * @param Ref Opaque pointer to the list of kernel names
 * @param Option Kernel name to append
 */
DPCTL_API
void DPCTLKernelNameList_Append(__dpctl_keep DPCTLKernelNameListRef Ref,
                                __dpctl_keep const char *Option);
/*!
 * @brief Create an empty list of virtual header files.
 *
 * @return Opaque pointer to the virtual header file list.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLVirtualHeaderListRef DPCTLVirtualHeaderList_Create();

/*!
 * @brief Frees the DPCTLVirtualHeaderListRef pointer.
 *
 * @param   Ref           Opaque pointer to a list of virtual headers
 * @ingroup KernelBundleInterface
 */
DPCTL_API void
DPCTLVirtualHeaderList_Delete(__dpctl_take DPCTLVirtualHeaderListRef Ref);

/*!
 * @brief Append a kernel name to register to the list of virtual header files
 *
 * @param Ref Opaque pointer to the list of header files
 * @param Name Name of the virtual header file
 * @param Content Content of the virtual header
 */
DPCTL_API
void DPCTLVirtualHeaderList_Append(__dpctl_keep DPCTLVirtualHeaderListRef Ref,
                                   __dpctl_keep const char *Name,
                                   __dpctl_keep const char *Content);

/*!
 * @brief Create an empty kernel build log.
 *
 * @return Opaque pointer to the kernel build log.
 * @ingroup KernelBundleInterface
 */
DPCTL_API __dpctl_give DPCTLKernelBuildLogRef DPCTLKernelBuildLog_Create();

/*!
 * @brief Frees the DPCTLKernelBuildLogRef pointer.
 *
 * @param   Ref           Opaque pointer to a kernel build log.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
void DPCTLKernelBuildLog_Delete(__dpctl_take DPCTLKernelBuildLogRef Ref);

/*!
 * @brief Get the content of the build log.
 *
 * @param Ref   Opaque pointer to the kernel build log.
 * @return      Content of the build log
 * @ingroup     KernelBundleInterface
 */
DPCTL_API const char *
DPCTLKernelBuildLog_Get(__dpctl_keep DPCTLKernelBuildLogRef);

/*!
 * @brief Same as DPCTLKernelBundle_CreateFromSpirv, and stores the error and
 * the build log in BuildLog if the SPIR-V binary could not be built.
 *
 * @param    Ctx            An opaque pointer to a sycl::context
 * @param    Dev            An opaque pointer to a sycl::device
 * @param    IL             SPIR-V binary
 * @param    Length         The size of the IL binary in bytes.
 * @param    CompileOpts    Optional compiler flags used when compiling the
 *                          SPIR-V binary, or NULL for none.
 * @param    NumSpecConsts  The number of specialization constants.
 * @param    SpecConsts     An array of specialization constants, or NULL if
 *                          NumSpecConsts is 0.
 * @param    BuildLog       Opaque pointer to a kernel build log, or NULL.
 * @return   A new SyclKernelBundleRef pointer if the kernel_bundle creation
 * succeeded, else returns NULL.
 *
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_CreateFromSpirvWithBuildLog(
    __dpctl_keep const DPCTLSyclContextRef Ctx,
    __dpctl_keep const DPCTLSyclDeviceRef Dev,
    __dpctl_keep const void *IL,
    size_t Length,
    const char *CompileOpts,
    size_t NumSpecConsts,
    __dpctl_keep const DPCTLSpecConst *SpecConsts,
    __dpctl_keep DPCTLKernelBuildLogRef BuildLog);

/*!
 * @brief Same as DPCTLKernelBundle_CreateFromOCLSource, and stores the error
 * and the build log in BuildLog if the source could not be built.
 *
 * @param    Ctx            An opaque pointer to a sycl::context
 * @param    Dev            An opaque pointer to a sycl::device
 * @param    Source         OpenCL source string
 * @param    CompileOpts    Extra compiler flags (refer Sycl spec.), or NULL
 *                          for none
 * @param    BuildLog       Opaque pointer to a kernel build log, or NULL.
 * @return   A new SyclKernelBundleRef pointer if the kernel bundle creation
 * succeeded, else returns NULL.
 *
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_CreateFromOCLSourceWithBuildLog(
    __dpctl_keep const DPCTLSyclContextRef Ctx,
    __dpctl_keep const DPCTLSyclDeviceRef Dev,
    __dpctl_keep const char *Source,
    __dpctl_keep const char *CompileOpts,
    __dpctl_keep DPCTLKernelBuildLogRef BuildLog);

/*!
 * @brief Return True if the DPCTLKernelBundle_CreateFromSYCLSource function is
 * available, else False.
 *
 * @ingroup KernelBundleInterface
 */

DPCTL_API
bool DPCTLKernelBundle_CreateFromSYCLSource_Available();

/*!
 * @brief Create a SYCL kernel bundle from an SYCL kernel source string.
 *
 * @param    Ctx            An opaque pointer to a sycl::context
 * @param    Dev            An opaque pointer to a sycl::device
 * @param    Source         SYCL source string
 * @param    Headers        List of virtual headers, or NULL for none
 * @param    Names          List of kernel names to register, or NULL for none
 * @param    BuildOptions   List of extra compiler flags (refer Sycl spec.),
 *                          or NULL for none
 * @param    BuildLog       Build log to write diagnostics to, or NULL to
 *                          discard the log
 * @return   A new SyclKernelBundleRef pointer if the program creation
 * succeeded, else returns NULL.
 *
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef DPCTLKernelBundle_CreateFromSYCLSource(
    __dpctl_keep const DPCTLSyclContextRef Ctx,
    __dpctl_keep const DPCTLSyclDeviceRef Dev,
    __dpctl_keep const char *Source,
    __dpctl_keep DPCTLVirtualHeaderListRef Headers,
    __dpctl_keep DPCTLKernelNameListRef Names,
    __dpctl_keep DPCTLBuildOptionListRef BuildOptions,
    __dpctl_keep DPCTLKernelBuildLogRef BuildLog);

/*!
 * @brief Returns the SyclKernel with given name from the program compiled from
 * SYCL source code, if not found then return NULL.
 *
 * @param    KBRef          Opaque pointer to a sycl::kernel_bundle
 * @param    KernelName     Name of kernel
 * @return   A SyclKernel reference if the kernel exists, else NULL
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelRef
DPCTLKernelBundle_GetSyclKernel(__dpctl_keep DPCTLSyclKernelBundleRef KBRef,
                                __dpctl_keep const char *KernelName);

/*!
 * @brief Return True if a SyclKernel with given name exists in the program
 * compiled from SYCL source code, if not found then returns False.
 *
 * @param    KBRef          Opaque pointer to a sycl::kernel_bundle
 * @param    KernelName     Name of kernel
 * @return   True if the kernel exists, else False
 * @ingroup KernelBundleInterface
 */

DPCTL_API
bool DPCTLKernelBundle_HasSyclKernel(__dpctl_keep DPCTLSyclKernelBundleRef
                                         KBRef,
                                     __dpctl_keep const char *KernelName);

/**
 * @defgroup KernelIdInterface Kernel_id class C wrapper
 */

DPCTL_DECLARE_VECTOR(KernelId)

/*!
 * @brief Returns the name of the kernel.
 *
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @return   A new C string with the kernel name, or NULL on failure.
 * @ingroup KernelIdInterface
 */
DPCTL_API
__dpctl_give const char *
DPCTLKernelId_GetName(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef);

/*!
 * @brief Checks if two kernel ids refer to the same kernel.
 *
 * @param    KIdRef1        First opaque pointer to a ``sycl::kernel_id``
 * @param    KIdRef2        Second opaque pointer to a ``sycl::kernel_id``
 * @return   True if the kernel ids are equal, else False.
 * @ingroup KernelIdInterface
 */
DPCTL_API
bool DPCTLKernelId_AreEq(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef1,
                         __dpctl_keep const DPCTLSyclKernelIdRef KIdRef2);

/*!
 * @brief Returns the hash of the ``sycl::kernel_id``.
 *
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @return   Hash value of the kernel id, 0 on failure.
 * @ingroup KernelIdInterface
 */
DPCTL_API
size_t DPCTLKernelId_Hash(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef);

/*!
 * @brief Returns a copy of the DPCTLSyclKernelIdRef.
 *
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @return   A new DPCTLSyclKernelIdRef, or NULL on failure.
 * @ingroup KernelIdInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelIdRef
DPCTLKernelId_Copy(__dpctl_keep const DPCTLSyclKernelIdRef KIdRef);

/*!
 * @brief Frees the DPCTLSyclKernelIdRef pointer.
 *
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @ingroup KernelIdInterface
 */
DPCTL_API
void DPCTLKernelId_Delete(__dpctl_take DPCTLSyclKernelIdRef KIdRef);

/*!
 * @brief Returns the ids of all kernels defined by the application.
 *
 * @return   A new DPCTLKernelIdVectorRef, or NULL on failure.
 * @ingroup KernelIdInterface
 */
DPCTL_API
__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelId_GetAll(void);

/*!
 * @brief Loads a shared library with SYCL device code and returns the ids of
 * the kernels it registered with the SYCL runtime.
 *
 * The ids are those of the kernels that appeared while the library was
 * loaded, so they include the kernels of SYCL libraries it loaded as
 * dependencies, which then return none when loaded themselves. The library is
 * never unloaded. Loading a library again returns the same kernel ids; a
 * library that was loaded by other means before returns none.
 *
 * @param    Path           Path of the shared library, UTF-8 encoded on
 *                          Windows
 * @return   A new DPCTLKernelIdVectorRef, or NULL if the library could not be
 * loaded.
 * @ingroup KernelIdInterface
 */
DPCTL_API
__dpctl_give DPCTLKernelIdVectorRef
DPCTLKernelId_LoadLibrary(__dpctl_keep const char *Path);

/*!
 * @brief Returns True if all given kernels are compatible with the device.
 *
 * @param    KIdVRef        Ids of the kernels
 * @param    DRef           Opaque pointer to a ``sycl::device``
 * @return   True if the kernels are compatible with the device, else False.
 * @ingroup KernelIdInterface
 */
DPCTL_API
bool DPCTLKernelId_IsCompatible(__dpctl_keep const DPCTLKernelIdVectorRef
                                    KIdVRef,
                                __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns a kernel bundle in ``executable`` state with the kernels of
 * the application compatible with the given context and devices.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    KIdVRef        Ids of the kernels to include, or NULL for all
 *                          kernels
 * @return   A new DPCTLSyclKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef DPCTLKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef);

/*!
 * @brief Returns True if DPCTLKernelBundle_CreateFromContext would succeed for
 * the same arguments.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    KIdVRef        Ids of the kernels to include, or NULL for all
 *                          kernels
 * @return   True if a kernel bundle can be created, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef);

/*!
 * @brief Returns the context associated with the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   A new DPCTLSyclContextRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclContextRef
DPCTLKernelBundle_GetContext(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns the devices associated with the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   A new DPCTLDeviceVectorRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLDeviceVectorRef
DPCTLKernelBundle_GetDevices(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns the backend of the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   A DPCTLSyclBackendType enum value, DPCTL_UNKNOWN_BACKEND on
 * failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
DPCTLSyclBackendType
DPCTLKernelBundle_GetBackend(__dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns True if the kernel bundle contains no device images.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   True if the kernel bundle is empty, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns the ids of all kernels in the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   A new DPCTLKernelIdVectorRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLKernelIdVectorRef DPCTLKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns True if the kernel bundle contains the kernel with the given
 * id, compatible with the given device if one is passed.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the kernel is in the kernel bundle, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns True if any device image in the kernel bundle uses
 * specialization constants.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   True if the kernel bundle uses specialization constants, else
 * False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns True if all specialization constants in the kernel bundle
 * are native to the backend.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   True if all specialization constants are native, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns the number of device images in the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   The number of device images, 0 on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
size_t DPCTLKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef);

/*!
 * @brief Returns True if the device image at the given position in the kernel
 * bundle contains the kernel with the given id, compatible with the given
 * device if one is passed.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @param    Index          Position of the device image in the kernel bundle
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the device image contains the kernel, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns a kernel bundle joining the device images of the given
 * kernel bundles.
 *
 * @param    NumKBRefs      Number of kernel bundles, must be positive
 * @param    KBRefs         Array of opaque pointers to
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @return   A new DPCTLSyclKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_Join(size_t NumKBRefs,
                       __dpctl_keep const DPCTLSyclKernelBundleRef *KBRefs);

/*!
 * @brief Returns the kernel with the given id from the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::executable>``
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @return   A new DPCTLSyclKernelRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelRef DPCTLKernelBundle_GetKernelById(
    __dpctl_keep const DPCTLSyclKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef);

/*!
 * @brief Returns a kernel bundle in ``input`` state with the kernels of the
 * application compatible with the given context and devices.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    KIdVRef        Ids of the kernels to include, or NULL for all
 *                          kernels
 * @return   A new DPCTLSyclInputKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclInputKernelBundleRef
DPCTLInputKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef);

/*!
 * @brief Returns True if DPCTLInputKernelBundle_CreateFromContext would succeed
 * for the same arguments.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    KIdVRef        Ids of the kernels to include, or NULL for all
 *                          kernels
 * @return   True if a kernel bundle can be created, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLInputKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef);

/*!
 * @brief Returns a copy of the DPCTLSyclInputKernelBundleRef.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   A new DPCTLSyclInputKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclInputKernelBundleRef DPCTLInputKernelBundle_Copy(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Frees the DPCTLSyclInputKernelBundleRef pointer.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @ingroup KernelBundleInterface
 */
DPCTL_API
void DPCTLInputKernelBundle_Delete(
    __dpctl_take DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns the context associated with the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   A new DPCTLSyclContextRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclContextRef DPCTLInputKernelBundle_GetContext(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns the devices associated with the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   A new DPCTLDeviceVectorRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLDeviceVectorRef DPCTLInputKernelBundle_GetDevices(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns the backend of the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   A DPCTLSyclBackendType enum value, DPCTL_UNKNOWN_BACKEND on
 * failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
DPCTLSyclBackendType DPCTLInputKernelBundle_GetBackend(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns True if the kernel bundle contains no device images.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   True if the kernel bundle is empty, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLInputKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns the ids of all kernels in the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   A new DPCTLKernelIdVectorRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLKernelIdVectorRef DPCTLInputKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns True if the kernel bundle contains the kernel with the given
 * id, compatible with the given device if one is passed.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the kernel is in the kernel bundle, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLInputKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns True if any device image in the kernel bundle uses
 * specialization constants.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   True if the kernel bundle uses specialization constants, else
 * False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLInputKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns True if all specialization constants in the kernel bundle
 * are native to the backend.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   True if all specialization constants are native, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLInputKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns the number of device images in the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   The number of device images, 0 on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
size_t DPCTLInputKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef);

/*!
 * @brief Returns True if the device image at the given position in the kernel
 * bundle contains the kernel with the given id, compatible with the given
 * device if one is passed.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @param    Index          Position of the device image in the kernel bundle
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the device image contains the kernel, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLInputKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns a kernel bundle joining the device images of the given
 * kernel bundles.
 *
 * @param    NumKBRefs      Number of kernel bundles, must be positive
 * @param    KBRefs         Array of opaque pointers to
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @return   A new DPCTLSyclInputKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclInputKernelBundleRef DPCTLInputKernelBundle_Join(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclInputKernelBundleRef *KBRefs);

/*!
 * @brief Compiles a kernel bundle in ``input`` state to ``object`` state.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @param    DVRef          Devices to compile for, or NULL for the devices of
 *                          the kernel bundle
 * @return   A new DPCTLSyclObjectKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLInputKernelBundle_Compile(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef);

/*!
 * @brief Builds a kernel bundle in ``input`` state to ``executable`` state.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::input>``
 * @param    DVRef          Devices to build for, or NULL for the devices of
 *                          the kernel bundle
 * @return   A new DPCTLSyclKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef DPCTLInputKernelBundle_Build(
    __dpctl_keep const DPCTLSyclInputKernelBundleRef KBRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef);

/*!
 * @brief Returns a kernel bundle in ``object`` state with the kernels of the
 * application compatible with the given context and devices.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    KIdVRef        Ids of the kernels to include, or NULL for all
 *                          kernels
 * @return   A new DPCTLSyclObjectKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclObjectKernelBundleRef
DPCTLObjectKernelBundle_CreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef);

/*!
 * @brief Returns True if DPCTLObjectKernelBundle_CreateFromContext would
 * succeed for the same arguments.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    KIdVRef        Ids of the kernels to include, or NULL for all
 *                          kernels
 * @return   True if a kernel bundle can be created, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLObjectKernelBundle_CanCreateFromContext(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    __dpctl_keep const DPCTLKernelIdVectorRef KIdVRef);

/*!
 * @brief Returns a copy of the DPCTLSyclObjectKernelBundleRef.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   A new DPCTLSyclObjectKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLObjectKernelBundle_Copy(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Frees the DPCTLSyclObjectKernelBundleRef pointer.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @ingroup KernelBundleInterface
 */
DPCTL_API
void DPCTLObjectKernelBundle_Delete(
    __dpctl_take DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns the context associated with the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   A new DPCTLSyclContextRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclContextRef DPCTLObjectKernelBundle_GetContext(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns the devices associated with the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   A new DPCTLDeviceVectorRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLDeviceVectorRef DPCTLObjectKernelBundle_GetDevices(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns the backend of the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   A DPCTLSyclBackendType enum value, DPCTL_UNKNOWN_BACKEND on
 * failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
DPCTLSyclBackendType DPCTLObjectKernelBundle_GetBackend(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns True if the kernel bundle contains no device images.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   True if the kernel bundle is empty, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLObjectKernelBundle_IsEmpty(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns the ids of all kernels in the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   A new DPCTLKernelIdVectorRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLKernelIdVectorRef DPCTLObjectKernelBundle_GetKernelIds(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns True if the kernel bundle contains the kernel with the given
 * id, compatible with the given device if one is passed.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the kernel is in the kernel bundle, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLObjectKernelBundle_HasKernelId(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns True if any device image in the kernel bundle uses
 * specialization constants.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   True if the kernel bundle uses specialization constants, else
 * False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLObjectKernelBundle_ContainsSpecializationConstants(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns True if all specialization constants in the kernel bundle
 * are native to the backend.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   True if all specialization constants are native, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLObjectKernelBundle_NativeSpecializationConstant(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns the number of device images in the kernel bundle.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   The number of device images, 0 on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
size_t DPCTLObjectKernelBundle_GetNumDeviceImages(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef);

/*!
 * @brief Returns True if the device image at the given position in the kernel
 * bundle contains the kernel with the given id, compatible with the given
 * device if one is passed.
 *
 * @param    KBRef          Opaque pointer to a
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @param    Index          Position of the device image in the kernel bundle
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the device image contains the kernel, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLObjectKernelBundle_DeviceImageHasKernel(
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef KBRef,
    size_t Index,
    __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
    __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns a kernel bundle joining the device images of the given
 * kernel bundles.
 *
 * @param    NumKBRefs      Number of kernel bundles, must be positive
 * @param    KBRefs         Array of opaque pointers to
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @return   A new DPCTLSyclObjectKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclObjectKernelBundleRef DPCTLObjectKernelBundle_Join(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef *KBRefs);

/*!
 * @brief Links kernel bundles in ``object`` state into a kernel bundle in
 * ``executable`` state.
 *
 * @param    NumKBRefs      Number of kernel bundles, must be positive
 * @param    KBRefs         Array of opaque pointers to
 *                          ``sycl::kernel_bundle<sycl::bundle_state::object>``
 * @param    DVRef          Devices to link for, or NULL for the devices of
 *                          the kernel bundles
 * @return   A new DPCTLSyclKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef DPCTLObjectKernelBundle_Link(
    size_t NumKBRefs,
    __dpctl_keep const DPCTLSyclObjectKernelBundleRef *KBRefs,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef);

/*!
 * @brief Selector of device images for the ``CreateFromContextWithSelector``
 * functions.
 *
 * @param    ImgRef         Opaque pointer to the device image, valid only
 *                          during the call
 * @param    UserData       The user data passed to the creation function
 * @return   True to include the device image in the kernel bundle.
 * @ingroup KernelBundleInterface
 */
typedef bool (*DPCTLDeviceImageSelectorFn)(DPCTLSyclDeviceImageRef ImgRef,
                                           void *UserData);

/*!
 * @brief Returns True if the device image contains the kernel with the given
 * id, compatible with the given device if one is passed.
 *
 * @param    ImgRef         Opaque pointer to a ``sycl::device_image``
 * @param    KIdRef         Opaque pointer to a ``sycl::kernel_id``
 * @param    DRef           Opaque pointer to a ``sycl::device``, or NULL
 * @return   True if the device image contains the kernel, else False.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
bool DPCTLDeviceImage_HasKernel(__dpctl_keep const DPCTLSyclDeviceImageRef
                                    ImgRef,
                                __dpctl_keep const DPCTLSyclKernelIdRef KIdRef,
                                __dpctl_keep const DPCTLSyclDeviceRef DRef);

/*!
 * @brief Returns a kernel bundle in ``executable`` state with the device images
 * of the application, compatible with the given context and devices, that the
 * selector accepts.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    Selector       Device image selector, called on the calling
 *                          thread
 * @param    UserData       Passed to the selector
 * @return   A new DPCTLSyclKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclKernelBundleRef
DPCTLKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData);

/*!
 * @brief Returns a kernel bundle in ``input`` state with the device images
 * of the application, compatible with the given context and devices, that the
 * selector accepts.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    Selector       Device image selector, called on the calling
 *                          thread
 * @param    UserData       Passed to the selector
 * @return   A new DPCTLSyclInputKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclInputKernelBundleRef
DPCTLInputKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData);

/*!
 * @brief Returns a kernel bundle in ``object`` state with the device images
 * of the application, compatible with the given context and devices, that the
 * selector accepts.
 *
 * @param    CRef           Opaque pointer to a ``sycl::context``
 * @param    DVRef          Devices to include, or NULL for the devices of the
 *                          context
 * @param    Selector       Device image selector, called on the calling
 *                          thread
 * @param    UserData       Passed to the selector
 * @return   A new DPCTLSyclObjectKernelBundleRef, or NULL on failure.
 * @ingroup KernelBundleInterface
 */
DPCTL_API
__dpctl_give DPCTLSyclObjectKernelBundleRef
DPCTLObjectKernelBundle_CreateFromContextWithSelector(
    __dpctl_keep const DPCTLSyclContextRef CRef,
    __dpctl_keep const DPCTLDeviceVectorRef DVRef,
    DPCTLDeviceImageSelectorFn Selector,
    void *UserData);

DPCTL_C_EXTERN_C_END
