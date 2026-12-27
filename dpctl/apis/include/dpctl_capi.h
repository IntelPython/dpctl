//===----------- dpctl_capi.h - Headers for dpctl's       C-API   -*-C-*- ===//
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
/// This file defines imports for dcptl's Python C-API
//===----------------------------------------------------------------------===//

#pragma once

// clang-format off
// Ordering of includes is important here. dpctl_sycl_types and
// dpctl_sycl_extension_interface define types used by dpctl's Python
// C-API headers.
#include "syclinterface/Config/dpctl_config.h"
#include "syclinterface/dpctl_sycl_types.h"
#include "syclinterface/dpctl_sycl_extension_interface.h"
#ifdef __cplusplus
#define CYTHON_EXTERN_C extern "C"
#else
#define CYTHON_EXTERN_C
#endif
#include "dpctl/_sycl_device.h"
#include "dpctl/_sycl_device_api.h"
#include "dpctl/_sycl_platform.h"
#include "dpctl/_sycl_platform_api.h"
#include "dpctl/_sycl_context.h"
#include "dpctl/_sycl_context_api.h"
#include "dpctl/_sycl_event.h"
#include "dpctl/_sycl_event_api.h"
#include "dpctl/_sycl_queue.h"
#include "dpctl/_sycl_queue_api.h"
#include "dpctl/memory/_memory.h"
#include "dpctl/memory/_memory_api.h"
#include "dpctl/compiler/_compiler.h"
#include "dpctl/compiler/_compiler_api.h"

// clang-format on

/*
 * Function to import dpctl and make C-API functions available.
 * C functions can use dpctl's C-API functions without linking to
 * shared objects defining this symbols, if they call `import_dpctl()`
 * prior to using those symbols.
 *
 * Returns 0 on success, and -1 with a Python exception set otherwise.
 *
 * It is declared inline to allow multiple definitions in
 * different translation units
 */
static inline int import_dpctl(void)
{
    if (import_dpctl___sycl_device() < 0 ||
        import_dpctl___sycl_platform() < 0 ||
        import_dpctl___sycl_context() < 0 || import_dpctl___sycl_event() < 0 ||
        import_dpctl___sycl_queue() < 0 ||
        import_dpctl__memory___memory() < 0 ||
        import_dpctl__compiler___compiler() < 0)
    {
        return -1;
    }
    return 0;
}
