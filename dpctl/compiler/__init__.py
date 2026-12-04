#                      Data Parallel Control (dpctl)
#
# Copyright 2020-2025 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
**Data Parallel Control Compiler** provides a way to create a SYCL kernel
from either an OpenCL program represented as a string or a SPIR-V binary
file, and to work with the kernel bundles of kernels compiled into the
application.

"""

from dpctl.compiler._compiler import (
    SpecializationConstant,
    SyclDeviceImage,
    SyclInputKernelBundle,
    SyclKernel,
    SyclKernelBundle,
    SyclKernelBundleCompilationError,
    SyclKernelId,
    SyclObjectKernelBundle,
    build,
    compile,
    create_kernel_bundle_from_source,
    create_kernel_bundle_from_spirv,
    create_kernel_bundle_from_sycl_source,
    get_kernel_bundle,
    get_kernel_ids,
    has_kernel_bundle,
    is_compatible,
    is_sycl_source_compilation_available,
    join,
    link,
    load_kernel_library,
)

from . import utils

__all__ = [
    "build",
    "compile",
    "create_kernel_bundle_from_source",
    "create_kernel_bundle_from_spirv",
    "create_kernel_bundle_from_sycl_source",
    "get_kernel_bundle",
    "get_kernel_ids",
    "has_kernel_bundle",
    "is_compatible",
    "is_sycl_source_compilation_available",
    "join",
    "link",
    "load_kernel_library",
    "SyclDeviceImage",
    "SyclInputKernelBundle",
    "SyclKernel",
    "SyclKernelBundle",
    "SyclKernelBundleCompilationError",
    "SyclKernelId",
    "SyclObjectKernelBundle",
    "SpecializationConstant",
]

# add submodules
__all__ += [
    "utils",
]
