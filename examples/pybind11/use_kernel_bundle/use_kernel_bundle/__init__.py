#                      Data Parallel Control (dpctl)
#
# Copyright 2026 Intel Corporation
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

# coding: utf-8

from ._use_kernel_bundle import (
    compile_bundle,
    get_scale_factor,
    get_state,
    object_bundle_has_kernel,
    scale,
    scale_kernel_id,
    set_scale_factor,
)

__all__ = [
    "compile_bundle",
    "get_scale_factor",
    "get_state",
    "object_bundle_has_kernel",
    "scale",
    "scale_kernel_id",
    "set_scale_factor",
]

__doc__ = """
Example pybind11 extension demonstrating binding of
`dpctl.compiler.SyclInputKernelBundle`, `dpctl.compiler.SyclObjectKernelBundle`
and `dpctl.compiler.SyclKernelBundle` to ``sycl::kernel_bundle`` in each bundle
state, and of `dpctl.compiler.SyclKernelId` to ``sycl::kernel_id``.

The extension sets a SYCL specialization constant, which requires the
``sycl::specialization_id`` object defined in C++, on a kernel bundle that
Python obtains with `dpctl.compiler.get_kernel_bundle` and builds with
`dpctl.compiler.build`.
"""
