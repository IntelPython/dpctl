#                      Data Parallel Control (dpctl)
#
# Copyright 2022 Intel Corporation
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

from ._use_queue_device import (
    bfloat16_round_trip,
    get_device_global_mem_size,
    get_device_local_mem_size,
    get_device_platform,
    get_max_compute_units,
    get_name,
    get_partition_max_sub_devices,
    get_platform_devices,
    get_sub_group_sizes,
    get_type_name,
    has_bfloat16,
    offloaded_array_mod,
    offloaded_bfloat16_scale,
)

__all__ = [
    "get_max_compute_units",
    "get_device_global_mem_size",
    "get_device_local_mem_size",
    "offloaded_array_mod",
    "get_sub_group_sizes",
    "get_partition_max_sub_devices",
    "has_bfloat16",
    "bfloat16_round_trip",
    "offloaded_bfloat16_scale",
    "get_device_platform",
    "get_platform_devices",
    "get_name",
    "get_type_name",
]

__doc__ = """
Example pybind11 extension demonstrating binding of dpctl entities to
SYCL entities.

dpctl provides type casters that bind ``sycl::queue`` to `dpctl.SyclQueue`,
``sycl::device`` to `dpctl.SyclDevice`, ``sycl::platform`` to
`dpctl.SyclPlatform`, ``sycl::ext::oneapi::bfloat16`` to Python `float`,
etc.

Use of these type casters simplifies writing of Python extensions and compile
then using SYCL C++ compilers, such as Intel(R) oneAPI DPC++ compiler.
"""
