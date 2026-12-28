#                      Data Parallel Control (dpctl)
#
# Copyright 2021 Intel Corporation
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

"""Helper module for dpctl/tests"""

from ._helper import (
    create_invalid_capsule,
    get_queue_or_skip,
    get_spirv_queue_or_skip,
    get_sub_device_or_skip,
    has_cpu,
    has_gpu,
    has_sycl_platforms,
    is_adaptivecpp,
    is_wsl_or_windows,
    skip_if_usm_types_not_reported,
    skip_if_usm_unsupported,
)

__all__ = [
    "create_invalid_capsule",
    "has_cpu",
    "has_gpu",
    "has_sycl_platforms",
    "get_queue_or_skip",
    "get_spirv_queue_or_skip",
    "get_sub_device_or_skip",
    "is_adaptivecpp",
    "is_wsl_or_windows",
    "skip_if_usm_types_not_reported",
    "skip_if_usm_unsupported",
]
