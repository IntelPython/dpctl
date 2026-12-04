#                      Data Parallel Control (dpctl)
#
# Copyright 2020 Intel Corporation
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

"""Defines unit test cases for the dpctl._sycl_queue_manager module."""

import pytest

import dpctl


def test__DeviceDefaultQueueCache():
    import copy

    from dpctl._sycl_queue_manager import (
        _global_device_queue_cache,
        get_device_cached_queue,
    )

    try:
        d = dpctl.SyclDevice()
    except dpctl.SyclDeviceCreationError:
        pytest.skip("Could not create default device")

    q1 = get_device_cached_queue(d)
    cache_copy = copy.copy(_global_device_queue_cache)
    q2 = cache_copy.get_or_create(d)

    assert q1 == q2
    q3 = get_device_cached_queue(d.filter_string)
    assert q3 == q1


def test_device_cached_in_order_queue():
    import copy

    from dpctl._sycl_queue_manager import (
        _global_device_queue_cache,
        get_device_cached_in_order_queue,
        get_device_cached_queue,
    )

    try:
        d = dpctl.SyclDevice()
    except dpctl.SyclDeviceCreationError:
        pytest.skip("Could not create default device")

    q1 = get_device_cached_in_order_queue(d)
    assert q1.is_in_order
    assert q1 != get_device_cached_queue(d)
    assert not get_device_cached_queue(d).is_in_order
    assert get_device_cached_in_order_queue(d.filter_string) == q1
    assert get_device_cached_in_order_queue((q1.sycl_context, d)) == q1
    assert dpctl.get_device_cached_in_order_queue(d) == q1
    cache_copy = copy.copy(_global_device_queue_cache)
    assert cache_copy.get_or_create(d, in_order=True) == q1


def test_device_cached_in_order_queue_bad_key():
    with pytest.raises(TypeError):
        dpctl.get_device_cached_in_order_queue(1)
