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

import platform
import sys

import pytest

import dpctl
from dpctl._diagnostics import sycl_provider


def is_adaptivecpp():
    """
    Return True if dpctl was built with AdaptiveCpp.
    """
    return sycl_provider() == "AdaptiveCpp"


def has_gpu(backend="opencl"):
    return bool(dpctl.get_num_devices(backend=backend, device_type="gpu"))


def has_cpu(backend="opencl"):
    return bool(dpctl.get_num_devices(backend=backend, device_type="cpu"))


def has_sycl_platforms():
    return bool(len(dpctl.get_platforms()))


def create_invalid_capsule():
    """Creates an invalid capsule for the purpose of testing dpctl
    constructors that accept capsules.
    """
    import ctypes

    ctor = ctypes.pythonapi.PyCapsule_New
    ctor.restype = ctypes.py_object
    ctor.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    return ctor(id(ctor), b"invalid", 0)


def get_queue_or_skip(args=()):
    try:
        q = dpctl.SyclQueue(*args)
    except dpctl.SyclQueueCreationError:
        pytest.skip(f"Queue could not be created from {args}")
    return q


def get_sub_device_or_skip():
    for dev in dpctl.get_devices():
        for partition in ("next_partitionable", [1, 1]):
            try:
                sub_devs = dev.create_sub_devices(partition=partition)
            except dpctl.SyclSubDeviceCreationError:
                continue
            if sub_devs:
                return sub_devs[0]
    pytest.skip("No device can be partitioned")


def is_wsl_or_windows():
    """
    Skip test on WSL or Windows.
    Useful with AdaptiveCpp, which crashes more catastrophically for
    unsupported CUDA features.
    """
    return sys.platform == "win32" or "microsoft" in platform.release().lower()


def skip_if_usm_unsupported(mem_cls, syclobj=None):
    """Skips the test if the device of ``syclobj`` (a device or a queue,
    the default device if ``None``) cannot allocate ``mem_cls`` memory.
    """
    import dpctl.memory as dpm

    if syclobj is None:
        try:
            syclobj = dpctl.SyclDevice()
        except dpctl.SyclDeviceCreationError:
            pytest.skip("No SYCL devices available")
    dev = (
        syclobj.sycl_device if isinstance(syclobj, dpctl.SyclQueue) else syclobj
    )
    supported = {
        dpm.MemoryUSMShared: dev.has_aspect_usm_shared_allocations,
        dpm.MemoryUSMHost: dev.has_aspect_usm_host_allocations,
        dpm.MemoryUSMDevice: dev.has_aspect_usm_device_allocations,
    }
    if not supported[mem_cls]:
        pytest.skip(f"{mem_cls.__name__} is not supported on {dev.name}")
