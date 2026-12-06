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


def get_spirv_queue_or_skip():
    """Returns a default queue that accepts SPIR-V kernel bundles, or skips
    the test.
    """
    q = get_queue_or_skip()
    if q.backend not in (
        dpctl.backend_type.opencl,
        dpctl.backend_type.level_zero,
    ):
        pytest.skip(f"SPIR-V kernel bundles are not supported on {q.backend}")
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
    """Skips the test if the device of ``syclobj`` (a device, a queue, a
    filter string, or ``None`` for the default device) cannot allocate
    ``mem_cls`` memory.
    """
    import dpctl.memory as dpm

    if syclobj is None or isinstance(syclobj, str):
        args = () if syclobj is None else (syclobj,)
        try:
            syclobj = dpctl.SyclDevice(*args)
        except dpctl.SyclDeviceCreationError:
            pytest.skip(f"Device could not be created from {args}")
    if isinstance(syclobj, dpctl.SyclQueue):
        dev = syclobj.sycl_device
    elif isinstance(syclobj, dpctl.SyclDevice):
        dev = syclobj
    else:
        raise TypeError(
            "Expected a SyclDevice, SyclQueue, filter string, or None, "
            f"got {type(syclobj)}"
        )
    for base, aspect in (
        (dpm.MemoryUSMShared, "usm_shared_allocations"),
        (dpm.MemoryUSMHost, "usm_host_allocations"),
        (dpm.MemoryUSMDevice, "usm_device_allocations"),
    ):
        if issubclass(mem_cls, base):
            break
    else:
        raise TypeError(f"Expected a USM memory class, got {mem_cls}")
    if not getattr(dev, f"has_aspect_{aspect}"):
        pytest.skip(f"{mem_cls.__name__} is not supported on {dev.name}")


def skip_if_usm_types_not_reported(q=None):
    """Skip the test unless the device reports the type of a USM allocation.

    AdaptiveCpp's OpenMP backend allocates plain host memory, and reports
    every allocation as USM-host.
    """
    import dpctl.memory as dpm

    if not is_adaptivecpp():
        return
    try:
        m = dpm.MemoryUSMDevice(8, queue=q)
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip("No SYCL device available")
    if m.get_usm_type() != "device":
        pytest.skip("Device does not report distinct USM allocation types")
