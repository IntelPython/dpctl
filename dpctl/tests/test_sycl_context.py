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

"""Defines unit test cases for the :class:`dpctl.SyclContext` class."""

import copy
import pickle

import pytest

import dpctl

from .helper import (
    create_invalid_capsule,
    get_sub_device_or_skip,
    is_adaptivecpp,
    skip_if_usm_unsupported,
)

list_of_valid_filter_selectors = [
    "opencl",
    "opencl:gpu",
    "opencl:cpu",
    "opencl:gpu:0",
    "gpu",
    "cpu",
    "level_zero",
    "level_zero:gpu",
    "opencl:cpu:0",
    "level_zero:gpu:0",
    "gpu:0",
    "gpu:1",
    "1",
]


@pytest.fixture(params=list_of_valid_filter_selectors)
def valid_filter(request):
    return request.param


def test_ctxt_creation_from_filter(valid_filter):
    """
    Test SyclContext creation using a filter selector string.
    """
    try:
        dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context with supported filter")


def test_address_of():
    """
    Test if the address_of method returns an int value.
    """
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    assert ctx.addressof_ref() is not None
    assert isinstance(ctx.addressof_ref(), int)


def test_context_not_equals():
    """
    Test if context equality fails when devices in different contexts are
    compared.
    """
    try:
        ctx_gpu = dpctl.SyclContext("gpu")
    except dpctl.SyclContextCreationError:
        pytest.skip()
    if is_adaptivecpp() and any(
        d.backend == dpctl.backend_type.cuda for d in ctx_gpu.get_devices()
    ):
        pytest.skip(
            "AdaptiveCpp hashes the contexts of cuda:0 and the CPU equally"
        )
    try:
        ctx_cpu = dpctl.SyclContext("cpu")
    except dpctl.SyclContextCreationError:
        pytest.skip()
    assert ctx_cpu != ctx_gpu
    assert hash(ctx_cpu) != hash(ctx_gpu)


def test_context_not_equals2():
    """
    Test if comparing a SyclContext object to some random Python object is
    correctly handled and returns False.
    """
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    assert ctx != "some context"


def test_context_equals():
    try:
        ctx1 = dpctl.SyclContext("gpu")
        ctx0 = dpctl.SyclContext("gpu")
    except dpctl.SyclContextCreationError:
        pytest.skip()
    assert ctx0 == ctx1
    assert hash(ctx0) == hash(ctx1)


def test_name():
    """
    Test if a __name__ method is defined for SyclContext.
    """
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    assert ctx.__name__ == "SyclContext"


def test_repr():
    """
    Test if a __repr__ method is defined for SyclContext.
    """
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    assert ctx.__repr__ is not None


def test_context_can_be_used_in_queue(valid_filter):
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    devs = ctx.get_devices()
    assert len(devs) == ctx.device_count
    for d in devs:
        dpctl.SyclQueue(ctx, d)


def test_context_can_be_used_in_queue2(valid_filter):
    try:
        d = dpctl.SyclDevice(valid_filter)
    except dpctl.SyclDeviceCreationError:
        pytest.skip()
    if d.default_selector_score < 0:
        # skip test for devices rejected by default selector
        pytest.skip()
    ctx = dpctl.SyclContext(d)
    dpctl.SyclQueue(ctx, d)


def test_context_multi_device():
    try:
        d = dpctl.SyclDevice("cpu")
    except dpctl.SyclDeviceCreationError:
        pytest.skip()
    if d.default_selector_score < 0:
        pytest.skip()
    n = d.max_compute_units
    n1 = n // 2
    n2 = n - n1
    if n1 == 0 or n2 == 0:
        pytest.skip()
    try:
        d1, d2 = d.create_sub_devices(partition=(n1, n2))
    except dpctl.SyclSubDeviceCreationError:
        pytest.skip(
            "create_sub_devices can't create sub-devices on this device"
        )
    ctx = dpctl.SyclContext((d1, d2))
    assert ctx.device_count == 2
    assert type(repr(ctx)) is str
    q1 = dpctl.SyclQueue(ctx, d1)
    q2 = dpctl.SyclQueue(ctx, d2)
    import dpctl.memory as dpm

    for dev in (d1, d2):
        skip_if_usm_unsupported(dpm.MemoryUSMShared, dev)
        skip_if_usm_unsupported(dpm.MemoryUSMDevice, dev)
    shmem_1 = dpm.MemoryUSMShared(256, queue=q1)
    shmem_2 = dpm.MemoryUSMDevice(256, queue=q2)
    shmem_2.copy_from_device(shmem_1)
    # create context for single sub-device
    ctx1 = dpctl.SyclContext(d1)
    q1 = dpctl.SyclQueue(ctx1, d1)
    shmem_1 = dpm.MemoryUSMShared(256, queue=q1)
    cap = ctx1._get_capsule()
    cap2 = ctx1._get_capsule()
    del ctx1
    del cap2  # exercise deleter of non-renamed capsule
    ctx2 = dpctl.SyclContext(cap)
    q2 = dpctl.SyclQueue(ctx2, d1)
    shmem_2 = dpm.MemoryUSMDevice(256, queue=q2)
    shmem_2.copy_from_device(shmem_1)


def test_hashing_of_context():
    """
    Test that a :class:`dpctl.SyclContext` object can be used
    as a dictionary key.

    """
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    ctx_dict = {ctx: "default_context"}
    assert ctx_dict


def test_context_repr():
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    assert type(ctx.__repr__()) is str


def test_cpython_api_SyclContext_GetContextRef():
    import ctypes
    import sys

    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    mod = sys.modules[ctx.__class__.__module__]
    # get capsule storign SyclContext_GetContextRef function ptr
    ctx_ref_fn_cap = mod.__pyx_capi__["SyclContext_GetContextRef"]
    # construct Python callable to invoke "SyclContext_GetContextRef"
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    ctx_ref_fn_ptr = cap_ptr_fn(
        ctx_ref_fn_cap, b"DPCTLSyclContextRef (struct PySyclContextObject *)"
    )
    callable_maker = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object)
    get_context_ref_fn = callable_maker(ctx_ref_fn_ptr)

    r2 = ctx.addressof_ref()
    r1 = get_context_ref_fn(ctx)
    assert r1 == r2


def test_cpython_api_SyclContext_Make():
    import ctypes
    import sys

    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Failed to create context using default constructor")
    mod = sys.modules[ctx.__class__.__module__]
    # get capsule storign SyclContext_Make function ptr
    make_ctx_fn_cap = mod.__pyx_capi__["SyclContext_Make"]
    # construct Python callable to invoke "SyclContext_Make"
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    make_ctx_fn_ptr = cap_ptr_fn(
        make_ctx_fn_cap, b"struct PySyclContextObject *(DPCTLSyclContextRef)"
    )
    callable_maker = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p)
    make_ctx_fn = callable_maker(make_ctx_fn_ptr)

    ctx2 = make_ctx_fn(ctx.addressof_ref())
    assert ctx == ctx2


def test_invalid_capsule():
    cap = create_invalid_capsule()
    with pytest.raises(TypeError):
        dpctl.SyclContext(cap)


# AdaptiveCpp contexts span platforms
@pytest.mark.unsupported_on_acpp
def test_multi_device_different_platforms():
    devs = dpctl.get_devices()  # all devices
    if len(devs) > 1 and len(set(d.sycl_platform for d in devs)) > 1:
        with pytest.raises(dpctl.SyclContextCreationError):
            dpctl.SyclContext(devs)
    else:
        pytest.skip("Insufficient amount of available devices for this test")


# AdaptiveCpp contexts span platforms
@pytest.mark.unsupported_on_acpp
def test_context_sycl_platform(valid_filter):
    """
    Test that :attr:`dpctl.SyclContext.sycl_platform` returns the
    platform shared by the context's devices.
    """
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    plat = ctx.sycl_platform
    assert isinstance(plat, dpctl.SyclPlatform)
    for d in ctx.get_devices():
        assert d.sycl_platform == plat


def test_context_backend(valid_filter):
    """
    Test that :attr:`dpctl.SyclContext.backend` matches the backend of the
    context's platform and devices.
    """
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    be = ctx.backend
    assert isinstance(be, dpctl.backend_type)
    assert be == ctx.sycl_platform.backend
    devs = ctx.get_devices()
    # AdaptiveCpp adds its OpenMP host device to every context
    if be != dpctl.backend_type.openmp:
        devs = [d for d in devs if d.backend != dpctl.backend_type.openmp]
    assert devs
    for d in devs:
        assert d.backend == be


def test_context_backend_matches_queue():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default queue could not be created")
    assert q.sycl_context.backend == q.backend


@pytest.mark.unsupported_on_acpp
def test_context_atomic_memory_order_capabilities(valid_filter):
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    caps = ctx.atomic_memory_order_capabilities
    assert isinstance(caps, tuple)
    assert all(isinstance(m, dpctl.memory_order) for m in caps)
    # SYCL 2020 requires at least these capabilities
    assert dpctl.memory_order.relaxed in caps
    # capabilities of the context must be a subset of every device
    for d in ctx.get_devices():
        assert set(caps).issubset(set(d.atomic_memory_order_capabilities))


def test_context_atomic_fence_order_capabilities(valid_filter):
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    caps = ctx.atomic_fence_order_capabilities
    assert isinstance(caps, tuple)
    assert all(isinstance(m, dpctl.memory_order) for m in caps)
    for d in ctx.get_devices():
        assert set(caps).issubset(set(d.atomic_fence_order_capabilities))


@pytest.mark.unsupported_on_acpp
def test_context_atomic_memory_scope_capabilities(valid_filter):
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    caps = ctx.atomic_memory_scope_capabilities
    assert isinstance(caps, tuple)
    assert all(isinstance(m, dpctl.memory_scope) for m in caps)
    # SYCL 2020 requires at least these capabilities
    assert dpctl.memory_scope.work_group in caps
    for d in ctx.get_devices():
        assert set(caps).issubset(set(d.atomic_memory_scope_capabilities))


def test_context_atomic_fence_scope_capabilities(valid_filter):
    try:
        ctx = dpctl.SyclContext(valid_filter)
    except dpctl.SyclContextCreationError:
        pytest.skip()
    caps = ctx.atomic_fence_scope_capabilities
    assert isinstance(caps, tuple)
    assert all(isinstance(m, dpctl.memory_scope) for m in caps)
    for d in ctx.get_devices():
        assert set(caps).issubset(set(d.atomic_fence_scope_capabilities))


def test_context_pickling():
    devs = dpctl.get_devices()
    if not devs:
        pytest.skip("No devices available")
    for dev in devs:
        ctx = dpctl.SyclContext(dev)
        ctx2 = pickle.loads(pickle.dumps(ctx))
        assert ctx2 == ctx
        assert dev in ctx2.get_devices()


def test_context_pickling_non_default():
    try:
        dev = dpctl.SyclDevice()
    except dpctl.SyclDeviceCreationError:
        pytest.skip("No default device available")
    ctx = dpctl.SyclContext([dev])
    if ctx == dpctl.SyclContext(dev):
        pytest.skip("Context created from device list is the default context")
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(ctx)


def test_context_pickling_sub_device():
    sub_dev = get_sub_device_or_skip()
    ctx = dpctl.SyclContext(sub_dev)
    with pytest.raises(pickle.PicklingError):
        pickle.dumps(ctx)


def test_context_copy():
    try:
        ctx = dpctl.SyclContext()
    except dpctl.SyclContextCreationError:
        pytest.skip("Default context could not be created")
    assert copy.copy(ctx) is ctx
    assert copy.deepcopy(ctx) is ctx
