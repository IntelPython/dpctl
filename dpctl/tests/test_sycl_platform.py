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

"""Defines unit test cases for the SyclPlatform class."""

import sys

import pytest

import dpctl
from dpctl import device_type

from .helper import has_sycl_platforms, is_adaptivecpp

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

list_of_invalid_filter_selectors = [
    "-1",
    "opencl:gpu:-1",
    "cuda:cpu:0",
    "abc",
]


def check_name(platform):
    try:
        platform.name
    except Exception:
        pytest.fail("Encountered an exception inside platform.name.")


def check_vendor(platform):
    try:
        platform.vendor
    except Exception:
        pytest.fail("Encountered an exception inside platform.vendor.")


def check_version(platform):
    try:
        platform.version
    except Exception:
        pytest.fail("Encountered an exception inside platform.version.")


def check_backend(platform):
    try:
        platform.backend
    except Exception:
        pytest.fail("Encountered an exception inside platform.backend.")


def check_print_info(platform):
    try:
        platform.print_platform_info()
    except Exception:
        pytest.fail("Encountered an exception inside print_info().")


def check_repr(platform):
    r = repr(platform)
    assert type(r) is str
    assert r != ""


def check_default_context(platform):
    if "linux" not in sys.platform:
        return
    r = platform.default_context
    assert type(r) is dpctl.SyclContext


def check_equal_and_hash(platform):
    assert platform == platform
    if "linux" not in sys.platform:
        return
    default_ctx = platform.default_context
    for d in default_ctx.get_devices():
        assert platform == d.sycl_platform
        assert hash(platform) == hash(d.sycl_platform)


def check_hash_in_dict(platform):
    map = {platform: 0}
    assert map[platform] == 0


list_of_platform_aspects = [
    "cpu",
    "gpu",
    "accelerator",
    "custom",
    "fp16",
    "fp64",
    "atomic64",
    "image",
    "online_compiler",
    "online_linker",
    "queue_profiling",
    "usm_device_allocations",
    "usm_host_allocations",
    "usm_shared_allocations",
    "usm_system_allocations",
    "usm_atomic_host_allocations",
    "usm_atomic_shared_allocations",
    "host_debuggable",
    "emulated",
    "is_component",
    "is_composite",
    "ext_oneapi_ipc_memory",
]


def check_has_aspect(platform):
    for asp in list_of_platform_aspects:
        attr = "has_aspect_" + asp
        try:
            res = getattr(platform, attr)
        except Exception:
            pytest.fail(f"Encountered an exception inside platform.{attr}.")
        assert isinstance(res, bool)


list_of_checks = [
    check_name,
    check_vendor,
    check_version,
    check_backend,
    check_print_info,
    check_repr,
    check_default_context,
    # AdaptiveCpp contexts span platforms, so a context's devices need not
    # belong to the platform the context was created for
    pytest.param(check_equal_and_hash, marks=pytest.mark.unsupported_on_acpp),
    check_hash_in_dict,
    check_has_aspect,
]


@pytest.fixture(params=list_of_valid_filter_selectors)
def valid_filter(request):
    return request.param


@pytest.fixture(params=list_of_invalid_filter_selectors)
def invalid_filter(request):
    return request.param


@pytest.fixture(params=list_of_checks)
def check(request):
    return request.param


def test_platform_creation(valid_filter, check):
    """Tests if we can create a SyclPlatform using a supported filter selector
    string.
    """
    platform = None
    try:
        platform = dpctl.SyclPlatform(valid_filter)
    except ValueError:
        pytest.skip("Failed to create platform with supported filter")
    check(platform)


def test_default_platform_creation(check):
    platform = None
    try:
        platform = dpctl.SyclPlatform()
    except ValueError:
        pytest.skip("Failed to create default platform")
    check(platform)


def test_invalid_platform_creation(invalid_filter, check):
    """Tests if we can create a SyclPlatform using a supported filter selector
    string.
    """
    with pytest.raises(ValueError):
        dpctl.SyclPlatform(invalid_filter)


def test_lsplatform():
    try:
        dpctl.lsplatform()
    except Exception:
        pytest.fail("Encountered an exception inside lsplatform().")


def test_lsplatform0():
    try:
        dpctl.lsplatform(0)
    except Exception:
        pytest.fail("Encountered an exception inside lsplatform().")


def test_lsplatform1():
    try:
        dpctl.lsplatform(1)
    except Exception:
        pytest.fail("Encountered an exception inside lsplatform().")


def test_lsplatform2():
    try:
        dpctl.lsplatform(2)
    except Exception:
        pytest.fail("Encountered an exception inside lsplatform().")


def test_lsplatform3():
    try:
        with pytest.warns(UserWarning):
            dpctl.lsplatform(3)
    except Exception:
        pytest.fail("Encountered an exception inside lsplatform().")


def test_get_platforms():
    try:
        platforms = dpctl.get_platforms()
        if platforms:
            assert has_sycl_platforms()
    except Exception:
        pytest.fail("Encountered an exception inside get_platforms().")


# AdaptiveCpp reports a platform per backend, even those with no device
@pytest.mark.unsupported_on_acpp
def test_platform_get_devices():
    platforms = dpctl.get_platforms()
    if platforms:
        for p in platforms:
            assert len(p.get_devices())
    else:
        pytest.skip("No platforms available")


def _str_device_type_to_enum(dty):
    if dty == "accelerator":
        return device_type.accelerator
    elif dty == "cpu":
        return device_type.cpu
    elif dty == "gpu":
        return device_type.gpu


def test_platform_get_devices_str_device_type():
    platforms = dpctl.get_platforms()
    dtys = ["accelerator", "all", "cpu", "gpu"]
    if platforms:
        for p in platforms:
            for dty in dtys:
                devices = p.get_devices(device_type=dty)
                if dty == "all":
                    assert len(devices) == len(p.get_devices())
                else:
                    dty_enum = _str_device_type_to_enum(dty)
                    assert all(d.device_type == dty_enum for d in devices)


def test_platform_get_devices_enum_device_type():
    platforms = dpctl.get_platforms()
    dtys = [
        device_type.accelerator,
        device_type.all,
        device_type.cpu,
        device_type.gpu,
    ]
    if platforms:
        for p in platforms:
            for dty in dtys:
                devices = p.get_devices(device_type=dty)
                if dty == device_type.all:
                    assert len(devices) == len(p.get_devices())
                else:
                    assert all(d.device_type == dty for d in devices)


@pytest.mark.parametrize("dty", ["custom", device_type.custom])
def test_platform_get_devices_custom_non_opencl(dty, capfd):
    platforms = [
        p
        for p in dpctl.get_platforms()
        if p.backend != dpctl.backend_type.opencl
    ]
    if not platforms:
        pytest.skip("No non-OpenCL platforms available")
    capfd.readouterr()
    for p in platforms:
        assert len(p.get_devices(device_type=dty)) == 0
    out, err = capfd.readouterr()
    # e.g., the Level Zero adapter warns on device_type::custom
    assert out == ""
    assert err == ""


# aspects an AdaptiveCpp build can not query, which are always False
acpp_unsupported_aspects = {
    "is_component",
    "is_composite",
    "ext_oneapi_ipc_memory",
}


def test_platform_has_aspect_agrees_with_devices():
    """A platform has an aspect only if all of its devices have it. An aspect
    the build does not support is False, even on a platform with no devices.
    """
    platforms = dpctl.get_platforms()
    if not platforms:
        pytest.skip("No platforms available")
    unsupported = acpp_unsupported_aspects if is_adaptivecpp() else set()
    for p in platforms:
        devices = p.get_devices()
        for asp in list_of_platform_aspects:
            attr = "has_aspect_" + asp
            if asp in unsupported:
                assert not any(getattr(d, attr) for d in devices)
                expected = False
            else:
                expected = all(getattr(d, attr) for d in devices)
            assert (
                getattr(p, attr) == expected
            ), f"platform.{attr} disagrees with its devices"


def test_platform_and_device_aspects_match():
    def aspects(cls):
        return {n for n in dir(cls) if n.startswith("has_aspect_")}

    platform_aspects = aspects(dpctl.SyclPlatform)
    assert aspects(dpctl.SyclDevice) == platform_aspects
    assert {"has_aspect_" + a for a in list_of_platform_aspects} == (
        platform_aspects
    )


def test_platform_get_composite_devices():
    platforms = dpctl.get_platforms()
    if platforms:
        for p in platforms:
            composite_devices = p.get_composite_devices()
            if not composite_devices:
                pass
            devices = p.get_devices()
            for Cd in composite_devices:
                assert Cd.has_aspect_is_composite
                component_devices = Cd.component_devices()
                # all component devices are root devices
                assert all(d in devices for d in component_devices)
    else:
        pytest.skip("No platforms available")


def _get_capi_fn(mod, name, signature, restype, argtype):
    import ctypes

    cap = mod.__pyx_capi__[name]
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    fn_ptr = cap_ptr_fn(cap, signature)
    return ctypes.PYFUNCTYPE(restype, argtype)(fn_ptr)


def test_cpython_api_SyclPlatform_GetPlatformRef_and_Make():
    import ctypes

    if not has_sycl_platforms():
        pytest.skip("No SYCL platforms available")
    p = dpctl.get_platforms()[0]
    mod = sys.modules[p.__class__.__module__]
    get_ref_fn = _get_capi_fn(
        mod,
        "SyclPlatform_GetPlatformRef",
        b"DPCTLSyclPlatformRef (struct PySyclPlatformObject *)",
        ctypes.c_void_p,
        ctypes.py_object,
    )
    make_fn = _get_capi_fn(
        mod,
        "SyclPlatform_Make",
        b"struct PySyclPlatformObject *(DPCTLSyclPlatformRef)",
        ctypes.py_object,
        ctypes.c_void_p,
    )

    p_ref = get_ref_fn(p)
    assert p_ref
    p2 = make_fn(p_ref)
    assert type(p2) is dpctl.SyclPlatform
    assert p2 == p
    assert get_ref_fn(p2) != p_ref
