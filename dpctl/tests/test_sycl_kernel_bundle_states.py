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

"""Defines unit test cases for kernel bundle states, kernel ids and device
images in dpctl.compiler"""

import ctypes
import os
import re
import sys

import pytest

import dpctl
import dpctl.compiler as dpc

pytestmark = pytest.mark.unsupported_on_acpp

_STATES = ["input", "object", "executable"]

_BUNDLE_TYPES = {
    "input": dpc.SyclInputKernelBundle,
    "object": dpc.SyclObjectKernelBundle,
    "executable": dpc.SyclKernelBundle,
}

_KERNEL_QUERIES = [
    "work_group_size",
    "preferred_work_group_size_multiple",
    "private_mem_size",
    "max_num_sub_groups",
    "max_sub_group_size",
    "compile_num_sub_groups",
    "compile_sub_group_size",
]

_SYCL_SOURCE = """
#include <sycl/sycl.hpp>

namespace syclext = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXTERNAL
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
void bundle_state_test_kernel(int *a) {
    auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    a[it.get_global_id(0)] = 1;
}
"""


def _get_queue_or_skip():
    try:
        return dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")


def _get_interop_bundle_or_skip(q, fn="multi_kernel.spv"):
    spirv_file = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "input_files", fn
    )
    with open(spirv_file, "rb") as fin:
        spirv = fin.read()
    try:
        return dpc.create_kernel_bundle_from_spirv(q, spirv)
    except dpc.SyclKernelBundleCompilationError:
        pytest.skip("Could not create kernel bundle from SPIR-V")


def _get_sycl_source_bundle_or_skip(q, name="bundle_state_test_kernel"):
    if not dpc.is_sycl_source_compilation_available():
        pytest.skip("SYCL source compilation is not available")
    if not q.sycl_device.can_compile("sycl"):
        pytest.skip("The device can not compile SYCL source")
    return dpc.create_kernel_bundle_from_sycl_source(
        q, _SYCL_SOURCE.replace("bundle_state_test_kernel", name)
    )


def _get_capi_fn(name, sig, restype, argtype):
    mod = sys.modules[dpc.SyclKernelBundle.__module__]
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    fn_ptr = cap_ptr_fn(mod.__pyx_capi__[name], sig)
    return ctypes.PYFUNCTYPE(restype, argtype)(fn_ptr)


def _get_kernel_ids_or_skip(q):
    kids = dpc.get_kernel_bundle(q).get_kernel_ids()
    if not kids and dpc.is_sycl_source_compilation_available():
        if q.sycl_device.can_compile("sycl"):
            # kernels built from SYCL source are registered with the runtime
            dpc.create_kernel_bundle_from_sycl_source(q, _SYCL_SOURCE)
            kids = dpc.get_kernel_bundle(q).get_kernel_ids()
    if not kids:
        pytest.skip("No kernel ids are available")
    return kids


def test_get_kernel_ids():
    kids = dpc.get_kernel_ids()
    assert isinstance(kids, tuple)
    assert all(isinstance(kid, dpc.SyclKernelId) for kid in kids)


def test_kernel_id_and_device_image_not_constructible():
    with pytest.raises(TypeError):
        dpc.SyclKernelId()
    with pytest.raises(TypeError):
        dpc.SyclDeviceImage()


def test_interop_bundle_queries():
    q = _get_queue_or_skip()
    kb = _get_interop_bundle_or_skip(q)
    assert kb.state == "executable"
    assert kb.backend == q.sycl_device.backend
    assert kb.sycl_context == q.sycl_context
    assert kb.get_devices() == (q.sycl_device,)
    assert kb.is_empty is False
    assert isinstance(kb.get_kernel_ids(), tuple)
    imgs = kb.get_device_images()
    assert len(imgs) >= 1
    assert all(img.state == "executable" for img in imgs)
    assert isinstance(kb.contains_specialization_constants, bool)
    assert isinstance(kb.native_specialization_constant, bool)


def test_join_interop_bundles():
    q = _get_queue_or_skip()
    kb = _get_interop_bundle_or_skip(q)
    joined = dpc.join([kb, kb])
    assert joined.state == "executable"
    assert joined.has_sycl_kernel("add")
    assert isinstance(joined.get_sycl_kernel("add"), dpc.SyclKernel)


@pytest.mark.parametrize("state", _STATES)
def test_get_kernel_bundle(state):
    q = _get_queue_or_skip()
    kb = dpc.get_kernel_bundle(q, state=state)
    assert type(kb) is _BUNDLE_TYPES[state]
    assert kb.state == state
    assert kb.sycl_context == q.sycl_context
    assert kb.get_devices() == (q.sycl_device,)
    assert kb.backend == q.sycl_device.backend
    assert isinstance(kb.is_empty, bool)
    assert isinstance(kb.get_kernel_ids(), tuple)
    assert len(kb.get_device_images()) >= 0
    assert isinstance(kb.contains_specialization_constants, bool)


@pytest.mark.parametrize("state", _STATES)
def test_get_kernel_bundle_from_context(state):
    q = _get_queue_or_skip()
    ctx = q.sycl_context
    kb = dpc.get_kernel_bundle(ctx, devices=[q.sycl_device], state=state)
    assert kb.state == state
    assert kb.sycl_context == ctx
    kb = dpc.get_kernel_bundle(ctx, state=state)
    assert set(kb.get_devices()) == set(ctx.get_devices())


@pytest.mark.parametrize("state", _STATES)
def test_has_kernel_bundle(state):
    q = _get_queue_or_skip()
    assert isinstance(dpc.has_kernel_bundle(q, state=state), bool)
    assert dpc.has_kernel_bundle(q, kernel_ids=[], state=state)


def test_get_kernel_bundle_no_kernel_ids():
    q = _get_queue_or_skip()
    kb = dpc.get_kernel_bundle(q, kernel_ids=[])
    assert kb.is_empty
    assert kb.get_kernel_ids() == ()
    assert kb.get_device_images() == ()


def test_get_kernel_bundle_invalid_args():
    q = _get_queue_or_skip()
    with pytest.raises(ValueError):
        dpc.get_kernel_bundle(q, state="source")
    with pytest.raises(ValueError):
        dpc.has_kernel_bundle(q, state="source")
    with pytest.raises(TypeError):
        dpc.get_kernel_bundle(q.sycl_device)
    with pytest.raises(TypeError):
        dpc.get_kernel_bundle(q, devices=[q])
    with pytest.raises(TypeError):
        dpc.get_kernel_bundle(q, kernel_ids=["kernel"])


def test_get_kernel_bundle_device_not_in_context():
    q = _get_queue_or_skip()
    other = [d for d in dpctl.get_devices() if d != q.sycl_device]
    if not other:
        pytest.skip("Needs a second device")
    with pytest.raises(dpc.SyclKernelBundleCompilationError):
        dpc.get_kernel_bundle(q.sycl_context, devices=other[:1])
    assert not dpc.has_kernel_bundle(q.sycl_context, devices=other[:1])


def test_compile_link_build():
    q = _get_queue_or_skip()
    inp = dpc.get_kernel_bundle(q, state="input")
    obj = dpc.compile(inp)
    assert obj.state == "object"
    assert obj.sycl_context == q.sycl_context
    exe = dpc.link(obj)
    assert exe.state == "executable"
    exe = dpc.link([obj, obj], devices=[q.sycl_device])
    assert exe.state == "executable"
    exe = dpc.build(inp, devices=[q.sycl_device])
    assert exe.state == "executable"
    assert exe.get_devices() == (q.sycl_device,)
    obj = dpc.compile(inp, devices=q.sycl_device)
    assert obj.get_devices() == (q.sycl_device,)


@pytest.mark.parametrize("state", _STATES)
def test_join(state):
    q = _get_queue_or_skip()
    kb = dpc.get_kernel_bundle(q, state=state)
    joined = dpc.join([kb, kb])
    assert type(joined) is _BUNDLE_TYPES[state]
    assert joined.sycl_context == q.sycl_context


def test_wrong_state_errors():
    q = _get_queue_or_skip()
    inp = dpc.get_kernel_bundle(q, state="input")
    exe = dpc.get_kernel_bundle(q)
    with pytest.raises(TypeError):
        dpc.compile(exe)
    with pytest.raises(TypeError):
        dpc.build(exe)
    with pytest.raises(TypeError):
        dpc.link(inp)
    with pytest.raises(ValueError):
        dpc.link([])
    with pytest.raises(ValueError):
        dpc.join([])
    with pytest.raises(TypeError):
        dpc.join([inp, exe])
    with pytest.raises(TypeError):
        dpc.join([inp, q])
    with pytest.raises(TypeError):
        dpc.join([q])
    assert not hasattr(inp, "get_sycl_kernel")
    assert not hasattr(inp, "get_kernel")


def test_kernel_ids_queries():
    q = _get_queue_or_skip()
    kids = _get_kernel_ids_or_skip(q)
    kid = kids[0]
    assert isinstance(kid.name, str) and kid.name
    assert repr(kid) == f"<dpctl.compiler.SyclKernelId '{kid.name}'>"
    same = dpc.get_kernel_bundle(q).get_kernel_ids()[0]
    assert kid == same
    assert hash(kid) == hash(same)
    assert kid != "not a kernel id"
    assert dpc.is_compatible(kids, q.sycl_device)
    assert dpc.is_compatible([], q.sycl_device)


@pytest.mark.parametrize("state", _STATES)
def test_has_kernel(state):
    q = _get_queue_or_skip()
    kid = _get_kernel_ids_or_skip(q)[0]
    kb = dpc.get_kernel_bundle(q, kernel_ids=[kid], state=state)
    assert kb.has_kernel(kid)
    assert kb.has_kernel(kid, q.sycl_device)
    assert any(img.has_kernel(kid) for img in kb.get_device_images())
    assert any(
        img.has_kernel(kid, q.sycl_device) for img in kb.get_device_images()
    )
    assert dpc.has_kernel_bundle(q, kernel_ids=[kid], state=state)


def test_get_kernel_by_id():
    q = _get_queue_or_skip()
    kid = _get_kernel_ids_or_skip(q)[0]
    kb = dpc.get_kernel_bundle(q, kernel_ids=kid)
    krn = kb.get_kernel(kid)
    assert isinstance(krn, dpc.SyclKernel)
    assert krn.get_function_name() == kid.name
    assert krn.get_work_group_size() > 0
    inp = dpc.get_kernel_bundle(q, kernel_ids=[kid], state="input")
    assert isinstance(dpc.build(inp).get_kernel(kid), dpc.SyclKernel)
    with pytest.raises(RuntimeError):
        krn.get_num_args()


@pytest.mark.parametrize("state", _STATES)
def test_get_kernel_bundle_with_selector(state):
    q = _get_queue_or_skip()
    kid = _get_kernel_ids_or_skip(q)[0]
    seen = []

    def _select(img):
        seen.append(img)
        assert img.state == state
        return img.has_kernel(kid, q.sycl_device)

    kb = dpc.get_kernel_bundle(q, state=state, selector=_select)
    assert seen
    assert kb.state == state
    assert kb.has_kernel(kid)
    with pytest.raises(ValueError):
        seen[0].has_kernel(kid)
    kb = dpc.get_kernel_bundle(q, state=state, selector=lambda img: False)
    assert kb.is_empty


def test_get_kernel_bundle_selector_raises():
    q = _get_queue_or_skip()
    _get_kernel_ids_or_skip(q)

    class _SelectorError(Exception):
        pass

    def _select(img):
        raise _SelectorError()

    with pytest.raises(_SelectorError):
        dpc.get_kernel_bundle(q, selector=_select)


def test_get_kernel_bundle_selector_invalid_args():
    q = _get_queue_or_skip()
    with pytest.raises(ValueError):
        dpc.get_kernel_bundle(q, kernel_ids=[], selector=lambda img: True)
    with pytest.raises(TypeError):
        dpc.get_kernel_bundle(q, selector=1)


def test_kernel_info_for_device():
    q = _get_queue_or_skip()
    kb = _get_interop_bundle_or_skip(q)
    krn = kb.get_sycl_kernel("add")
    d = q.sycl_device
    for name in _KERNEL_QUERIES:
        query = getattr(krn, "get_" + name)
        assert type(query(d)) is int
        assert query(d) == query()
        assert query(device=d) == query()
    assert krn.get_work_group_size(d) > 0


def test_kernel_info_deprecated_properties():
    q = _get_queue_or_skip()
    kb = _get_interop_bundle_or_skip(q)
    krn = kb.get_sycl_kernel("add")
    for name in _KERNEL_QUERIES:
        with pytest.warns(DeprecationWarning, match=name):
            v = getattr(krn, name)
        assert v == getattr(krn, "get_" + name)()


def test_kernel_info_for_foreign_device():
    q = _get_queue_or_skip()
    kb = _get_interop_bundle_or_skip(q)
    krn = kb.get_sycl_kernel("add")
    other = [d for d in dpctl.get_devices() if d != q.sycl_device]
    if not other:
        pytest.skip("Needs a second device")
    for d in other:
        for name in _KERNEL_QUERIES:
            with pytest.raises(ValueError):
                getattr(krn, "get_" + name)(d)


def test_kernel_info_for_sub_device():
    q = _get_queue_or_skip()
    kb = _get_interop_bundle_or_skip(q)
    krn = kb.get_sycl_kernel("add")
    try:
        sub = dpctl.SyclDevice("opencl:cpu").create_sub_devices(partition=2)[0]
    except (dpctl.SyclDeviceCreationError, dpctl.SyclSubDeviceCreationError):
        pytest.skip("Could not create an OpenCL CPU sub-device")
    with pytest.raises(ValueError, match=re.escape(sub.name)):
        krn.get_work_group_size(sub)


def test_join_different_interop_bundles():
    q = _get_queue_or_skip()
    kb1 = _get_interop_bundle_or_skip(q)
    kb2 = _get_interop_bundle_or_skip(
        q, "local_accessor_kernel_inttys_fp32.spv"
    )
    joined = dpc.join([kb1, kb2])
    assert joined.has_sycl_kernel("add")
    if q.sycl_device.backend == dpctl.backend_type.level_zero:
        with pytest.raises(ValueError, match="more than one device image"):
            joined.get_sycl_kernel("add")
        return
    assert isinstance(joined.get_sycl_kernel("add"), dpc.SyclKernel)


def test_join_interop_bundle_with_application_bundle():
    q = _get_queue_or_skip()
    app = dpc.get_kernel_bundle(q)
    kids = app.get_kernel_ids()
    if not kids:
        pytest.skip("No kernel ids in the application kernel bundle")
    joined = dpc.join([_get_interop_bundle_or_skip(q), app])
    assert isinstance(joined.get_kernel(kids[0]), dpc.SyclKernel)


def test_join_sycl_source_with_interop_bundle():
    q = _get_queue_or_skip()
    src = _get_sycl_source_bundle_or_skip(q)
    with pytest.raises(ValueError):
        dpc.join([src, _get_interop_bundle_or_skip(q)])
    other = _get_sycl_source_bundle_or_skip(q, "bundle_state_other_kernel")
    joined = dpc.join([src, other])
    for name in ["bundle_state_test_kernel", "bundle_state_other_kernel"]:
        assert isinstance(joined.get_sycl_kernel(name), dpc.SyclKernel)


def test_kernel_id_without_ref():
    q = _get_queue_or_skip()
    kid = dpc.SyclKernelId.__new__(dpc.SyclKernelId)
    with pytest.raises(ValueError):
        dpc.is_compatible([kid], q.sycl_device)
    with pytest.raises(ValueError):
        dpc.get_kernel_bundle(q, kernel_ids=[kid])
    with pytest.raises(ValueError):
        dpc.get_kernel_bundle(q).has_kernel(kid)


@pytest.mark.parametrize("state", _STATES)
def test_kernel_bundle_without_ref(state):
    q = _get_queue_or_skip()
    kb = _BUNDLE_TYPES[state]()
    for query in ["backend", "sycl_context", "is_empty"]:
        with pytest.raises(ValueError, match="wraps no kernel bundle"):
            getattr(kb, query)
    with pytest.raises(ValueError, match="wraps no kernel bundle"):
        kb.get_kernel_ids()
    with pytest.raises(ValueError, match="wraps no kernel bundle"):
        kb.get_device_images()
    with pytest.raises(ValueError, match="wraps no kernel bundle"):
        dpc.join([kb])
    valid = dpc.get_kernel_bundle(q, state=state)
    with pytest.raises(ValueError, match="wraps no kernel bundle"):
        dpc.join([valid, kb])
    if state == "input":
        for fn in [dpc.compile, dpc.build]:
            with pytest.raises(ValueError, match="wraps no kernel bundle"):
                fn(kb)
    elif state == "object":
        with pytest.raises(ValueError, match="wraps no kernel bundle"):
            dpc.link(kb)
    else:
        kids = valid.get_kernel_ids()
        if kids:
            with pytest.raises(ValueError, match="wraps no kernel bundle"):
                kb.get_kernel(kids[0])


@pytest.mark.parametrize("state", ["input", "object"])
def test_cpython_api_kernel_bundle(state):
    q = _get_queue_or_skip()
    kb = dpc.get_kernel_bundle(q, state=state)
    cls = type(kb).__name__
    get_ref = _get_capi_fn(
        f"{cls}_GetKernelBundleRef",
        f"DPCTL{cls}Ref (struct Py{cls}Object *)".encode(),
        ctypes.c_void_p,
        ctypes.py_object,
    )
    make = _get_capi_fn(
        f"{cls}_Make",
        f"struct Py{cls}Object *(DPCTL{cls}Ref)".encode(),
        ctypes.py_object,
        ctypes.c_void_p,
    )
    assert get_ref(kb) == kb.addressof_ref()
    kb2 = make(kb.addressof_ref())
    assert type(kb2) is type(kb)
    assert kb2.addressof_ref() != kb.addressof_ref()
    assert kb2.sycl_context == kb.sycl_context


def test_cpython_api_kernel_id():
    q = _get_queue_or_skip()
    kid = _get_kernel_ids_or_skip(q)[0]
    get_ref = _get_capi_fn(
        "SyclKernelId_GetKernelIdRef",
        b"DPCTLSyclKernelIdRef (struct PySyclKernelIdObject *)",
        ctypes.c_void_p,
        ctypes.py_object,
    )
    make = _get_capi_fn(
        "SyclKernelId_Make",
        b"struct PySyclKernelIdObject *(DPCTLSyclKernelIdRef)",
        ctypes.py_object,
        ctypes.c_void_p,
    )
    assert get_ref(kid) == kid.addressof_ref()
    assert make(kid.addressof_ref()) == kid


def test_kernel_bundle_types():
    for cls in _BUNDLE_TYPES.values():
        assert issubclass(cls, dpc._compiler._SyclKernelBundleBase)
    assert not issubclass(dpc.SyclInputKernelBundle, dpc.SyclKernelBundle)
    assert not issubclass(dpc.SyclObjectKernelBundle, dpc.SyclKernelBundle)
