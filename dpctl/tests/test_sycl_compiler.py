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

"""Defines unit test cases for the SyclKernelBundle and SyclKernel classes"""

import os

import numpy as np
import pytest

import dpctl
import dpctl.compiler as dpc
import dpctl.memory as dpm
from dpctl.compiler.utils import parse_spirv_specializations


def _get_opencl_queue_or_skip():
    try:
        return dpctl.SyclQueue("opencl")
    except dpctl.SyclQueueCreationError:
        pytest.skip("No OpenCL queue is available")


def _get_level_zero_queue_or_skip():
    try:
        return dpctl.SyclQueue("level_zero")
    except dpctl.SyclQueueCreationError:
        pytest.skip("No Level Zero queue is available")


def _skip_if_no_sycl_source_compilation(q):
    if not dpc.is_sycl_source_compilation_available():
        pytest.skip("SYCL source compilation extension not available")
    if not q.get_sycl_device().can_compile("sycl"):
        pytest.skip("SYCL source compilation not supported")


def get_spirv_abspath(fn):
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    spirv_file = os.path.join(curr_dir, "input_files", fn)
    return spirv_file


def _check_cpython_api_SyclKernelBundle_GetKernelBundleRef(kb):
    """Checks Cython-generated C-API function
    `SyclKernelBundle_GetKernelBundleRef` defined in _compiler.pyx"""
    import ctypes
    import sys

    assert type(kb) is dpc.SyclKernelBundle
    mod = sys.modules[kb.__class__.__module__]
    # get capsule storing SyclKernelBundle_GetKernelBundleRef function ptr
    kb_ref_fn_cap = mod.__pyx_capi__["SyclKernelBundle_GetKernelBundleRef"]
    # construct Python callable to invoke "SyclKernelBundle_GetKernelBundleRef"
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    kb_ref_fn_ptr = cap_ptr_fn(
        kb_ref_fn_cap,
        b"DPCTLSyclKernelBundleRef (struct PySyclKernelBundleObject *)",
    )
    # PYFUNCTYPE(result_type, *arg_types)
    callable_maker = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object)
    get_kernel_bundle_ref_fn = callable_maker(kb_ref_fn_ptr)

    r2 = kb.addressof_ref()
    r1 = get_kernel_bundle_ref_fn(kb)
    assert r1 == r2


def _check_cpython_api_SyclKernelBundle_Make(kb):
    """Checks Cython-generated C-API function
    `SyclKernelBundle_Make` defined in _compiler.pyx"""
    import ctypes
    import sys

    assert type(kb) is dpc.SyclKernelBundle
    mod = sys.modules[kb.__class__.__module__]
    # get capsule storing SyclKernelBundle_Make function ptr
    make_kb_fn_cap = mod.__pyx_capi__["SyclKernelBundle_Make"]
    # construct Python callable to invoke "SyclKernelBundle_Make"
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    make_kb_fn_ptr = cap_ptr_fn(
        make_kb_fn_cap,
        b"struct PySyclKernelBundleObject *(DPCTLSyclKernelBundleRef)",
    )
    # PYFUNCTYPE(result_type, *arg_types)
    callable_maker = ctypes.PYFUNCTYPE(ctypes.py_object, ctypes.c_void_p)
    make_kb_fn = callable_maker(make_kb_fn_ptr)

    kb2 = make_kb_fn(kb.addressof_ref())
    assert kb2.has_sycl_kernel("add")
    assert kb2.has_sycl_kernel("axpy")
    return kb2


def _check_cpython_api_SyclKernel_GetKernelRef(krn):
    """Checks Cython-generated C-API function
    `SyclKernel_GetKernelRef` defined in _compiler.pyx"""
    import ctypes
    import sys

    assert type(krn) is dpc.SyclKernel
    mod = sys.modules[krn.__class__.__module__]
    # get capsule storing SyclKernel_GetKernelRef function ptr
    k_ref_fn_cap = mod.__pyx_capi__["SyclKernel_GetKernelRef"]
    # construct Python callable to invoke "SyclKernel_GetKernelRef"
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    k_ref_fn_ptr = cap_ptr_fn(
        k_ref_fn_cap, b"DPCTLSyclKernelRef (struct PySyclKernelObject *)"
    )
    # PYFUNCTYPE(result_type, *arg_types)
    callable_maker = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object)
    get_kernel_ref_fn = callable_maker(k_ref_fn_ptr)

    r2 = krn.addressof_ref()
    r1 = get_kernel_ref_fn(krn)
    assert r1 == r2


def _check_cpython_api_SyclKernel_Make(krn):
    """Checks Cython-generated C-API function
    `SyclKernel_Make` defined in _compiler.pyx"""
    import ctypes
    import sys

    assert type(krn) is dpc.SyclKernel
    mod = sys.modules[krn.__class__.__module__]
    # get capsule storing SyclKernel_Make function ptr
    k_make_fn_cap = mod.__pyx_capi__["SyclKernel_Make"]
    # construct Python callable to invoke "SyclKernel_Make"
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    k_make_fn_ptr = cap_ptr_fn(
        k_make_fn_cap,
        b"struct PySyclKernelObject *(DPCTLSyclKernelRef, char const *)",
    )
    # PYFUNCTYPE(result_type, *arg_types)
    callable_maker = ctypes.PYFUNCTYPE(
        ctypes.py_object, ctypes.c_void_p, ctypes.c_void_p
    )
    make_kernel_fn = callable_maker(k_make_fn_ptr)

    k2 = make_kernel_fn(
        krn.addressof_ref(), bytes(krn.get_function_name(), "utf-8")
    )
    assert krn.get_function_name() == k2.get_function_name()
    assert krn.get_num_args() == k2.get_num_args()
    assert krn.get_work_group_size() == k2.get_work_group_size()

    k3 = make_kernel_fn(krn.addressof_ref(), ctypes.c_void_p(None))
    assert k3.get_function_name() == "default_name"
    assert krn.get_num_args() == k3.get_num_args()
    assert krn.get_work_group_size() == k3.get_work_group_size()


def _check_multi_kernel_bundle(kb):
    assert type(kb) is dpc.SyclKernelBundle

    assert type(kb.addressof_ref()) is int
    assert kb.has_sycl_kernel("add")
    assert kb.has_sycl_kernel("axpy")

    addKernel = kb.get_sycl_kernel("add")
    axpyKernel = kb.get_sycl_kernel("axpy")

    assert "add" == addKernel.get_function_name()
    assert "axpy" == axpyKernel.get_function_name()
    assert 3 == addKernel.get_num_args()
    assert 4 == axpyKernel.get_num_args()
    assert type(addKernel.addressof_ref()) is int
    assert type(axpyKernel.addressof_ref()) is int

    for krn in [addKernel, axpyKernel]:
        _check_cpython_api_SyclKernel_GetKernelRef(krn)
        _check_cpython_api_SyclKernel_Make(krn)

        na = krn.num_args
        assert na == krn.get_num_args()
        wgsz = krn.get_work_group_size()
        assert type(wgsz) is int
        pwgszm = krn.get_preferred_work_group_size_multiple()
        assert type(pwgszm) is int
        pmsz = krn.get_private_mem_size()
        assert type(pmsz) is int
        vmnsg = krn.get_max_num_sub_groups()
        assert type(vmnsg) is int
        v = krn.get_max_sub_group_size()
        assert type(v) is int
        cmnsg = krn.get_compile_num_sub_groups()
        assert type(cmnsg) is int
        cmsgsz = krn.get_compile_sub_group_size()
        assert type(cmsgsz) is int

    _check_cpython_api_SyclKernelBundle_GetKernelBundleRef(kb)
    kb2 = _check_cpython_api_SyclKernelBundle_Make(kb)
    assert kb2.has_sycl_kernel("add")
    assert kb2.has_sycl_kernel("axpy")


@pytest.mark.unsupported_on_acpp
def test_create_kernel_bundle_from_source_ocl():
    oclSrc = "                                                             \
    kernel void add(global int* a, global int* b, global int* c) {         \
        size_t index = get_global_id(0);                                   \
        c[index] = a[index] + b[index];                                    \
    }                                                                      \
    kernel void axpy(global int* a, global int* b, global int* c, int d) { \
        size_t index = get_global_id(0);                                   \
        c[index] = a[index] + d*b[index];                                  \
    }"
    q = _get_opencl_queue_or_skip()
    kb = dpc.create_kernel_bundle_from_source(q, oclSrc)
    _check_multi_kernel_bundle(kb)


@pytest.mark.unsupported_on_acpp
def test_get_sycl_kernel_undefined_name():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")
    spirv_file = get_spirv_abspath("multi_kernel.spv")
    with open(spirv_file, "rb") as fin:
        spirv = fin.read()
    kb = dpc.create_kernel_bundle_from_spirv(q, spirv)

    assert not kb.has_sycl_kernel("no_such_kernel")
    with pytest.raises(ValueError):
        kb.get_sycl_kernel("no_such_kernel")


@pytest.mark.unsupported_on_acpp
def test_create_kernel_bundle_from_spirv_ocl():
    q = _get_opencl_queue_or_skip()
    spirv_file = get_spirv_abspath("multi_kernel.spv")
    with open(spirv_file, "rb") as fin:
        spirv = fin.read()
    kb = dpc.create_kernel_bundle_from_spirv(q, spirv)
    _check_multi_kernel_bundle(kb)


@pytest.mark.unsupported_on_acpp
def test_create_kernel_bundle_from_spirv_l0():
    q = _get_level_zero_queue_or_skip()
    spirv_file = get_spirv_abspath("multi_kernel.spv")
    with open(spirv_file, "rb") as fin:
        spirv = fin.read()
    kb = dpc.create_kernel_bundle_from_spirv(q, spirv)
    _check_multi_kernel_bundle(kb)


@pytest.mark.xfail(
    reason="Level Zero backend does not support compilation from source"
)
def test_create_kernel_bundle_from_source_l0():
    q = _get_level_zero_queue_or_skip()
    oclSrc = "                                                             \
    kernel void add(global int* a, global int* b, global int* c) {         \
        size_t index = get_global_id(0);                                   \
        c[index] = a[index] + b[index];                                    \
    }                                                                      \
    kernel void axpy(global int* a, global int* b, global int* c, int d) { \
        size_t index = get_global_id(0);                                   \
        c[index] = a[index] + d*b[index];                                  \
    }"
    kb = dpc.create_kernel_bundle_from_source(q, oclSrc)
    _check_multi_kernel_bundle(kb)


def test_create_kernel_bundle_from_invalid_src_ocl():
    q = _get_opencl_queue_or_skip()
    invalid_oclSrc = "                                                     \
    kernel void add(                                                       \
    }"
    with pytest.raises(dpc.SyclKernelBundleCompilationError):
        dpc.create_kernel_bundle_from_source(q, invalid_oclSrc)


@pytest.mark.unsupported_on_acpp
def test_invalid_src_ocl_reports_build_log():
    q = _get_opencl_queue_or_skip()
    invalid_oclSrc = "kernel void add(global int* a) { a[0] = b; }"
    with pytest.raises(dpc.SyclKernelBundleCompilationError) as e:
        dpc.create_kernel_bundle_from_source(q, invalid_oclSrc)
    assert "Build log:" in str(e.value)


def test_create_kernel_bundle_from_non_contiguous_spirv():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")
    spirv_file = get_spirv_abspath("multi_kernel.spv")
    with open(spirv_file, "rb") as fin:
        spirv = fin.read()
    strided = np.frombuffer(spirv * 2, dtype=np.uint8)[::2]
    with pytest.raises(ValueError):
        dpc.create_kernel_bundle_from_spirv(q, strided)


@pytest.mark.unsupported_on_acpp
def test_create_kernel_bundle_with_spec_const():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")

    spec_id = 0
    sp = dpc.SpecializationConstant(spec_id, "i4", 42)

    spirv_file = get_spirv_abspath("specialization_constant_kernel.spv")
    with open(spirv_file, "br") as spv:
        spv_bytes = spv.read()

    kb = dpc.create_kernel_bundle_from_spirv(q, spv_bytes, specializations=[sp])
    kernel = kb.get_sycl_kernel("_ZTS20BasicSpecConstKernel")

    n = 128
    x = np.ones(n, dtype="i4")
    y = np.zeros_like(x)

    x_usm = dpctl.memory.MemoryUSMDevice(x.nbytes, queue=q)
    y_usm = dpctl.memory.MemoryUSMDevice(y.nbytes, queue=q)

    e1 = q.memcpy_async(x_usm, x, x.nbytes)
    e2 = q.submit(kernel, [x_usm, y_usm], [n], dEvents=[e1])
    e3 = q.memcpy_async(y, y_usm, y.nbytes, [e2])

    q.keep_args_alive([x_usm], [e3])

    e3.wait()

    assert np.all(y == 43)


@pytest.mark.unsupported_on_acpp
def test_create_kernel_bundle_with_composite_spec_const():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")

    # composite specialization constants are separated into individual
    # specialization constants with unique spec_ids
    sp1 = dpc.SpecializationConstant(0, "i4", 10)
    sp2 = dpc.SpecializationConstant(1, "f4", 2.5)
    sp3 = dpc.SpecializationConstant(2, "?", 1)

    spirv_file = get_spirv_abspath("specialization_constant_composite.spv")
    with open(spirv_file, "br") as spv:
        spv_bytes = spv.read()

    kb = dpc.create_kernel_bundle_from_spirv(
        q, spv_bytes, specializations=[sp1, sp2, sp3]
    )
    kernel = kb.get_sycl_kernel("_ZTS21StructSpecConstKernel")

    n = 128
    x = np.ones(n, dtype="f4")
    y = np.zeros_like(x)

    x_usm = dpctl.memory.MemoryUSMDevice(x.nbytes, queue=q)
    y_usm = dpctl.memory.MemoryUSMDevice(y.nbytes, queue=q)

    e1 = q.memcpy_async(x_usm, x, x.nbytes)
    e2 = q.submit(kernel, [x_usm, y_usm], [n], dEvents=[e1])
    e3 = q.memcpy_async(y, y_usm, y.nbytes, [e2])

    q.keep_args_alive([x_usm], [e3])

    e3.wait()

    # 1.0 * 10 + 2.5 = 12.5
    assert np.all(y == 12.5)


def test_create_kernel_bundle_with_bfloat16_spec_const():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")

    factor = ml_dtypes.bfloat16(1.5)
    sp = dpc.SpecializationConstant(0, factor)

    spirv_file = get_spirv_abspath("bfloat16_spec_const_kernel.spv")
    with open(spirv_file, "br") as spv:
        spv_bytes = spv.read()

    kb = dpc.create_kernel_bundle_from_spirv(q, spv_bytes, specializations=[sp])
    kernel = kb.get_sycl_kernel("_ZTS23Bfloat16SpecConstKernel")

    n = 128
    x = np.arange(1, n + 1, dtype="f4")
    y = np.zeros_like(x)

    x_usm = dpctl.memory.MemoryUSMDevice(x.nbytes, queue=q)
    y_usm = dpctl.memory.MemoryUSMDevice(y.nbytes, queue=q)

    e1 = q.memcpy_async(x_usm, x, x.nbytes)
    e2 = q.submit(kernel, [x_usm, y_usm], [n], dEvents=[e1])
    e3 = q.memcpy_async(y, y_usm, y.nbytes, [e2])

    ht_e = q.keep_args_alive([x_usm], [e3])

    e3.wait()
    ht_e.wait()

    assert np.array_equal(y, x * np.float32(factor))


def test_spec_const_from_numpy_dtypes():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    bf16 = dpc.SpecializationConstant(0, ml_dtypes.bfloat16(1.5))
    assert bf16.size == 2
    assert dpc.SpecializationConstant(0, "bfloat16", 1.5) == bf16
    assert dpc.SpecializationConstant(0, ml_dtypes.bfloat16, 1.5) == bf16
    assert dpc.SpecializationConstant(0, np.uint16(0x3FC0)) == bf16

    assert dpc.SpecializationConstant(0, np.int32(42)) == (
        dpc.SpecializationConstant(0, "i4", 42)
    )
    assert dpc.SpecializationConstant(0, np.float32, 2.5) == (
        dpc.SpecializationConstant(0, "f4", 2.5)
    )


def test_spec_const_complex_half():
    complex_half = np.dtype([("real", "f2"), ("imag", "f2")])
    sp = dpc.SpecializationConstant(0, complex_half, (1.0, -2.0))
    assert sp.size == 4
    assert sp == dpc.SpecializationConstant(
        0, np.array([1.0, -2.0], dtype="f2")
    )
    assert sp == dpc.SpecializationConstant(
        0, np.array((1.0, -2.0), dtype=complex_half)[()]
    )


def test_spec_const_complex32():
    ml_dtypes = pytest.importorskip("ml_dtypes", minversion="0.6")
    sp = dpc.SpecializationConstant(0, ml_dtypes.complex32(1 - 2j))
    assert sp.size == 4
    assert sp == dpc.SpecializationConstant(0, "complex32", 1 - 2j)
    assert sp == dpc.SpecializationConstant(
        0, np.array([1.0, -2.0], dtype="f2")
    )


@pytest.mark.parametrize(
    "value,dtype",
    [(True, "?"), (42, "i8"), (2**63, "u8"), (2.5, "f8"), (1 - 2j, "c16")],
)
def test_spec_const_from_python_scalar(value, dtype):
    sp = dpc.SpecializationConstant(0, value)
    assert sp == dpc.SpecializationConstant(0, dtype, value)


def test_spec_const_invalid_dtypes():
    with pytest.raises(TypeError):
        dpc.SpecializationConstant(0, object(), 42)
    with pytest.raises(TypeError):
        dpc.SpecializationConstant(0, "not_a_data_type", 42)
    with pytest.raises(TypeError):
        dpc.SpecializationConstant(0, "U4", "abc")


def test_spirv_specializations_parser_bfloat16():
    spirv_file = get_spirv_abspath("bfloat16_spec_const_kernel.spv")
    with open(spirv_file, "rb") as spv:
        spv_bytes = spv.read()
    spec_consts = parse_spirv_specializations(spv_bytes)
    assert len(spec_consts) == 1
    # the parser reports the 16-bit member of the bfloat16
    assert spec_consts[0].dtype == "u2"
    assert spec_consts[0].itemsize == 2


def test_specialization_constant_addressof_ref():
    sp = dpc.SpecializationConstant(0, "i4", 42)
    ref = sp.addressof_ref()
    assert type(ref) is int
    assert ref != 0

    sp2 = dpc.SpecializationConstant(1, "f4", 3.14)
    ref2 = sp2.addressof_ref()
    assert type(ref2) is int
    assert ref2 != 0
    assert ref != ref2


def test_spirv_specializations_parser():
    spirv_file = get_spirv_abspath("specialization_constant_kernel.spv")
    with open(spirv_file, "rb") as spv:
        spv_bytes = spv.read()
    spec_consts = parse_spirv_specializations(spv_bytes)
    assert len(spec_consts) == 1
    assert spec_consts[0].dtype == "u4"

    spirv_file = get_spirv_abspath("specialization_constant_composite.spv")
    with open(spirv_file, "rb") as spv:
        spv_bytes = spv.read()

    spec_consts = parse_spirv_specializations(spv_bytes)
    assert len(spec_consts) == 3
    spec_const0, spec_const1, spec_const2 = spec_consts
    assert spec_const0.dtype == "u4"
    assert spec_const0.itemsize == 4
    assert spec_const0.name == "unnamed_spec_const_0"
    assert spec_const0.default_value == 1

    assert spec_const1.dtype == "f4"
    assert spec_const1.itemsize == 4
    assert spec_const1.name == "unnamed_spec_const_1"
    assert spec_const1.default_value == 0

    # compiler translates bool to char
    assert spec_const2.dtype == "u1"
    assert spec_const2.itemsize == 1
    assert spec_const2.name == "unnamed_spec_const_2"
    assert spec_const2.default_value == 0


def test_spirv_specializations_parser_no_spec_consts():
    spirv_file = get_spirv_abspath("multi_kernel.spv")
    with open(spirv_file, "rb") as spv:
        spv_bytes = spv.read()
    spec_consts = parse_spirv_specializations(spv_bytes)
    assert not spec_consts


def test_spirv_specializations_parser_invalid_spirv():
    invalid_spv = b"\x00\x01\x02\x03\x04\x05"
    with pytest.raises(ValueError):
        parse_spirv_specializations(invalid_spv)


def test_spec_const_equality():
    sp1 = dpc.SpecializationConstant(0, "i4", 42)
    sp2 = dpc.SpecializationConstant(0, "i4", 42)
    sp3 = dpc.SpecializationConstant(1, "i4", 42)
    sp4 = dpc.SpecializationConstant(0, "f4", 42.0)

    assert sp1 == sp2
    assert sp1 != sp3
    assert sp1 != sp4


@pytest.mark.parametrize(
    "queue_selector", [_get_opencl_queue_or_skip, _get_level_zero_queue_or_skip]
)
def test_create_kernel_bundle_from_sycl_source(queue_selector):
    q = queue_selector()
    _skip_if_no_sycl_source_compilation(q)

    sycl_source = """
    #include <sycl/sycl.hpp>
    #include "math_ops.hpp"
    #include "math_template_ops.hpp"

    namespace syclext = sycl::ext::oneapi::experimental;

    extern "C" SYCL_EXTERNAL
    SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
    void vector_add(int* in1, int* in2, int* out){
        sycl::nd_item<1> item =
                        sycl::ext::oneapi::this_work_item::get_nd_item<1>();
        size_t globalID = item.get_global_linear_id();
        out[globalID] = math_op(in1[globalID],in2[globalID]);
    }

    template<typename T>
    SYCL_EXTERNAL
    SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
    void vector_add_template(T* in1, T* in2, T* out){
        sycl::nd_item<1> item =
                        sycl::ext::oneapi::this_work_item::get_nd_item<1>();
        size_t globalID = item.get_global_linear_id();
        out[globalID] = math_op_template(in1[globalID], in2[globalID]);
    }
    """

    header_content = """
    int math_op(int a, int b){
        return a + b;
    }
    """

    header2_content = """
    template<typename T>
    T math_op_template(T a, T b){
        return a + b;
    }
    """

    prog = dpc.create_kernel_bundle_from_sycl_source(
        q,
        sycl_source,
        headers=[
            ("math_ops.hpp", header_content),
            ("math_template_ops.hpp", header2_content),
        ],
        registered_names=["vector_add_template<int>"],
        copts=["-fno-fast-math"],
    )

    assert type(prog) is dpc.SyclKernelBundle

    assert type(prog.addressof_ref()) is int
    assert prog.has_sycl_kernel("vector_add")
    regularKernel = prog.get_sycl_kernel("vector_add")

    # DPC++ version 2025.1 supports compilation of SYCL template kernels, but
    # does not yet support referencing them with the unmangled name.
    hasTemplateName = prog.has_sycl_kernel("vector_add_template<int>")
    hasMangledName = prog.has_sycl_kernel(
        "_Z33__sycl_kernel_vector_add_templateIiEvPT_S1_S1_"
    )
    assert hasTemplateName or hasMangledName

    if hasTemplateName:
        templateKernel = prog.get_sycl_kernel("vector_add_template<int>")
    else:
        templateKernel = prog.get_sycl_kernel(
            "_Z33__sycl_kernel_vector_add_templateIiEvPT_S1_S1_"
        )

    assert "vector_add" == regularKernel.get_function_name()
    assert type(regularKernel.addressof_ref()) is int
    assert type(templateKernel.addressof_ref()) is int

    for krn in [regularKernel, templateKernel]:
        _check_cpython_api_SyclKernel_GetKernelRef(krn)
        _check_cpython_api_SyclKernel_Make(krn)

        assert 3 == krn.get_num_args()
        na = krn.num_args
        assert na == krn.get_num_args()
        wgsz = krn.get_work_group_size()
        assert type(wgsz) is int
        pwgszm = krn.get_preferred_work_group_size_multiple()
        assert type(pwgszm) is int
        pmsz = krn.get_private_mem_size()
        assert type(pmsz) is int
        vmnsg = krn.get_max_num_sub_groups()
        assert type(vmnsg) is int
        v = krn.get_max_sub_group_size()
        assert type(v) is int
        cmnsg = krn.get_compile_num_sub_groups()
        assert type(cmnsg) is int
        cmsgsz = krn.get_compile_sub_group_size()
        assert type(cmsgsz) is int

    _check_cpython_api_SyclKernelBundle_GetKernelBundleRef(prog)


@pytest.mark.parametrize(
    "queue_selector", [_get_opencl_queue_or_skip, _get_level_zero_queue_or_skip]
)
def test_create_kernel_bundle_from_invalid_src_sycl(queue_selector):
    q = queue_selector()
    _skip_if_no_sycl_source_compilation(q)

    sycl_source = """
    #include <sycl/sycl.hpp>

    namespace syclext = sycl::ext::oneapi::experimental;

    extern "C" SYCL_EXTERNAL
    SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
    void vector_add(int* in1, int* in2, int* out){
        sycl::nd_item<1> item =
                        sycl::ext::oneapi::this_work_item::get_nd_item<1>();
        size_t globalID = item.get_global_linear_id()
        out[globalID] = in1[globalID] + in2[globalID];
    }
    """
    with pytest.raises(
        dpc.SyclKernelBundleCompilationError,
        match="error: expected ';' at end of declaration",
    ):
        dpc.create_kernel_bundle_from_sycl_source(
            q,
            sycl_source,
            headers=[],
            registered_names=[],
            copts=[],
        )


def test_sycl_source_compilation_is_available_returns_bool():
    v = dpc.is_sycl_source_compilation_available()
    assert type(v) is bool


@pytest.mark.parametrize(
    "queue_selector", [_get_opencl_queue_or_skip, _get_level_zero_queue_or_skip]
)
def test_create_kernel_bundle_from_sycl_source_defaults(queue_selector):
    q = queue_selector()
    _skip_if_no_sycl_source_compilation(q)

    sycl_source = """
    #include <sycl/sycl.hpp>

    namespace syclext = sycl::ext::oneapi::experimental;

    extern "C" SYCL_EXTERNAL
    SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
    void vector_add(int* in1, int* in2, int* out){
        sycl::nd_item<1> item =
                        sycl::ext::oneapi::this_work_item::get_nd_item<1>();
        size_t globalID = item.get_global_linear_id();
        out[globalID] = in1[globalID] + in2[globalID];
    }
    """

    prog = dpc.create_kernel_bundle_from_sycl_source(q, sycl_source)

    assert type(prog) is dpc.SyclKernelBundle
    assert prog.has_sycl_kernel("vector_add")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"copts": [1]},
        {"copts": ["-fno-fast-math", None]},
        {"registered_names": [1]},
        {"registered_names": ["vector_add", None]},
        {"headers": [1]},
        {"headers": [("math_ops.hpp",)]},
        {"headers": [("math_ops.hpp", "int f(){return 0;}", "extra")]},
        {"headers": [(1, "int f(){return 0;}")]},
        {"headers": [("math_ops.hpp", 1)]},
    ],
)
def test_create_kernel_bundle_from_sycl_source_bad_args(kwargs):
    q = _get_opencl_queue_or_skip()
    _skip_if_no_sycl_source_compilation(q)

    sycl_source = """
    #include <sycl/sycl.hpp>

    namespace syclext = sycl::ext::oneapi::experimental;

    extern "C" SYCL_EXTERNAL
    SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
    void vector_add(int* in1, int* in2, int* out){
        sycl::nd_item<1> item =
                        sycl::ext::oneapi::this_work_item::get_nd_item<1>();
        size_t globalID = item.get_global_linear_id();
        out[globalID] = in1[globalID] + in2[globalID];
    }
    """

    # Malformed arguments must raise rather than crash, and the C API handles
    # allocated for the argument lists must be released on the way out.
    with pytest.raises(TypeError):
        dpc.create_kernel_bundle_from_sycl_source(q, sycl_source, **kwargs)


@pytest.mark.parametrize(
    "queue_selector", [_get_opencl_queue_or_skip, _get_level_zero_queue_or_skip]
)
def test_sycl_source_vector_add_correctness(queue_selector):
    q = queue_selector()
    _skip_if_no_sycl_source_compilation(q)

    sycl_source = """
    #include <sycl/sycl.hpp>
    #include "math_ops.hpp"

    namespace syclext = sycl::ext::oneapi::experimental;

    extern "C" SYCL_EXTERNAL
    SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclext::nd_range_kernel<1>))
    void vector_add(int* in1, int* in2, int* out){
        sycl::nd_item<1> item =
                        sycl::ext::oneapi::this_work_item::get_nd_item<1>();
        size_t globalID = item.get_global_linear_id();
        out[globalID] = math_op(in1[globalID], in2[globalID]);
    }
    """

    header_content = """
    int math_op(int a, int b){
        return a + b;
    }
    """

    prog = dpc.create_kernel_bundle_from_sycl_source(
        q,
        sycl_source,
        headers=[("math_ops.hpp", header_content)],
        registered_names=[],
        copts=["-fno-fast-math"],
    )

    kernel = prog.get_sycl_kernel("vector_add")

    local_size = 16
    global_size = local_size * 8

    in1 = np.arange(global_size, dtype=np.int32)
    in2 = (np.arange(global_size, dtype=np.int32) * 3 - 7).astype(np.int32)
    out = np.empty(global_size, dtype=np.int32)
    expected = (in1 + in2).astype(np.int32)

    in1_usm = dpm.MemoryUSMDevice(in1.nbytes, queue=q)
    in2_usm = dpm.MemoryUSMDevice(in2.nbytes, queue=q)
    out_usm = dpm.MemoryUSMDevice(out.nbytes, queue=q)

    ev1 = q.memcpy_async(dest=in1_usm, src=in1, count=in1.nbytes)
    ev2 = q.memcpy_async(dest=in2_usm, src=in2, count=in2.nbytes)

    try:
        ev3 = q.submit(
            kernel,
            [in1_usm, in2_usm, out_usm],
            [global_size],
            [local_size],
            dEvents=[ev1, ev2],
        )
    except dpctl._sycl_queue.SyclKernelSubmitError:
        pytest.skip(f"Kernel submission to {q.sycl_device} failed")

    ev4 = q.memcpy_async(dest=out, src=out_usm, count=out.nbytes, dEvents=[ev3])
    ev4.wait()
    assert np.array_equal(out, expected)
