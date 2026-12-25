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

"""Defines unit test cases for kernel submission to a sycl::queue."""

import ctypes
import os
import threading

import numpy as np
import pytest

import dpctl
import dpctl.compiler as dpc
import dpctl.memory as dpm
from dpctl._sycl_queue import kernel_arg_type

from .helper import get_spirv_queue_or_skip


@pytest.mark.parametrize(
    "ctype_str,dtype,ctypes_ctor",
    [
        ("short", np.dtype("i2"), ctypes.c_short),
        ("int", np.dtype("i4"), ctypes.c_int),
        ("unsigned int", np.dtype("u4"), ctypes.c_uint),
        ("long", np.dtype(np.longlong), ctypes.c_longlong),
        ("unsigned long", np.dtype(np.ulonglong), ctypes.c_ulonglong),
        ("float", np.dtype("f4"), ctypes.c_float),
        ("double", np.dtype("f8"), ctypes.c_double),
    ],
)
@pytest.mark.unsupported_on_acpp
def test_create_kernel_bundle_from_source(ctype_str, dtype, ctypes_ctor):
    try:
        q = dpctl.SyclQueue("opencl", property="enable_profiling")
    except dpctl.SyclQueueCreationError:
        pytest.skip("OpenCL queue could not be created")
    if dtype == np.dtype("f8") and q.sycl_device.has_aspect_fp64 is False:
        pytest.skip(
            "Device does not support double precision floating point type"
        )
    # OpenCL conventions for indexing global_id is opposite to
    # that of SYCL (and DPCTL)
    oclSrc = (
        "kernel void axpy("
        "   global " + ctype_str + " *a, global " + ctype_str + " *b,"
        "   global " + ctype_str + " *c, " + ctype_str + " d) {"
        "   size_t index = get_global_id(0);"
        "   c[index] = d * a[index] + b[index];"
        "}"
    )
    kb = dpc.create_kernel_bundle_from_source(q, oclSrc)
    axpyKernel = kb.get_sycl_kernel("axpy")

    n_elems = 1024 * 512
    lws = 128
    if dtype.kind in "ui":
        n_elems = min(n_elems, np.iinfo(dtype).max)
        n_elems = (n_elems // lws) * lws
    a = np.arange(n_elems, dtype=dtype)
    b = np.arange(n_elems, stop=0, step=-1, dtype=dtype)
    c = np.zeros(n_elems, dtype=dtype)

    a_usm = dpm.MemoryUSMDevice(a.nbytes, queue=q)
    b_usm = dpm.MemoryUSMDevice(b.nbytes, queue=q)
    c_usm = dpm.MemoryUSMDevice(c.nbytes, queue=q)

    ev1 = q.memcpy_async(dest=a_usm, src=a, count=a.nbytes)
    ev2 = q.memcpy_async(dest=b_usm, src=b, count=b.nbytes)

    dpctl.SyclEvent.wait_for([ev1, ev2])

    d = 2
    args = [a_usm, b_usm, c_usm, ctypes_ctor(d)]

    assert n_elems % lws == 0

    for r in (
        [
            n_elems,
        ],
        [2, n_elems],
        [2, 2, n_elems],
    ):
        c_usm.memset()
        timer = dpctl.SyclTimer()
        with timer(q):
            q.submit(axpyKernel, args, r).wait()
            ref_c = a * np.array(d, dtype=dtype) + b
        host_dt, device_dt = timer.dt
        assert type(host_dt) is float and type(device_dt) is float
        q.memcpy(c, c_usm, c.nbytes)
        assert np.allclose(c, ref_c), f"Failed for {r}"

    for gr, lr in (
        (
            [
                n_elems,
            ],
            [lws],
        ),
        ([2, n_elems], [2, lws // 2]),
        ([2, 2, n_elems], [2, 2, lws // 4]),
    ):
        c_usm.memset()
        timer = dpctl.SyclTimer()
        with timer(q):
            q.submit(axpyKernel, args, gr, lr, [dpctl.SyclEvent()]).wait()
            ref_c = a * np.array(d, dtype=dtype) + b
        host_dt, device_dt = timer.dt
        assert type(host_dt) is float and type(device_dt) is float
        q.memcpy(c, c_usm, c.nbytes)
        assert np.allclose(c, ref_c), f"Failed for {gr}, {lr}"


@pytest.mark.unsupported_on_acpp
def test_submit_async():
    try:
        q = dpctl.SyclQueue("opencl")
    except dpctl.SyclQueueCreationError:
        pytest.skip("OpenCL queue could not be created")
    oclSrc = (
        "kernel void kern1("
        "   global unsigned int *res_base, ulong res_off, unsigned int mod) {"
        "   size_t unused_sum = 0;"
        "   size_t i = 0; "
        "   for (i = 0; i < 4000; i++) { "
        "       unused_sum += i;"
        "   } "
        "   global unsigned int *res = res_base + (size_t)res_off;"
        "   size_t index = get_global_id(0);"
        "   int ri = (index % mod);"
        "   res[index] = (ri * ri) % mod;"
        "}"
        " "
        "kernel void kern2("
        "   global unsigned int *res_base, ulong res_off, unsigned int mod) {"
        "   size_t unused_sum = 0;"
        "   size_t i = 0; "
        "   for (i = 0; i < 4000; i++) { "
        "       unused_sum += i;"
        "   } "
        "   global unsigned int *res = res_base + (size_t)res_off;"
        "   size_t index = get_global_id(0);"
        "   int ri = (index % mod);"
        "   int ri2 = (ri * ri) % mod;"
        "   res[index] = (ri2 * ri) % mod;"
        "}"
        " "
        "kernel void kern3("
        "   global unsigned int *res_base, ulong res_off,"
        "   global unsigned int *arg1_base, ulong arg1_off,"
        "   global unsigned int *arg2_base, ulong arg2_off)"
        "{"
        "   global unsigned int *res = res_base + (size_t)res_off;"
        "   global unsigned int *arg1 = arg1_base + (size_t)arg1_off;"
        "   global unsigned int *arg2 = arg2_base + (size_t)arg2_off;"
        "   size_t index = get_global_id(0);"
        "   size_t i = 0; "
        "   size_t unused_sum = 0;"
        "   for (i = 0; i < 4000; i++) { "
        "       unused_sum += i;"
        "   } "
        "   res[index] = "
        "      (arg1[index] < arg2[index]) ? arg1[index] : arg2[index];"
        "}"
    )
    kb = dpc.create_kernel_bundle_from_source(q, oclSrc)
    kern1Kernel = kb.get_sycl_kernel("kern1")
    kern2Kernel = kb.get_sycl_kernel("kern2")
    kern3Kernel = kb.get_sycl_kernel("kern3")

    assert isinstance(kern1Kernel, dpc.SyclKernel)
    assert isinstance(kern2Kernel, dpc.SyclKernel)
    assert isinstance(kern2Kernel, dpc.SyclKernel)

    status_complete = dpctl.event_status_type.complete

    # choose input size based on capability of the device
    f = q.sycl_device.max_work_group_size
    n = f * 1024
    n_alloc = 4 * n

    x = np.empty((3, n_alloc), dtype="u4")
    x_usm = dpm.MemoryUSMDevice(x.nbytes, queue=q)

    e1 = q.memcpy_async(dest=x_usm, src=x, count=x.nbytes)

    p1, p2 = 17, 27

    async_detected = False
    for attempt in range(5):
        e1 = q.submit_async(
            kern1Kernel,
            [
                x_usm,
                ctypes.c_ulonglong(0),
                ctypes.c_uint(p1),
            ],
            [
                n,
            ],
            None,
            [e1],
        )
        e2 = q.submit_async(
            kern2Kernel,
            [
                x_usm,
                ctypes.c_ulonglong(n_alloc),
                ctypes.c_uint(p2),
            ],
            [
                n,
            ],
            None,
            [e1],
        )
        e3 = q.submit_async(
            kern3Kernel,
            [
                x_usm,
                ctypes.c_ulonglong(2 * n_alloc),
                x_usm,
                ctypes.c_ulonglong(0),
                x_usm,
                ctypes.c_ulonglong(n_alloc),
            ],
            [
                n,
            ],
            None,
            [e1, e2],
        )
        e3_st = e3.execution_status
        e2_st = e2.execution_status
        e1_st = e1.execution_status
        q.keep_args_alive([x_usm], [e1, e2, e3])
        are_complete = [
            e == status_complete
            for e in (
                e1_st,
                e2_st,
                e3_st,
            )
        ]
        e3.wait()
        if not all(are_complete):
            async_detected = True
            break
        else:
            n = n * (1 if attempt % 2 == 0 else 2)
            if n > n_alloc:
                break

    assert async_detected, "No evidence of async submission detected, unlucky?"
    q.memcpy(dest=x, src=x_usm, count=x.nbytes)
    x_ref = np.empty((3, n), dtype="u4")
    for i in range(n):
        x_ref[0, i] = (i * i) % p1
        x_ref[1, i] = (i * i * i) % p2
        x_ref[2, i] = min(x_ref[0, i], x_ref[1, i])
    assert np.array_equal(x[:, :n], x_ref[:, :n])


def _check_kernel_arg_type_instance(kati):
    assert isinstance(kati.name, str)
    assert isinstance(kati.value, int)
    assert isinstance(repr(kati), str)
    assert isinstance(str(kati), str)


def test_kernel_arg_type():
    """
    Check that enum values for kernel_arg_type start at 0,
    as numba_dpex expects. The next enumerated type must
    have next value.
    """
    assert isinstance(kernel_arg_type.__name__, str)
    assert isinstance(repr(kernel_arg_type), str)
    assert isinstance(str(kernel_arg_type), str)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_int8)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_uint8)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_int16)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_uint16)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_int32)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_uint32)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_int64)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_uint64)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_float32)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_float64)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_void_ptr)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_local_accessor)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_work_group_memory)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_raw_kernel_arg)
    _check_kernel_arg_type_instance(kernel_arg_type.dpctl_bytes16)


def get_spirv_abspath(fn):
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    spirv_file = os.path.join(curr_dir, "input_files", fn)
    return spirv_file


# the process for generating the .spv files in this test is documented in
# libsyclinterface/tests/test_sycl_queue_submit_local_accessor_arg.cpp
# in a comment starting on line 123
@pytest.mark.unsupported_on_acpp
def test_submit_local_accessor_arg():
    try:
        q = dpctl.SyclQueue("level_zero")
    except dpctl.SyclQueueCreationError:
        pytest.skip("Level Zero queue could not be created")
    fn = get_spirv_abspath("local_accessor_kernel_inttys_fp32.spv")
    with open(fn, "br") as f:
        spirv_bytes = f.read()
    kb = dpc.create_kernel_bundle_from_spirv(q, spirv_bytes)
    krn = kb.get_sycl_kernel("_ZTS14SyclKernel_SLMIlE")
    lws = 32
    gws = lws * 10
    x = np.ones(gws, dtype="i8")
    res = np.empty_like(x)
    x_usm = dpm.MemoryUSMDevice(x.nbytes, queue=q)
    q.memcpy(dest=x_usm, src=x, count=x.nbytes)
    try:
        e = q.submit(
            krn,
            [x_usm, dpctl.LocalAccessor("i8", (lws,))],
            [gws],
            [lws],
        )
        e.wait()
    except dpctl._sycl_queue.SyclKernelSubmitError:
        pytest.skip(f"Kernel submission failed for device {q.sycl_device}")
    q.memcpy(dest=res, src=x_usm, count=x.nbytes)
    expected = np.arange(1, x.size + 1, dtype=x.dtype) * (2 * lws)
    assert np.all(res == expected)

    assert krn.num_args == 2
    la = dpctl.LocalAccessor("i8", (lws,))
    with pytest.raises(ValueError):
        q.submit_async(krn, [x_usm], [gws], [lws])
    with pytest.raises(ValueError, match="LocalAccessor"):
        q.submit_async(krn, [x_usm, la, x_usm], [gws], [lws])


_local_accessor_sycl_source = """
#include <sycl/sycl.hpp>

namespace syclext = sycl::ext::oneapi;
namespace syclexp = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXTERNAL
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void reverse_in_group(sycl::local_accessor<int, 1> lmem, int *x, int scale) {
    auto item = syclext::this_work_item::get_nd_item<1>();
    size_t lid = item.get_local_linear_id();
    size_t lws = item.get_local_range(0);
    lmem[lid] = x[item.get_global_linear_id()];
    sycl::group_barrier(item.get_group());
    x[item.get_global_linear_id()] = scale * lmem[lws - 1 - lid];
}
"""


@pytest.mark.parametrize("backend", ["opencl", "level_zero"])
def test_submit_local_accessor_arg_sycl_source(backend):
    try:
        q = dpctl.SyclQueue(backend)
    except dpctl.SyclQueueCreationError:
        pytest.skip(f"No {backend} queue is available")
    if not dpc.is_sycl_source_compilation_available():
        pytest.skip("SYCL source compilation extension not available")
    if not q.get_sycl_device().can_compile("sycl"):
        pytest.skip("SYCL source compilation not supported")
    kb = dpc.create_kernel_bundle_from_sycl_source(
        q, _local_accessor_sycl_source
    )
    krn = kb.get_sycl_kernel("reverse_in_group")

    lws = 16
    gws = lws * 4
    x = np.arange(gws, dtype="i4")
    x_usm = dpm.MemoryUSMDevice(x.nbytes, queue=q)
    la = dpctl.LocalAccessor("i4", (lws,))
    q.memcpy(dest=x_usm, src=x, count=x.nbytes)
    q.submit(krn, [la, x_usm, ctypes.c_int(3)], [gws], [lws]).wait()
    res = np.empty_like(x)
    q.memcpy(dest=res, src=x_usm, count=x.nbytes)
    expected = 3 * x.reshape(-1, lws)[:, ::-1].ravel()
    assert np.array_equal(res, expected)

    # the local accessor is 4 of the 6 arguments
    assert krn.num_args == 6
    with pytest.raises(ValueError, match="LocalAccessor"):
        q.submit_async(krn, [la, x_usm], [gws], [lws])
    # within what a LocalAccessor may stand for, so not checked by dpctl; the
    # backend rejects the extra argument
    with pytest.raises(dpctl.SyclKernelSubmitError):
        q.submit_async(
            krn,
            [la, x_usm, ctypes.c_int(3), ctypes.c_int(3)],
            [gws],
            [lws],
        )


_fill_sycl_source = """
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXTERNAL
SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void fill(int *x, int v) {
    auto it = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
    x[it.get_global_linear_id()] = v;
}
"""


@pytest.mark.parametrize("backend", ["opencl", "level_zero"])
def test_submit_wrong_number_of_args_sycl_source(backend):
    try:
        q = dpctl.SyclQueue(backend)
    except dpctl.SyclQueueCreationError:
        pytest.skip(f"No {backend} queue is available")
    if not dpc.is_sycl_source_compilation_available():
        pytest.skip("SYCL source compilation extension not available")
    if not q.get_sycl_device().can_compile("sycl"):
        pytest.skip("SYCL source compilation not supported")
    krn = dpc.create_kernel_bundle_from_sycl_source(
        q, _fill_sycl_source
    ).get_sycl_kernel("fill")
    assert krn.num_args == 2

    x_usm = dpm.MemoryUSMDevice(64 * 4, queue=q)
    with pytest.raises(ValueError):
        q.submit_async(krn, [x_usm], [64], [16])
    with pytest.raises(ValueError):
        q.submit_async(
            krn, [x_usm, ctypes.c_int(1), ctypes.c_int(2)], [64], [16]
        )
    q.submit(krn, [x_usm, ctypes.c_int(7)], [64], [16]).wait()
    res = np.empty(64, dtype="i4")
    q.memcpy(dest=res, src=x_usm, count=res.nbytes)
    assert np.all(res == 7)


@pytest.mark.unsupported_on_acpp
def test_submit_wrong_number_of_args():
    q = get_spirv_queue_or_skip()
    fn = get_spirv_abspath("multi_kernel.spv")
    with open(fn, "br") as f:
        spirv_bytes = f.read()
    kb = dpc.create_kernel_bundle_from_spirv(q, spirv_bytes)
    krn = kb.get_sycl_kernel("axpy")
    assert krn.num_args == 4

    n = 16
    x_usm = dpm.MemoryUSMDevice(n * 4, queue=q)

    with pytest.raises(ValueError):
        q.submit(krn, [x_usm, x_usm, x_usm], [n])
    with pytest.raises(ValueError):
        q.submit_async(
            krn,
            [x_usm, x_usm, x_usm, ctypes.c_int(2), ctypes.c_int(3)],
            [n],
        )


# The kernel in local-accessor-free-function-kernel.spv was generated with
# `icpx -fsycl -save-offload-code=<dir>` (DPC++ 2026.2) from:
#
# #include <sycl/sycl.hpp>
#
# namespace syclexp = sycl::ext::oneapi::experimental;
# namespace syclext = sycl::ext::oneapi;
#
# extern "C" SYCL_EXTERNAL
# SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
# void local_accessor_kernel(sycl::local_accessor<int, 1> lmem, int *x) {
#     auto item = syclext::this_work_item::get_nd_item<1>();
#     size_t lid = item.get_local_linear_id();
#     lmem[lid] = x[item.get_global_linear_id()];
#     sycl::group_barrier(item.get_group());
#     x[item.get_global_linear_id()] =
#         lmem[item.get_local_range(0) - 1 - lid];
# }
#
# int main() { return 0; }
@pytest.mark.unsupported_on_acpp
def test_submit_local_accessor_arg_spirv_from_sycl():
    q = get_spirv_queue_or_skip()
    fn = get_spirv_abspath("local-accessor-free-function-kernel.spv")
    with open(fn, "br") as f:
        spirv_bytes = f.read()
    kb = dpc.create_kernel_bundle_from_spirv(q, spirv_bytes)
    krn = kb.get_sycl_kernel("__sycl_kernel_local_accessor_kernel")
    # the local accessor is the pointer, access range, memory range and
    # offset in this SPIR-V
    assert krn.num_args == 5

    lws = 16
    gws = lws * 4
    x = np.arange(gws, dtype="i4")
    x_usm = dpm.MemoryUSMDevice(x.nbytes, queue=q)
    q.memcpy(dest=x_usm, src=x, count=x.nbytes)
    la = dpctl.LocalAccessor("i4", (lws,))
    with pytest.raises(ValueError, match="LocalAccessor"):
        q.submit_async(krn, [la], [gws], [lws])
    with pytest.raises(ValueError) as e:
        q.submit_async(krn, [x_usm], [gws], [lws])
    assert "LocalAccessor" not in str(e.value)

    sz = ctypes.c_size_t
    q.submit(krn, [la, sz(lws), sz(lws), sz(0), x_usm], [gws], [lws]).wait()
    res = np.empty_like(x)
    q.memcpy(dest=res, src=x_usm, count=x.nbytes)
    assert np.array_equal(res, x.reshape(-1, lws)[:, ::-1].ravel())


@pytest.mark.unsupported_on_acpp
def test_submit_wrong_number_of_args_opencl_source():
    try:
        q = dpctl.SyclQueue("opencl")
    except dpctl.SyclQueueCreationError:
        pytest.skip("OpenCL queue could not be created")
    kb = dpc.create_kernel_bundle_from_source(
        q, "kernel void set(global int *a, int v) { a[0] = v; }"
    )
    krn = kb.get_sycl_kernel("set")
    assert krn.num_args == 2

    x_usm = dpm.MemoryUSMDevice(4, queue=q)
    with pytest.raises(ValueError):
        q.submit_async(krn, [x_usm], [1])
    with pytest.raises(ValueError):
        q.submit_async(krn, [x_usm, ctypes.c_int(1), ctypes.c_int(2)], [1])


@pytest.mark.unsupported_on_acpp
def test_submit_async_args_changed_by_other_thread():
    try:
        # in order, so that the kernels do not write x_usm at the same time
        q = dpctl.SyclQueue("opencl", property="in_order")
    except dpctl.SyclQueueCreationError:
        pytest.skip("OpenCL queue could not be created")
    kb = dpc.create_kernel_bundle_from_source(
        q, "kernel void set(global int *a, int v) { a[0] = v; }"
    )
    krn = kb.get_sycl_kernel("set")
    x_usm = dpm.MemoryUSMDevice(4, queue=q)
    args = [x_usm, ctypes.c_int(1)]
    more_args = [ctypes.c_int(2)] * 64
    stop = threading.Event()

    def change_args():
        while not stop.is_set():
            args.extend(more_args)
            del args[2:]

    t = threading.Thread(target=change_args)
    t.start()
    try:
        # on a free-threaded build, the arguments are read while the other
        # thread changes the list
        for i in range(1000):
            try:
                q.submit_async(krn, args, [1])
            except ValueError:
                # submitted while the other thread had added arguments
                pass
            if i % 100 == 0:
                q.wait()
    finally:
        stop.set()
        t.join()
    q.wait()
