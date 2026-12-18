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

"""Defines unit test cases for the Memory classes in _memory.pyx."""

import numpy as np
import pytest

import dpctl
from dpctl.memory import (
    MemoryUSMDevice,
    MemoryUSMHost,
    MemoryUSMShared,
    as_usm_memory,
)

from .helper import is_adaptivecpp, skip_if_usm_unsupported


class Dummy(MemoryUSMShared):
    """
    Class that exposes ``__sycl_usm_array_interface__`` with
    SYCL context for sycl object, instead of Sycl queue.
    """

    @property
    def __sycl_usm_array_interface(self):
        iface = super().__sycl_usm_array_interface__
        iface["syclob"] = iface["syclobj"].get_sycl_context()
        return iface


def test_memory_create(memory_ctor):
    import sys

    nbytes = 1024
    try:
        queue = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue() failed, skip further testing...")
    skip_if_usm_unsupported(memory_ctor, queue)
    mobj = memory_ctor(nbytes, alignment=64, queue=queue)
    assert mobj.nbytes == nbytes
    assert hasattr(mobj, "__sycl_usm_array_interface__")
    assert len(mobj) == nbytes
    assert mobj.size == nbytes
    assert mobj._context == queue.sycl_context
    assert mobj._queue == queue
    assert mobj.sycl_queue == queue
    assert type(repr(mobj)) is str
    assert type(bytes(mobj)) is bytes
    assert sys.getsizeof(mobj) >= nbytes


def test_memory_create_with_np():
    nbytes = 16384
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue() failed, skip further testing...")
    skip_if_usm_unsupported(MemoryUSMShared, q)
    mobj = dpctl.memory.MemoryUSMShared(np.int64(nbytes))
    assert mobj.nbytes == nbytes
    assert hasattr(mobj, "__sycl_usm_array_interface__")


def _create_memory():
    nbytes = 1024
    try:
        queue = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue() failed, skip further testing...")
    skip_if_usm_unsupported(MemoryUSMShared, queue)
    mobj = MemoryUSMShared(nbytes, alignment=64, queue=queue)
    return mobj


def _skip_if_usm_types_not_reported(q=None):
    """Skip the test unless the device reports the type of a USM allocation.

    AdaptiveCpp's OpenMP backend allocates plain host memory, and reports
    every allocation as USM-host.
    """
    if not is_adaptivecpp():
        return
    try:
        m = MemoryUSMDevice(8) if q is None else MemoryUSMDevice(8, queue=q)
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip("No SYCL device available")
    if m.get_usm_type() != "device":
        pytest.skip("Device does not report distinct USM allocation types")


def _create_host_buf(nbytes):
    ba = bytearray(nbytes)
    for i in range(nbytes):
        ba[i] = (i % 32) + ord("a")
    return ba


def test_memory_without_context():
    _skip_if_usm_types_not_reported()
    mobj = _create_memory()

    # Without context
    assert mobj.get_usm_type() == "shared"
    assert mobj.get_usm_type(syclobj=dpctl.SyclContext()) == "shared"


def test_memory_cpu_context():
    _skip_if_usm_types_not_reported()
    mobj = _create_memory()

    # USM type respective to the context in which
    # memory was created
    usm_type = mobj.get_usm_type()
    assert usm_type == "shared"

    try:
        cpu_queue = dpctl.SyclQueue("cpu")
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue('cpu') failed, skip further testing")
    _skip_if_usm_types_not_reported(cpu_queue)
    # USM type as view from CPU queue
    usm_type = mobj.get_usm_type(cpu_queue)
    # USM type can be unknown if current queue is
    # not in the same SYCL context
    assert usm_type in ["unknown", "shared"]


def test_memory_gpu_context():
    _skip_if_usm_types_not_reported()
    mobj = _create_memory()

    # GPU context
    usm_type = mobj.get_usm_type()
    assert usm_type == "shared"
    try:
        gpu_queue = dpctl.SyclQueue("opencl:gpu")
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue('opencl:gpu') failed, skipping")
    _skip_if_usm_types_not_reported(gpu_queue)
    usm_type = mobj.get_usm_type(gpu_queue)
    assert usm_type in ["unknown", "shared"]


def test_buffer_protocol():
    mobj = _create_memory()
    mv1 = memoryview(mobj)
    mv2 = memoryview(mobj)
    assert mv1 == mv2


def test_copy_host_roundtrip():
    mobj = _create_memory()
    host_src_obj = _create_host_buf(mobj.nbytes)
    mobj.copy_from_host(host_src_obj)
    host_dest_obj = mobj.copy_to_host()
    del mobj
    assert host_src_obj == host_dest_obj


def test_zero_copy():
    _skip_if_usm_types_not_reported()
    mobj = _create_memory()
    mobj2 = type(mobj)(mobj)

    assert mobj2.reference_obj is None
    mobj_data = mobj.__sycl_usm_array_interface__["data"]
    mobj2_data = mobj2.__sycl_usm_array_interface__["data"]
    assert mobj_data == mobj2_data
    # the second entry is a read-only flag
    assert mobj_data[1] is False


def test_pickling(memory_ctor):
    import pickle

    _skip_if_usm_types_not_reported()
    skip_if_usm_unsupported(memory_ctor)
    mobj = memory_ctor(1024, alignment=64)
    host_src_obj = _create_host_buf(mobj.nbytes)
    mobj.copy_from_host(host_src_obj)

    mobj_reconstructed = pickle.loads(pickle.dumps(mobj))
    assert type(mobj) is type(
        mobj_reconstructed
    ), "Pickling should preserve type"
    assert (
        mobj.tobytes() == mobj_reconstructed.tobytes()
    ), "Pickling should preserve buffer content"
    assert (
        mobj._pointer != mobj_reconstructed._pointer
    ), "Pickling/unpickling should be changing pointer"


def test_pickling_reconstructor_invalid_type():
    from dpctl.memory._memory import _to_memory

    with pytest.raises(ValueError):
        _to_memory(bytearray(8), "unknown")


def test_pickling_preserves_queue(memory_ctor):
    import pickle

    aspect = f"usm_{expected_usm_type_str(memory_ctor)}_allocations"
    devs = [
        d for d in dpctl.get_devices() if getattr(d, f"has_aspect_{aspect}")
    ]
    if not devs:
        pytest.skip(f"No SYCL devices with {aspect} available")
    for dev in devs:
        q = dpctl.SyclQueue(dev, property="in_order")
        mobj = memory_ctor(64, queue=q)
        mobj2 = pickle.loads(pickle.dumps(mobj))
        q2 = mobj2.sycl_queue
        assert q2.sycl_device == dev
        assert q2.sycl_context == q.sycl_context
        assert q2.is_in_order


def test_pickling_restores_onto_cached_queue(memory_ctor):
    import pickle

    from dpctl._sycl_queue_manager import get_device_cached_queue

    try:
        dev = dpctl.SyclDevice()
    except dpctl.SyclDeviceCreationError:
        pytest.skip("No SYCL devices available")
    skip_if_usm_unsupported(memory_ctor, dev)
    m0 = memory_ctor(64, queue=dpctl.SyclQueue(dev))
    m1 = memory_ctor(64, queue=dpctl.SyclQueue(dev))
    m2 = pickle.loads(pickle.dumps(m0))
    m3 = pickle.loads(pickle.dumps(m1))
    assert m2.sycl_queue == m3.sycl_queue == get_device_cached_queue(dev)


def test_pickling_non_default_context(memory_ctor):
    import pickle

    _skip_if_usm_types_not_reported()
    try:
        dev = dpctl.SyclDevice()
    except dpctl.SyclDeviceCreationError:
        pytest.skip("No SYCL devices available")
    skip_if_usm_unsupported(memory_ctor, dev)
    ctx = dpctl.SyclContext([dev])
    if ctx == dpctl.SyclContext(dev):
        pytest.skip("Context created from device list is the default context")
    mobj = memory_ctor(64, queue=dpctl.SyclQueue(ctx, dev))
    with pytest.raises(pickle.PicklingError, match="SyclQueue"):
        pickle.dumps(mobj)


def test_pickling_reconstructor_without_queue(memory_ctor):
    from dpctl.memory._memory import _to_memory

    try:
        dev = dpctl.SyclDevice()
    except dpctl.SyclDeviceCreationError:
        pytest.skip("No SYCL devices available")
    skip_if_usm_unsupported(memory_ctor, dev)
    usm_type = expected_usm_type_str(memory_ctor)
    mobj = _to_memory(bytearray(b"abcdefgh"), usm_type)
    assert type(mobj) is memory_ctor
    assert mobj.sycl_device == dev
    assert mobj.tobytes() == b"abcdefgh"


@pytest.fixture(params=[MemoryUSMShared, MemoryUSMDevice, MemoryUSMHost])
def memory_ctor(request):
    return request.param


def expected_usm_type_str(ctor):
    mapping = {
        MemoryUSMShared: "shared",
        MemoryUSMDevice: "device",
        MemoryUSMHost: "host",
    }
    return mapping.get(ctor, "unknown")


def expected_usm_type_enum(ctor):
    mapping = {
        MemoryUSMShared: 2,
        MemoryUSMDevice: 1,
        MemoryUSMHost: 3,
    }
    return mapping.get(ctor, 0)


def test_create_with_size_and_alignment_and_queue(memory_ctor):
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue() failed, skip further testing")
    _skip_if_usm_types_not_reported(q)
    skip_if_usm_unsupported(memory_ctor, q)
    m = memory_ctor(1024, alignment=64, queue=q)
    assert m.nbytes == 1024
    assert m.get_usm_type() == expected_usm_type_str(memory_ctor)
    assert m.get_usm_type_enum() == expected_usm_type_enum(memory_ctor)


def test_create_with_size_and_queue(memory_ctor):
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue() failed, skip further testing")
    _skip_if_usm_types_not_reported(q)
    skip_if_usm_unsupported(memory_ctor, q)
    m = memory_ctor(1024, queue=q)
    assert m.nbytes == 1024
    assert m.get_usm_type() == expected_usm_type_str(memory_ctor)
    assert m.get_usm_type_enum() == expected_usm_type_enum(memory_ctor)


def test_create_with_size_and_alignment(memory_ctor):
    _skip_if_usm_types_not_reported()
    skip_if_usm_unsupported(memory_ctor)
    m = memory_ctor(1024, alignment=64)
    assert m.nbytes == 1024
    assert m.get_usm_type() == expected_usm_type_str(memory_ctor)
    assert m.get_usm_type_enum() == expected_usm_type_enum(memory_ctor)


def test_usm_type_exceptions():
    _skip_if_usm_types_not_reported()
    ctor = MemoryUSMDevice
    skip_if_usm_unsupported(ctor)
    m = ctor(1024)
    assert m.nbytes == 1024
    q = m.sycl_queue
    assert m.get_usm_type(syclobj=q) == expected_usm_type_str(ctor)
    assert m.get_usm_type_enum(syclobj=q) == expected_usm_type_enum(ctor)
    ctx = q.sycl_context
    assert m.get_usm_type(syclobj=ctx) == expected_usm_type_str(ctor)
    assert m.get_usm_type_enum(syclobj=ctx) == expected_usm_type_enum(ctor)
    with pytest.raises(TypeError):
        m.get_usm_type(syclobj=Ellipsis)
    with pytest.raises(TypeError):
        m.get_usm_type_enum(syclobj=[])


def test_sycl_usm_array_interface(memory_ctor):
    skip_if_usm_unsupported(memory_ctor)
    skip_if_usm_unsupported(MemoryUSMShared)
    m = memory_ctor(256)
    m2 = Dummy(m.nbytes)
    hb = np.random.randint(0, 256, size=256, dtype="|u1")
    m2.copy_from_host(hb)
    # test that USM array interface works with SyclContext as 'syclobj'
    m.copy_from_device(m2)
    assert np.array_equal(m.copy_to_host(), hb)


class View:
    def __init__(
        self, buf, shape, strides, offset, syclobj=None, transf_fn=None
    ):
        self.buffer_ = buf
        self.shape_ = shape
        self.strides_ = strides
        self.offset_ = offset
        self.syclobj_ = syclobj
        self.transf_fn_ = transf_fn

    @property
    def __sycl_usm_array_interface__(self):
        sua_iface = self.buffer_.__sycl_usm_array_interface__
        sua_iface["offset"] = self.offset_
        sua_iface["shape"] = self.shape_
        sua_iface["strides"] = self.strides_
        if self.syclobj_:
            sua_iface["syclobj"] = self.syclobj_
        if self.transf_fn_:
            sua_iface = self.transf_fn_(sua_iface)
        return sua_iface


def test_suai_non_contig_1D(memory_ctor):
    """
    Test of zero-copy using sycl_usm_array_interface with non-contiguous
    data.
    """
    _skip_if_usm_types_not_reported()
    try:
        buf = memory_ctor(32)
    except Exception:
        pytest.skip(f"{memory_ctor.__name__} could not be allocated")
    host_canary = np.full((buf.nbytes,), 77, dtype="|u1")
    buf.copy_from_host(host_canary)
    n1d = 10
    step_1d = 2
    offset = 8
    v = View(buf, shape=(n1d,), strides=(step_1d,), offset=offset)
    buf2 = memory_ctor(v)
    expected_nbytes = (
        np.flip(
            host_canary[offset : offset + n1d * step_1d : step_1d]
        ).ctypes.data
        + 1
        - host_canary[offset:].ctypes.data
    )
    assert buf2.nbytes == expected_nbytes
    inset_canary = np.arange(0, buf2.nbytes, dtype="|u1")
    buf2.copy_from_host(inset_canary)
    res = buf.copy_to_host()
    del buf
    del buf2
    expected_res = host_canary.copy()
    expected_res[offset : offset + (n1d - 1) * step_1d + 1] = inset_canary
    assert np.array_equal(res, expected_res)


def test_suai_non_contig_2D(memory_ctor):
    _skip_if_usm_types_not_reported()
    try:
        buf = memory_ctor(20)
    except Exception:
        pytest.skip(f"{memory_ctor.__name__} could not be allocated")
    host_canary = np.arange(20, dtype="|u1")
    buf.copy_from_host(host_canary)
    shape_2d = (2, 2)
    strides_2d = (10, -2)
    offset = 9
    idx = []
    for i0 in range(shape_2d[0]):
        for i1 in range(shape_2d[1]):
            idx.append(offset + i0 * strides_2d[0] + i1 * strides_2d[1])
    idx.sort()
    v = View(buf, shape=shape_2d, strides=strides_2d, offset=offset)
    buf2 = memory_ctor(v)
    expected_nbytes = idx[-1] - idx[0] + 1
    assert buf2.nbytes == expected_nbytes
    inset_canary = np.full((buf2.nbytes), 255, dtype="|u1")
    buf2.copy_from_host(inset_canary)
    res = buf.copy_to_host()
    del buf
    del buf2
    expected_res = host_canary.copy()
    expected_res[idx[0] : idx[-1] + 1] = inset_canary
    assert np.array_equal(res, expected_res)


def test_suai_invalid_suai():
    _skip_if_usm_types_not_reported()
    n_bytes = 2 * 3 * 5 * 128
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")
    try:
        buf = MemoryUSMShared(n_bytes, queue=q)
    except Exception:
        pytest.skip("USM-shared allocation failed")

    # different syclobj values
    class DuckSyclObject:
        def __init__(self, syclobj):
            self.syclobj = syclobj

        def _get_capsule(self):
            return self.syclobj._get_capsule()

    ctx = q.sycl_context
    for syclobj in [
        q,
        DuckSyclObject(q),
        q._get_capsule(),
        ctx,
        DuckSyclObject(ctx),
        ctx._get_capsule(),
    ]:
        v = View(buf, shape=(n_bytes,), strides=(1,), offset=0, syclobj=syclobj)
        MemoryUSMShared(v)
        with pytest.raises(ValueError):
            MemoryUSMDevice(v)
        with pytest.raises(ValueError):
            MemoryUSMHost(v)

    # version validation
    def invalid_version(suai_iface):
        "Set version to invalid"
        suai_iface["version"] = 0
        return suai_iface

    v = View(
        buf, shape=(n_bytes,), strides=(1,), offset=0, transf_fn=invalid_version
    )
    with pytest.raises(ValueError):
        MemoryUSMShared(v)

    # data validation
    def invalid_data(suai_iface):
        "Set data to invalid"
        suai_iface["data"] = ()
        return suai_iface

    v = View(
        buf, shape=(n_bytes,), strides=(1,), offset=0, transf_fn=invalid_data
    )
    with pytest.raises(ValueError):
        MemoryUSMShared(v)
    # set shape to a negative value
    v = View(buf, shape=(-n_bytes,), strides=(2,), offset=0)
    with pytest.raises(ValueError):
        MemoryUSMShared(v)
    v = View(buf, shape=(-n_bytes,), strides=None, offset=0)
    with pytest.raises(ValueError):
        MemoryUSMShared(v)
    # shape validation
    v = View(buf, shape=None, strides=(1,), offset=0)
    with pytest.raises(ValueError):
        MemoryUSMShared(v)

    # validate typestring
    def invalid_typestr(suai_iface):
        suai_iface["typestr"] = "invalid"
        return suai_iface

    v = View(
        buf, shape=(n_bytes,), strides=(1,), offset=0, transf_fn=invalid_typestr
    )
    with pytest.raises(ValueError):
        MemoryUSMShared(v)

    def unsupported_typestr(suai_iface):
        suai_iface["typestr"] = "O"
        return suai_iface

    v = View(
        buf,
        shape=(n_bytes,),
        strides=(1,),
        offset=0,
        transf_fn=unsupported_typestr,
    )
    with pytest.raises(ValueError):
        MemoryUSMShared(v)
    # set strides to invalid value
    v = View(buf, shape=(n_bytes,), strides=Ellipsis, offset=0)
    with pytest.raises(ValueError):
        MemoryUSMShared(v)


def test_suai_invalid_suai_extent():
    _skip_if_usm_types_not_reported()
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")
    try:
        buf = MemoryUSMShared(64, queue=q)
    except Exception:
        pytest.skip("USM-shared allocation failed")

    def no_typestr(suai_iface):
        del suai_iface["typestr"]
        return suai_iface

    v = View(buf, shape=(64,), strides=None, offset=0, transf_fn=no_typestr)
    with pytest.raises(ValueError):
        MemoryUSMShared(v)

    # extents that overflow Py_ssize_t
    for shape, strides, offset in [
        ((2, 2), (2**62, 2**62), 0),
        ((2**32, 2**32), None, 0),
        ((1,), None, -(2**62)),
    ]:
        v = View(buf, shape=shape, strides=strides, offset=offset)
        with pytest.raises(ValueError):
            MemoryUSMShared(v)


def test_suai_read_only():
    mobj = _create_memory()

    def read_only(suai_iface):
        suai_iface["data"] = (suai_iface["data"][0], True)
        return suai_iface

    v = View(mobj, shape=(mobj.nbytes,), strides=None, offset=0)
    assert as_usm_memory(v).__sycl_usm_array_interface__["data"][1] is False

    v = View(
        mobj, shape=(mobj.nbytes,), strides=None, offset=0, transf_fn=read_only
    )
    m = as_usm_memory(v)
    assert m.__sycl_usm_array_interface__["data"][1] is True
    # copies keep the flag
    m2 = type(m)(m)
    assert m2.__sycl_usm_array_interface__["data"][1] is True
    mv = memoryview(m)
    assert mv.readonly
    with pytest.raises(TypeError):
        mv[0] = 1


def test_suai_pointer_not_in_context():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")
    if q.backend == dpctl.backend_type.openmp:
        pytest.skip("OpenMP backend reports any pointer as host USM")
    host_buf = np.zeros(8, dtype="u1")

    class Duck:
        def __init__(self, syclobj):
            self.__sycl_usm_array_interface__ = {
                "data": (host_buf.ctypes.data, True),
                "shape": (8,),
                "typestr": "|u1",
                "version": 1,
                "syclobj": syclobj,
            }

    for syclobj in (q, q.sycl_context):
        with pytest.raises(ValueError):
            as_usm_memory(Duck(syclobj))


def check_view(v):
    """
    Memory object created from duck __sycl_usm_array_interface__ argument
    should be consistent with the buffer from which the argument was constructed
    """
    assert type(v) is View
    buf = v.buffer_
    buf_usm_type = buf.get_usm_type()
    m = as_usm_memory(v)
    assert m.get_usm_type() == buf_usm_type
    assert m._pointer == buf._pointer
    if buf_usm_type == "host":
        buf_ctx = buf.sycl_context
        assert m.sycl_context == buf_ctx
        assert m.sycl_device == buf_ctx.get_devices()[0]
    else:
        assert m.sycl_context == buf.sycl_context
        assert m.sycl_device == buf.sycl_device


def test_with_constructor(memory_ctor):
    """
    Tests that memory objects reconstructed from __sycl_usm_array_interface__
    are consistent with the original memory buffer.
    """
    try:
        buf = memory_ctor(64)
    except Exception:
        pytest.skip(f"{memory_ctor.__name__} could not be allocated")
    # reuse queue from buffer's SUAI
    v = View(buf, shape=(64,), strides=(1,), offset=0)
    check_view(v)
    # Use SyclContext
    v = View(buf, shape=(64,), strides=(1,), offset=0, syclobj=buf.sycl_context)
    check_view(v)
    # Use queue capsule
    v = View(
        buf,
        shape=(64,),
        strides=(1,),
        offset=0,
        syclobj=buf.sycl_queue._get_capsule(),
    )
    check_view(v)
    # Use context capsule
    v = View(
        buf,
        shape=(64,),
        strides=(1,),
        offset=0,
        syclobj=buf.sycl_context._get_capsule(),
    )
    check_view(v)
    # Use filter string
    v = View(
        buf,
        shape=(64,),
        strides=(1,),
        offset=0,
        syclobj=buf.sycl_device.filter_string,
    )
    check_view(v)


def test_cpython_api(memory_ctor):
    import ctypes
    import sys

    skip_if_usm_unsupported(memory_ctor)
    mobj = memory_ctor(1024)
    mod = sys.modules[mobj.__class__.__module__]
    # get capsules storing function pointers
    mem_ptr_fn_cap = mod.__pyx_capi__["Memory_GetUsmPointer"]
    mem_opaque_ptr_fn_cap = mod.__pyx_capi__["Memory_GetOpaquePointer"]
    mem_q_ref_fn_cap = mod.__pyx_capi__["Memory_GetQueueRef"]
    mem_ctx_ref_fn_cap = mod.__pyx_capi__["Memory_GetContextRef"]
    mem_nby_fn_cap = mod.__pyx_capi__["Memory_GetNumBytes"]
    mem_make_fn_cap = mod.__pyx_capi__["Memory_Make"]
    # construct Python callable to invoke functions
    cap_ptr_fn = ctypes.pythonapi.PyCapsule_GetPointer
    cap_ptr_fn.restype = ctypes.c_void_p
    cap_ptr_fn.argtypes = [ctypes.py_object, ctypes.c_char_p]
    mem_ptr_fn_ptr = cap_ptr_fn(
        mem_ptr_fn_cap, b"DPCTLSyclUSMRef (struct Py_MemoryObject *)"
    )
    mem_opaque_ptr_fn_ptr = cap_ptr_fn(
        mem_opaque_ptr_fn_cap, b"void *(struct Py_MemoryObject *)"
    )
    mem_ctx_ref_fn_ptr = cap_ptr_fn(
        mem_ctx_ref_fn_cap, b"DPCTLSyclContextRef (struct Py_MemoryObject *)"
    )
    mem_q_ref_fn_ptr = cap_ptr_fn(
        mem_q_ref_fn_cap, b"DPCTLSyclQueueRef (struct Py_MemoryObject *)"
    )
    mem_nby_fn_ptr = cap_ptr_fn(
        mem_nby_fn_cap, b"size_t (struct Py_MemoryObject *)"
    )
    mem_make_fn_ptr = cap_ptr_fn(
        mem_make_fn_cap,
        b"PyObject *(DPCTLSyclUSMRef, size_t, DPCTLSyclQueueRef, PyObject *)",
    )
    callable_maker = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object)
    get_ptr_fn = callable_maker(mem_ptr_fn_ptr)
    get_opaque_ptr_fn = callable_maker(mem_opaque_ptr_fn_ptr)
    get_ctx_ref_fn = callable_maker(mem_ctx_ref_fn_ptr)
    get_q_ref_fn = callable_maker(mem_q_ref_fn_ptr)
    get_nby_fn = callable_maker(mem_nby_fn_ptr)
    make_callable_maker = ctypes.PYFUNCTYPE(
        ctypes.py_object,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.py_object,
    )
    make_fn = make_callable_maker(mem_make_fn_ptr)

    capi_ptr = get_ptr_fn(mobj)
    direct_ptr = mobj._pointer
    assert capi_ptr == direct_ptr
    capi_opaque_ptr = get_opaque_ptr_fn(mobj)
    assert capi_opaque_ptr != 0
    capi_ctx_ref = get_ctx_ref_fn(mobj)
    direct_ctx_ref = mobj._context.addressof_ref()
    assert capi_ctx_ref == direct_ctx_ref
    capi_q_ref = get_q_ref_fn(mobj)
    direct_q_ref = mobj.sycl_queue.addressof_ref()
    assert capi_q_ref == direct_q_ref
    capi_nbytes = get_nby_fn(mobj)
    direct_nbytes = mobj.nbytes
    assert capi_nbytes == direct_nbytes

    mobj2 = make_fn(
        mobj._pointer,
        ctypes.c_size_t(mobj.nbytes),
        mobj.sycl_queue.addressof_ref(),
        mobj,
    )
    assert mobj2._pointer == mobj._pointer
    assert mobj2.reference_obj is mobj


def test_memory_construction_from_other_memory_objects():
    _skip_if_usm_types_not_reported()
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default queue could not be created")
    for mem_cls in (MemoryUSMShared, MemoryUSMDevice, MemoryUSMHost):
        skip_if_usm_unsupported(mem_cls, q)
    m_sh = MemoryUSMShared(256, queue=q)
    m_de = MemoryUSMDevice(256, queue=q)
    m_ho = MemoryUSMHost(256, queue=q)
    with pytest.raises(ValueError):
        MemoryUSMDevice(m_sh)
    with pytest.raises(ValueError):
        MemoryUSMHost(m_de)
    with pytest.raises(ValueError):
        MemoryUSMShared(m_ho)
    m1 = MemoryUSMDevice(m_sh, copy=True)
    m2 = MemoryUSMHost(m_de, copy=True)
    m3 = MemoryUSMShared(m_de, copy=True)
    assert bytes(m1) == bytes(m_sh)
    assert bytes(m2) == bytes(m3)


def test_memory_copy_between_contexts():
    try:
        q = dpctl.SyclQueue("cpu")
    except dpctl.SyclQueueCreationError:
        pytest.skip("CPU queue could not be created")
    skip_if_usm_unsupported(MemoryUSMDevice, q)
    d = q.sycl_device
    n = d.max_compute_units
    n_half = n // 2
    try:
        d0, d1 = d.create_sub_devices(partition=[n_half, n - n_half])
    except dpctl.SyclSubDeviceCreationError:
        pytest.skip(
            "create_sub_devices can't create sub-devices on this device"
        )
    q0 = dpctl.SyclQueue(d0)
    q1 = dpctl.SyclQueue(d1)
    m0 = MemoryUSMDevice(256, queue=q0)
    m1 = MemoryUSMDevice(256, queue=q1)
    host_buf = b"abcd" * 64
    m0.copy_from_host(host_buf)
    m1.copy_from_device(m0)
    copy_buf = bytearray(256)
    m1.copy_to_host(copy_buf)
    assert host_buf == copy_buf


def test_memset():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default queue could not be created")

    for mem_cls in (MemoryUSMShared, MemoryUSMDevice, MemoryUSMHost):
        skip_if_usm_unsupported(mem_cls, q)
    n = 4086
    m_de = MemoryUSMDevice(n, queue=q)
    m_sh = MemoryUSMShared(n, queue=q)
    m_ho = MemoryUSMHost(n, queue=q)

    host_buf = bytearray(n)
    m_de.memset()
    m_de.copy_to_host(host_buf)
    assert host_buf == b"\x00" * n

    m_sh.memset(ord("j"))
    m_sh.copy_to_host(host_buf)
    assert host_buf == b"j" * n

    m_ho.memset(ord("7"))
    m_ho.copy_to_host(host_buf)
    assert host_buf == b"7" * n
