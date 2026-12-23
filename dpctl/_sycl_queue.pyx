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

# distutils: language = c++
# cython: language_level=3
# cython: linetrace=True
# cython: freethreading_compatible = True

""" Implements SyclQueue Cython extension type.
"""

from ._backend cimport (  # noqa: E211
    DPCTLContext_AreEq,
    DPCTLContext_Create,
    DPCTLContext_Delete,
    DPCTLDefaultSelector_Create,
    DPCTLDevice_Copy,
    DPCTLDevice_CreateFromSelector,
    DPCTLDevice_Delete,
    DPCTLDeviceMgr_GetCachedContext,
    DPCTLDeviceSelector_Delete,
    DPCTLEvent_Delete,
    DPCTLEvent_Wait,
    DPCTLFilterSelector_Create,
    DPCTLKernel_GetNumArgs,
    DPCTLQueue_AreEq,
    DPCTLQueue_Copy,
    DPCTLQueue_CopyData,
    DPCTLQueue_CopyDataWithEvents,
    DPCTLQueue_Create,
    DPCTLQueue_Delete,
    DPCTLQueue_Fill8,
    DPCTLQueue_Fill8WithEvents,
    DPCTLQueue_Fill16,
    DPCTLQueue_Fill16WithEvents,
    DPCTLQueue_Fill32,
    DPCTLQueue_Fill32WithEvents,
    DPCTLQueue_Fill64,
    DPCTLQueue_Fill64WithEvents,
    DPCTLQueue_Fill128,
    DPCTLQueue_Fill128WithEvents,
    DPCTLQueue_GetBackend,
    DPCTLQueue_GetContext,
    DPCTLQueue_GetDevice,
    DPCTLQueue_GetLastEvent,
    DPCTLQueue_GetLastEvent_Available,
    DPCTLQueue_HasEnableProfiling,
    DPCTLQueue_Hash,
    DPCTLQueue_IsInOrder,
    DPCTLQueue_MemAdviseWithEvents,
    DPCTLQueue_Memcpy,
    DPCTLQueue_MemcpyWithEvents,
    DPCTLQueue_Memset,
    DPCTLQueue_MemsetWithEvents,
    DPCTLQueue_PrefetchWithEvents,
    DPCTLQueue_SubmitBarrierForEvents,
    DPCTLQueue_SubmitNDRange,
    DPCTLQueue_SubmitRange,
    DPCTLQueue_Wait,
    DPCTLRawKernelArg_Available,
    DPCTLRawKernelArg_Create,
    DPCTLRawKernelArg_Delete,
    DPCTLSyclContextRef,
    DPCTLSyclDeviceSelectorRef,
    DPCTLSyclEventRef,
    DPCTLWorkGroupMemory_Available,
    DPCTLWorkGroupMemory_Create,
    DPCTLWorkGroupMemory_Delete,
    _arg_data_type,
    _backend_type,
    _md_local_accessor,
    _queue_property_type,
)
from .memory._memory cimport _Memory

import ctypes
import numbers

import numpy as np

from ._dtype_utils import as_dtype, is_supported_dtype, pack_value
from .enum_types import backend_type

from cpython cimport pycapsule
from cpython.buffer cimport (
    Py_buffer,
    PyBUF_ANY_CONTIGUOUS,
    PyBUF_SIMPLE,
    PyBUF_WRITABLE,
    PyBuffer_Release,
    PyObject_CheckBuffer,
    PyObject_GetBuffer,
)
from cpython.bytes cimport PyBytes_AS_STRING
from cpython.ref cimport Py_INCREF, PyObject
from libc.stdint cimport SIZE_MAX, uint8_t, uint16_t, uint32_t, uint64_t
from libc.stdlib cimport free, malloc

import atexit
import collections.abc
import logging
import os
import pickle
import sys
import warnings


cdef extern from "_async_dec_ref.hpp":
    # defers the decrements without running any, so touches no Python object
    DPCTLSyclEventRef async_dec_ref(
        DPCTLSyclQueueRef, PyObject **,
        size_t, DPCTLSyclEventRef *, size_t, int *
    ) nogil
    int defer_release(
        DPCTLSyclQueueRef, DPCTLSyclEventRef *, size_t,
        void (*)(void *) noexcept nogil, void *, DPCTLSyclEventRef
    ) nogil
    # runs the releases that have come due, and so arbitrary Python code:
    # requires the GIL
    bint drain_deferred_releases()
    void start_deferred_release_watcher() nogil
    # waits for the thread, which may be waiting for the GIL
    void stop_deferred_release_watcher() nogil
    void reset_deferred_releases_after_fork() nogil


__all__ = [
    "SyclQueue",
    "SyclKernelInvalidRangeError",
    "SyclKernelSubmitError",
    "SyclQueueCreationError",
]


_logger = logging.getLogger(__name__)


# kernel argument type used to pass a value of the given size in bytes
cdef dict _arg_type_by_itemsize = {
    1: <int>_arg_data_type._UINT8_T,
    2: <int>_arg_data_type._UINT16_T,
    4: <int>_arg_data_type._UINT32_T,
    8: <int>_arg_data_type._UINT64_T,
    16: <int>_arg_data_type._BYTES16,
}


cdef class kernel_arg_type_attribute:
    cdef str parent_name
    cdef str attr_name
    cdef int attr_value

    def __cinit__(self, str parent, str name, int value):
        self.parent_name = parent
        self.attr_name = name
        self.attr_value = value

    def __repr__(self):
        return f"<{self.parent_name}.{self.attr_name}: {self.attr_value}>"

    def __str__(self):
        return f"<{self.parent_name}.{self.attr_name}: {self.attr_value}>"

    @property
    def name(self):
        return self.attr_name

    @property
    def value(self):
        return self.attr_value


cdef class LocalAccessor:
    """
    LocalAccessor(dtype, shape)

    Python class for specifying the dimensionality and type of a
    ``sycl::local_accessor``, to be used as a kernel argument type.

    A ``LocalAccessor`` is a ``sycl::local_accessor`` parameter of a kernel
    compiled from SYCL source, or a ``local`` pointer parameter of an OpenCL C
    kernel. In a kernel compiled from SYCL to SPIR-V, a
    ``sycl::local_accessor`` parameter is four arguments: the pointer to the
    local memory, the access range, the memory range and the offset. Each
    range and the offset is one argument of ``N`` ``size_t`` for an
    ``N``-dimensional accessor. Pass the ``LocalAccessor`` as the pointer and
    the others explicitly, e.g. for an accessor of shape ``(n, m)``::

        rng = dpctl.RawKernelArg(np.array([n, m], dtype=np.uintp))
        off = dpctl.RawKernelArg(np.array([0, 0], dtype=np.uintp))
        [dpctl.LocalAccessor("i4", (n, m)), rng, rng, off, ...]

    Args:
        dtype:
            the data type of the local memory, anything accepted by
            :class:`numpy.dtype`, e.g. `'f4'`, `numpy.float16`, or a
            structured data type. Its item size must be 1, 2, 4, 8, or 16
            bytes.
        shape (tuple, list):
            Size of LocalAccessor dimensions. Dimension of the LocalAccessor is
            determined by the length of the tuple. Must be of length 1, 2, or 3,
            and contain only non-negative integers.

    Raises:
        TypeError:
            If the given shape is not a tuple or list.
        ValueError:
            If the given shape sequence is not between one and
            three elements long.
        TypeError:
            If the shape is not a sequence of integers.
        ValueError:
            If the shape contains a negative integer.
        ValueError:
            If the dtype is unrecognized or of an unsupported size.
    """
    cdef _md_local_accessor lacc

    def __cinit__(self, dtype, shape):
        if not isinstance(shape, (list, tuple)):
            raise TypeError(
                f"`shape` must be a list or tuple, got {type(shape)}"
            )
        ndim = len(shape)
        if ndim < 1 or ndim > 3:
            raise ValueError(
                "LocalAccessor must have dimension between one and three"
            )
        for s in shape:
            if not isinstance(s, numbers.Integral):
                raise TypeError(
                    "LocalAccessor shape must be a sequence of integers"
                )
            if s < 0:
                raise ValueError(
                    "LocalAccessor dimensions must be non-negative"
                )
        self.lacc.ndim = ndim
        self.lacc.dim0 = <size_t> shape[0]
        self.lacc.dim1 = <size_t> shape[1] if ndim > 1 else 1
        self.lacc.dim2 = <size_t> shape[2] if ndim > 2 else 1

        dt = as_dtype(dtype)
        argty = _arg_type_by_itemsize.get(dt.itemsize)
        if argty is None:
            raise ValueError(
                f"Data type '{dt}' of {dt.itemsize} bytes can not be the type "
                "of a local accessor"
            )
        self.lacc.dpctl_type_id = <_arg_data_type><int>argty

    def __repr__(self):
        return f"LocalAccessor({self.lacc.ndim})"

    cdef size_t addressof(self):
        """
        Returns the address of the _md_local_accessor for this LocalAccessor
        cast to ``size_t``.
        """
        return <size_t>&self.lacc


cdef class _kernel_arg_type:
    """
    An enumeration of supported kernel argument types in
    :func:`dpctl.SyclQueue.submit`
    """
    cdef str _name

    def __cinit__(self):
        self._name = "kernel_arg_type"

    @property
    def __name__(self):
        return self._name

    def __repr__(self):
        return "<enum 'kernel_arg_type'>"

    def __str__(self):
        return "<enum 'kernel_arg_type'>"

    @property
    def dpctl_int8(self):
        cdef str p_name = "dpctl_int8"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._INT8_T
        )

    @property
    def dpctl_uint8(self):
        cdef str p_name = "dpctl_uint8"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._UINT8_T
        )

    @property
    def dpctl_int16(self):
        cdef str p_name = "dpctl_int16"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._INT16_T
        )

    @property
    def dpctl_uint16(self):
        cdef str p_name = "dpctl_uint16"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._UINT16_T
        )

    @property
    def dpctl_int32(self):
        cdef str p_name = "dpctl_int32"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._INT32_T
        )

    @property
    def dpctl_uint32(self):
        cdef str p_name = "dpctl_uint32"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._UINT32_T
        )

    @property
    def dpctl_int64(self):
        cdef str p_name = "dpctl_int64"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._INT64_T
        )

    @property
    def dpctl_uint64(self):
        cdef str p_name = "dpctl_uint64"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._UINT64_T
        )

    @property
    def dpctl_float32(self):
        cdef str p_name = "dpctl_float32"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._FLOAT
        )

    @property
    def dpctl_float64(self):
        cdef str p_name = "dpctl_float64"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._DOUBLE
        )

    @property
    def dpctl_void_ptr(self):
        cdef str p_name = "dpctl_void_ptr"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._VOID_PTR
        )

    @property
    def dpctl_local_accessor(self):
        cdef str p_name = "dpctl_local_accessor"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._LOCAL_ACCESSOR
        )

    @property
    def dpctl_work_group_memory(self):
        cdef str p_name = "dpctl_work_group_memory"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._WORK_GROUP_MEMORY
        )

    @property
    def dpctl_raw_kernel_arg(self):
        cdef str p_name = "dpctl_raw_kernel_arg"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._RAW_KERNEL_ARG
        )

    @property
    def dpctl_bytes16(self):
        cdef str p_name = "dpctl_bytes16"
        return kernel_arg_type_attribute(
            self._name,
            p_name,
            _arg_data_type._BYTES16
        )


kernel_arg_type = _kernel_arg_type()


cdef class SyclKernelSubmitError(Exception):
    """
    A ``SyclKernelSubmitError`` exception is raised when
    the provided :class:`.compiler.SyclKernel` could not be
    submitted to the :class:`.SyclQueue`.

    """
    pass


cdef class SyclKernelInvalidRangeError(Exception):
    """
    A ``SyclKernelInvalidRangeError`` is raised when the provided
    range has less than one or more than three dimensions.
    """
    pass


cdef class SyclQueueCreationError(Exception):
    """
    A ``SyclQueueCreationError`` exception is raised when a
    :class:`.SyclQueue` could not be created.

    :class:`.SyclQueue` creation can fail if the filter
    string is invalid, or the backend or device type values are not supported.

    """
    pass


cdef int _parse_queue_properties(object prop) except *:
    cdef int res = 0
    cdef object props
    if isinstance(prop, int):
        return <int>prop
    if not isinstance(prop, (tuple, list)):
        props = (prop, )
    else:
        props = prop
    for p in props:
        if isinstance(p, int):
            res = res | <int> p
        elif isinstance(p, str):
            if (p == "in_order"):
                res = res | _queue_property_type._IN_ORDER
            elif (p == "enable_profiling"):
                res = res | _queue_property_type._ENABLE_PROFILING
            elif (p == "default"):
                res = res | _queue_property_type._DEFAULT_PROPERTY
            else:
                raise ValueError(
                    f"queue property '{prop}' is not understood, expecting "
                    "'in_order', 'enable_profiling', or 'default'"
                )
        else:
            raise ValueError(
                f"queue property '{prop}' is not understood."
            )
    return res


cdef void _queue_capsule_deleter(object o) noexcept:
    cdef DPCTLSyclQueueRef QRef = NULL
    if pycapsule.PyCapsule_IsValid(o, "SyclQueueRef"):
        QRef = <DPCTLSyclQueueRef> pycapsule.PyCapsule_GetPointer(
            o, "SyclQueueRef"
        )
        DPCTLQueue_Delete(QRef)
    elif pycapsule.PyCapsule_IsValid(o, "used_SyclQueueRef"):
        QRef = <DPCTLSyclQueueRef> pycapsule.PyCapsule_GetPointer(
            o, "used_SyclQueueRef"
        )
        DPCTLQueue_Delete(QRef)


cdef bint _is_buffer(object o):
    return PyObject_CheckBuffer(o)


# Function pointer typedefs for the C API queue copy functions
ctypedef DPCTLSyclEventRef (*queue_copy_fn)(
    const DPCTLSyclQueueRef, void*, const void*, size_t
)

ctypedef DPCTLSyclEventRef (*queue_copy_with_events_fn)(
    const DPCTLSyclQueueRef, void*, const void*, size_t,
    const DPCTLSyclEventRef*, size_t
)


cdef size_t _get_dtype_size(object dtype) except *:
    """
    Return the element size in bytes of a data type accepted by
    ``numpy.dtype``.
    """
    return <size_t>(as_dtype(dtype).itemsize)


cdef DPCTLSyclEventRef _copy_memcpy_impl(
     SyclQueue q,
     object dst,
     object src,
     size_t byte_count,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count,
     queue_copy_fn copy_fn,
     queue_copy_with_events_fn copy_with_events_fn
) except *:
    cdef void *c_dst_ptr = NULL
    cdef void *c_src_ptr = NULL
    cdef size_t src_nbytes = 0
    cdef size_t dst_nbytes = 0
    cdef DPCTLSyclEventRef ERef = NULL
    cdef Py_buffer src_buf_view
    cdef Py_buffer dst_buf_view
    cdef bint src_is_buf = False
    cdef bint dst_is_buf = False

    if not (isinstance(src, _Memory) or _is_buffer(src)):
        raise TypeError(
             "Parameter `src` should have either type `dpctl.memory._Memory` "
             "or a type that supports Python buffer protocol"
        )
    if not (isinstance(dst, _Memory) or _is_buffer(dst)):
        raise TypeError(
             "Parameter `dst` should have either type `dpctl.memory._Memory` "
             "or a type that supports Python buffer protocol"
        )

    try:
        if isinstance(src, _Memory):
            c_src_ptr = <void*>(<_Memory>src).get_data_ptr()
            src_nbytes = <size_t>(<_Memory>src).nbytes
        else:
            PyObject_GetBuffer(
                src, &src_buf_view, PyBUF_SIMPLE | PyBUF_ANY_CONTIGUOUS
            )
            src_is_buf = True
            c_src_ptr = src_buf_view.buf
            src_nbytes = <size_t>src_buf_view.len

        if isinstance(dst, _Memory):
            c_dst_ptr = <void*>(<_Memory>dst).get_data_ptr()
            dst_nbytes = <size_t>(<_Memory>dst).nbytes
        else:
            PyObject_GetBuffer(
                dst, &dst_buf_view,
                PyBUF_SIMPLE | PyBUF_ANY_CONTIGUOUS | PyBUF_WRITABLE
            )
            dst_is_buf = True
            c_dst_ptr = dst_buf_view.buf
            dst_nbytes = <size_t>dst_buf_view.len

        if byte_count > src_nbytes or byte_count > dst_nbytes:
            raise ValueError(
                f"Copy of {byte_count} bytes exceeds the source size "
                f"({src_nbytes} bytes) or the destination size "
                f"({dst_nbytes} bytes)"
            )

        if dep_events_count == 0 or dep_events is NULL:
            ERef = copy_fn(q._queue_ref, c_dst_ptr, c_src_ptr, byte_count)
        else:
            ERef = copy_with_events_fn(
                q._queue_ref,
                c_dst_ptr,
                c_src_ptr,
                byte_count,
                dep_events,
                dep_events_count
            )
    finally:
        if src_is_buf:
            PyBuffer_Release(&src_buf_view)
        if dst_is_buf:
            PyBuffer_Release(&dst_buf_view)

    return ERef

cdef bytes _pack_fill_pattern(object value, object dtype):
    """
    Return the native-byte-order byte pattern of ``value`` interpreted as a
    single element of ``dtype``. ``sycl::queue::fill`` replicates this pattern
    across the destination allocation.
    """
    cdef object dt = as_dtype(dtype)
    if dt.itemsize not in (1, 2, 4, 8, 16):
        raise ValueError(
            f"Fill with dtype '{dt}' of {dt.itemsize} bytes is not supported, "
            "the element size must be 1, 2, 4, 8, or 16 bytes"
        )
    return pack_value(value, dt)


cdef DPCTLSyclEventRef _fill_impl(
     SyclQueue q,
     object dst,
     object value,
     size_t count,
     object dtype,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count
) except *:
    cdef void *c_dst_ptr = NULL
    cdef DPCTLSyclEventRef ERef = NULL
    cdef _Memory m_dst
    cdef uint64_t val128[2]
    cdef bytes pattern = _pack_fill_pattern(value, dtype)
    cdef size_t element_size = len(pattern)
    cdef bint with_events = dep_events is not NULL and dep_events_count > 0
    cdef uint8_t v8
    cdef uint16_t v16
    cdef uint32_t v32
    cdef uint64_t v64

    if not isinstance(dst, _Memory):
        raise TypeError(
            "Parameter `dest` should have type `dpctl.memory._Memory`"
        )
    m_dst = <_Memory>dst
    c_dst_ptr = <void*>m_dst.get_data_ptr()

    # check count fits within the allocation
    if count > (<size_t>m_dst.nbytes) // element_size:
        raise ValueError(
            f"Fill of {count} elements of dtype '{dtype}' is too large "
            f"to be accommodated in {m_dst.nbytes} bytes allocation"
        )

    if element_size == 1:
        v8 = <uint8_t> int.from_bytes(pattern, sys.byteorder)
        if with_events:
            ERef = DPCTLQueue_Fill8WithEvents(
                q._queue_ref, c_dst_ptr, v8, count,
                dep_events, dep_events_count
            )
        else:
            ERef = DPCTLQueue_Fill8(q._queue_ref, c_dst_ptr, v8, count)
    elif element_size == 2:
        v16 = <uint16_t> int.from_bytes(pattern, sys.byteorder)
        if with_events:
            ERef = DPCTLQueue_Fill16WithEvents(
                q._queue_ref, c_dst_ptr, v16, count,
                dep_events, dep_events_count
            )
        else:
            ERef = DPCTLQueue_Fill16(q._queue_ref, c_dst_ptr, v16, count)
    elif element_size == 4:
        v32 = <uint32_t> int.from_bytes(pattern, sys.byteorder)
        if with_events:
            ERef = DPCTLQueue_Fill32WithEvents(
                q._queue_ref, c_dst_ptr, v32, count,
                dep_events, dep_events_count
            )
        else:
            ERef = DPCTLQueue_Fill32(q._queue_ref, c_dst_ptr, v32, count)
    elif element_size == 8:
        v64 = <uint64_t> int.from_bytes(pattern, sys.byteorder)
        if with_events:
            ERef = DPCTLQueue_Fill64WithEvents(
                q._queue_ref, c_dst_ptr, v64, count,
                dep_events, dep_events_count
            )
        else:
            ERef = DPCTLQueue_Fill64(q._queue_ref, c_dst_ptr, v64, count)
    else:
        # 128-bit pattern is passed as two uint64
        val128[0] = <uint64_t> int.from_bytes(pattern[:8], sys.byteorder)
        val128[1] = <uint64_t> int.from_bytes(pattern[8:], sys.byteorder)
        if with_events:
            ERef = DPCTLQueue_Fill128WithEvents(
                q._queue_ref, c_dst_ptr, val128, count,
                dep_events, dep_events_count
            )
        else:
            ERef = DPCTLQueue_Fill128(q._queue_ref, c_dst_ptr, val128, count)

    return ERef


cdef DPCTLSyclEventRef _memcpy_impl(
     SyclQueue q,
     object dst,
     object src,
     size_t byte_count,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count
) except *:
    return _copy_memcpy_impl(
        q, dst, src, byte_count, dep_events, dep_events_count,
        DPCTLQueue_Memcpy, DPCTLQueue_MemcpyWithEvents
    )


cdef DPCTLSyclEventRef _copy_impl(
     SyclQueue q,
     object dst,
     object src,
     size_t count,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count,
     object dtype="u1"
) except *:
    # ``count`` is in elements of ``dtype`` (default "u1" => bytes).
    cdef size_t element_size = _get_dtype_size(dtype)

    if element_size and count > SIZE_MAX // element_size:
        raise ValueError(
            f"Copy of {count} elements of dtype '{dtype}' overflows "
            "the byte count"
        )

    return _copy_memcpy_impl(
        q, dst, src, count * element_size, dep_events, dep_events_count,
        DPCTLQueue_CopyData, DPCTLQueue_CopyDataWithEvents
    )


cdef DPCTLSyclEventRef _memset_impl(
     SyclQueue q,
     object mem,
     uint8_t val,
     size_t count,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count,
) except *:
    cdef void *ptr = NULL
    cdef DPCTLSyclEventRef ERef = NULL

    if isinstance(mem, _Memory):
        ptr = <void*>(<_Memory>mem).get_data_ptr()
    else:
        raise TypeError("Parameter `mem` should have type _Memory")

    if count <= 0 or count > mem.nbytes:
        count = mem.nbytes

    if dep_events_count == 0 or dep_events is NULL:
        ERef = DPCTLQueue_Memset(q._queue_ref, ptr, val, count)
    else:
        ERef = DPCTLQueue_MemsetWithEvents(
            q._queue_ref, ptr, val, count, dep_events, dep_events_count
        )

    return ERef


cdef DPCTLSyclEventRef _prefetch_impl(
     SyclQueue q,
     object mem,
     size_t count,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count,
) except *:
    cdef void *ptr = NULL

    if isinstance(mem, _Memory):
        ptr = <void*>(<_Memory>mem).get_data_ptr()
    else:
        raise TypeError("Parameter `mem` should have type _Memory")

    if count <= 0 or count > mem.nbytes:
        count = mem.nbytes

    return DPCTLQueue_PrefetchWithEvents(
        q._queue_ref, ptr, count, dep_events, dep_events_count
    )


cdef DPCTLSyclEventRef _mem_advise_impl(
     SyclQueue q,
     object mem,
     size_t count,
     int advice,
     DPCTLSyclEventRef *dep_events,
     size_t dep_events_count,
) except *:
    cdef void *ptr = NULL

    if isinstance(mem, _Memory):
        ptr = <void*>(<_Memory>mem).get_data_ptr()
    else:
        raise TypeError("Parameter `mem` should have type _Memory")

    if count <= 0 or count > mem.nbytes:
        count = mem.nbytes

    return DPCTLQueue_MemAdviseWithEvents(
        q._queue_ref, ptr, count, advice, dep_events, dep_events_count
    )


def _rebuild_queue(SyclContext ctx, SyclDevice dev, tuple props):
    """Unpickles a :class:`dpctl.SyclQueue`. Queues with default properties
    are restored as the cached queue of ``(ctx, dev)``.
    """
    if not props:
        # local import, _sycl_queue_manager cimports this module
        from ._sycl_queue_manager import get_device_cached_queue
        return get_device_cached_queue((ctx, dev))
    return SyclQueue(ctx, dev, property=props)


cdef class _SyclQueue:
    """ Barebone data owner class used by SyclQueue.
    """
    def __dealloc__(self):
        if (self._queue_ref):
            DPCTLQueue_Delete(self._queue_ref)
        # self._context is a Python object and will be GC-ed
        # self._device is a Python object


cdef class SyclQueue(_SyclQueue):
    """
    SyclQueue(*args, **kwargs)
    Python class representing ``sycl::queue``.

    There are multiple ways to create a :class:`dpctl.SyclQueue` object:

    - Invoking the constructor with no arguments creates a context using
      the default selector.

    :Example:
        .. code-block:: python

            import dpctl

            # Create a default SyclQueue
            q = dpctl.SyclQueue()
            print(q.sycl_device)

    - Invoking the constructor with specific filter selector string that
      creates a queue for the device corresponding to the filter string.

    :Example:
        .. code-block:: python

            import dpctl

            # Create in-order SyclQueue for either gpu, or cpu device
            q = dpctl.SyclQueue("gpu,cpu", property="in_order")
            print([q.sycl_device.is_gpu, q.sycl_device.is_cpu])

    - Invoking the constructor with a :class:`dpctl.SyclDevice` object
      creates a queue for that device, automatically finding/creating
      a :class:`dpctl.SyclContext` for the given device.

    :Example:
        .. code-block:: python

            import dpctl

            d = dpctl.SyclDevice("gpu")
            q = dpctl.SyclQueue(d)
            ctx = q.sycl_context
            print(q.sycl_device == d)
            print(any([ d == ctx_d for ctx_d in ctx.get_devices()]))

    - Invoking the constructor with a :class:`dpctl.SyclContext` and a
      :class:`dpctl.SyclDevice` creates a queue for given context and
      device.

    :Example:
        .. code-block:: python

            import dpctl

            # Create a CPU device using the opencl driver
            cpu_d = dpctl.SyclDevice("opencl:cpu")
            # Partition the CPU device into sub-devices with two cores each.
            sub_devices = cpu_d.create_sub_devices(partition=2)
            # Create a context common to all the sub-devices.
            ctx = dpctl.SyclContext(sub_devices)
            # create a queue for each sub-device using the common context
            queues = [dpctl.SyclQueue(ctx, sub_d) for sub_d in sub_devices]

    - Invoking the constructor with a named ``PyCapsule`` with the name
      **"SyclQueueRef"** that carries a pointer to a ``sycl::queue``
      object. The capsule will be renamed upon successful consumption
      to ensure one-time use. A new named capsule can be constructed by
      using :func:`dpctl.SyclQueue._get_capsule` method.

    A queue can be pickled if its device is a root device and its context is
    the default context of that device. Unpickling creates or looks up a
    queue rather than restoring the original one:

    - a queue with default properties is restored as the cached queue of its
      device, as returned by
      :func:`dpctl._sycl_queue_manager.get_device_cached_queue`. Distinct
      queues on the same device, and USM memory allocated on them, are all
      restored onto that one queue.
    - a queue with ``"in_order"`` or ``"enable_profiling"`` is restored as a
      new queue on every unpickling. Only objects pickled in one
      :func:`pickle.dumps` call that share a :class:`dpctl.SyclQueue` object
      are restored onto one queue.
    - the restored queue is equal to the original only if the original is the
      cached queue.

    Args:
        ctx (:class:`dpctl.SyclContext`, optional): Sycl context to create
            :class:`dpctl.SyclQueue` from. If not specified, a single-device
            context will be created from the specified device.
        dev (str, :class:`dpctl.SyclDevice`, capsule, optional): Sycl device
             to create :class:`dpctl.SyclQueue` from. If not specified, sycl
             device selected by ``sycl::default_selector`` is used.
             The argument must be explicitly specified if `ctxt` argument is
             provided.

             If `dev` is a named ``PyCapsule`` called **"SyclQueueRef"** and
             `ctxt` is not specified, :class:`dpctl.SyclQueue` instance is
             created from foreign `sycl::queue` object referenced by the
             capsule.
        property (str, tuple(str), list(str), optional): Defaults to None.
                The argument can be either "default", "in_order",
                "enable_profiling", or a tuple containing these.

    Raises:
        SyclQueueCreationError: If the :class:`dpctl.SyclQueue` object
                                creation failed.
        TypeError: In case of incorrect arguments given to constructors,
                   unexpected types of input arguments, or in the case the input
                   capsule contained a null pointer or could not be renamed.

    """
    def __cinit__(self, *args, **kwargs):
        cdef int len_args
        cdef int status = 0
        cdef const char *filter_c_str = NULL
        if len(args) > 2:
            raise TypeError(
                "SyclQueue constructor takes 0, 1, or 2 positinal arguments, "
                f"but {len(args)} were given."
            )
        props = _parse_queue_properties(
            kwargs.pop("property", _queue_property_type._DEFAULT_PROPERTY)
        )
        if (kwargs):
            raise TypeError(
                f"Unsupported keyword arguments {kwargs} to "
                "SyclQueue constructor encountered."
            )
        len_args = len(args)
        if len_args == 0:
            status = self._init_queue_default(props)
        elif len_args == 1:
            arg = args[0]
            if type(arg) is str:
                string = bytes(<str>arg, "utf-8")
                filter_c_str = string
                status = self._init_queue_from_filter_string(
                    filter_c_str, props)
            elif type(arg) is _SyclQueue:
                status = self._init_queue_from__SyclQueue(<_SyclQueue>arg)
            elif isinstance(arg, SyclDevice):
                status = self._init_queue_from_device(<SyclDevice>arg, props)
            elif pycapsule.PyCapsule_IsValid(arg, "SyclQueueRef"):
                status = self._init_queue_from_capsule(arg)
            else:
                raise TypeError(
                    f"Positional argument {arg} is not a filter string or a "
                    "SyclDevice"
                )
        else:
            ctx, dev = args
            if not isinstance(ctx, SyclContext):
                raise TypeError(
                    "SyclQueue constructor with two positional arguments "
                    "expected SyclContext as its first argument, but got "
                    f"{type(ctx)}."
                )
            if not isinstance(dev, SyclDevice):
                raise TypeError(
                    "SyclQueue constructor with two positional arguments "
                    "expected SyclDevice as its second argument, but got "
                    f"{type(dev)}."
                )
            status = self._init_queue_from_context_and_device(
                <SyclContext>ctx, <SyclDevice>dev, props
            )
        if status < 0:
            if status == -1:
                raise SyclQueueCreationError(
                    f"Device filter selector string '{arg}' is not understood."
                )
            elif status == -2 or status == -8:
                default_dev_error = (
                    "Default SYCL Device could not be created."
                )
                raise SyclQueueCreationError(
                    default_dev_error if (len_args == 0) else
                    f"SYCL Device '{arg}' could not be created."
                )
            elif status == -3 or status == -7:
                raise SyclQueueCreationError(
                    "SYCL Context could not be created " +
                    "by default constructor" if len_args == 0 else
                    f"from '{arg}'."
                )
            elif status == -4 or status == -6:
                if len_args == 2:
                    arg = args
                raise SyclQueueCreationError(
                    f"SYCL Queue failed to be created from '{arg}'."
                )
            elif status == -5:
                raise TypeError(
                    f"Input capsule {arg} contains a null pointer or could not "
                    "be renamed"
                )

    def __dealloc__(self):
        # Nothing to release beyond what _SyclQueue does, but defining it
        # makes Cython give SyclQueue a deallocator of its own, which clears
        # the weak references to the queue. Cython does not count __weakref__
        # as a field that needs one, and would use _SyclQueue's instead,
        # leaving them pointing to freed memory.
        pass

    cdef int _init_queue_from__SyclQueue(self, _SyclQueue other):
        """ Copy data container _SyclQueue fields over.
        """
        cdef DPCTLSyclQueueRef QRef = DPCTLQueue_Copy(other._queue_ref)
        if (QRef is NULL):
            return -4
        self._queue_ref = QRef
        self._context = other._context
        self._device = other._device

    cdef int _init_queue_from_DPCTLSyclDeviceRef(
        self, DPCTLSyclDeviceRef DRef, int props
    ):
        """
        Initializes self by creating SyclQueue with specified error handler and
        specified properties from the given device instance. SyclContext is
        looked-up by DPCTL from a cache to avoid repeated construction of new
        context for performance reasons.

        Returns: 0 : normal execution
                -3 : Context creation/look-up failed
                -4 : queue could not be created from context,device, error
                     handler and properties
        """
        cdef DPCTLSyclContextRef CRef
        cdef DPCTLSyclQueueRef QRef

        CRef = DPCTLDeviceMgr_GetCachedContext(DRef)
        if (CRef is NULL):
            # look-up failed (was not a root device?)
            # create a new context
            CRef = DPCTLContext_Create(DRef, NULL, 0)
            if (CRef is NULL):
                DPCTLDevice_Delete(DRef)
                return -3
        QRef = DPCTLQueue_Create(
            CRef,
            DRef,
            NULL,
            props
        )
        if QRef is NULL:
            DPCTLContext_Delete(CRef)
            DPCTLDevice_Delete(DRef)
            return -4
        _dev = SyclDevice._create(DRef)
        _ctxt = SyclContext._create(CRef)
        self._device = _dev
        self._context = _ctxt
        self._queue_ref = QRef
        return 0  # normal return

    cdef int _init_queue_from_filter_string(self, const char *c_str, int props):
        """
        Initializes self from filter string, error handler and properties.
        Creates device from device selector, then calls helper function above.

        Returns:
             0 : normal execution
            -1 : filter selector could not be created (malformed?)
            -2 : Device could not be created from filter selector
            -3 : Context creation/look-up failed
            -4 : queue could not be created from context,device, error handler
                 and properties
        """
        cdef DPCTLSyclDeviceSelectorRef DSRef = NULL
        cdef DPCTLSyclDeviceRef DRef = NULL
        cdef int ret = 0

        DSRef = DPCTLFilterSelector_Create(c_str)
        if DSRef is NULL:
            ret = -1  # Filter selector failed to be created
        else:
            DRef = DPCTLDevice_CreateFromSelector(DSRef)
            DPCTLDeviceSelector_Delete(DSRef)
            if (DRef is NULL):
                ret = -2  # Device could not be created
            else:
                ret = self._init_queue_from_DPCTLSyclDeviceRef(DRef, props)
        return ret

    cdef int _init_queue_from_device(self, SyclDevice dev, int props):
        cdef DPCTLSyclDeviceRef DRef = NULL
        # The DRef will be stored in self._device and freed when self._device
        # is garbage collected.
        DRef = DPCTLDevice_Copy(dev.get_device_ref())
        if (DRef is NULL):
            return -2  # Device could not be created
        else:
            return self._init_queue_from_DPCTLSyclDeviceRef(DRef, props)

    cdef int _init_queue_default(self, int props):
        cdef DPCTLSyclDeviceSelectorRef DSRef = DPCTLDefaultSelector_Create()
        cdef int ret = 0
        # The DRef will be stored in self._device and freed when self._device
        # is garbage collected.
        DRef = DPCTLDevice_CreateFromSelector(DSRef)
        DPCTLDeviceSelector_Delete(DSRef)
        if (DRef is NULL):
            ret = -2  # Device could not be created
        else:
            ret = self._init_queue_from_DPCTLSyclDeviceRef(DRef, props)
        return ret

    cdef int _init_queue_from_context_and_device(
        self, SyclContext ctxt, SyclDevice dev, int props
    ):
        cdef DPCTLSyclContextRef CRef = NULL
        cdef DPCTLSyclDeviceRef DRef = NULL
        cdef DPCTLSyclQueueRef QRef = NULL
        CRef = ctxt.get_context_ref()
        DRef = dev.get_device_ref()
        QRef = DPCTLQueue_Create(
            CRef,
            DRef,
            NULL,
            props
        )
        if (QRef is NULL):
            return -4
        self._device = dev
        self._context = ctxt
        self._queue_ref = QRef
        return 0  # normal return

    cdef int _init_queue_from_capsule(self, object cap):
        """
        For named PyCapsule with name "SyclQueueRef", which carries pointer to
        ``sycl::queue`` object, interpreted as ``DPCTLSyclQueueRef``, creates
        corresponding :class:`.SyclQueue`.
        """
        cdef DPCTLSyclContextRef CRef = NULL
        cdef DPCTLSyclDeviceRef DRef = NULL
        cdef DPCTLSyclQueueRef QRef = NULL
        cdef DPCTLSyclQueueRef QRef_copy = NULL
        cdef int ret = 0
        if pycapsule.PyCapsule_IsValid(cap, "SyclQueueRef"):
            QRef = <DPCTLSyclQueueRef> pycapsule.PyCapsule_GetPointer(
                cap, "SyclQueueRef"
            )
            if (QRef is NULL):
                return -5
            ret = pycapsule.PyCapsule_SetName(cap, "used_SyclQueueRef")
            if (ret):
                return -5
            QRef_copy = DPCTLQueue_Copy(QRef)
            if (QRef_copy is NULL):
                return -6
            CRef = DPCTLQueue_GetContext(QRef_copy)
            if (CRef is NULL):
                DPCTLQueue_Delete(QRef_copy)
                return -7
            DRef = DPCTLQueue_GetDevice(QRef_copy)
            if (DRef is NULL):
                DPCTLContext_Delete(CRef)
                DPCTLQueue_Delete(QRef_copy)
                return -8
            self._context = SyclContext._create(CRef)
            self._device = SyclDevice._create(DRef)
            self._queue_ref = QRef_copy
            return 0
        else:
            # __cinit__ checks that capsule is valid, so one can be here only
            # if call to `_init_queue_from_capsule` was made outside of
            # __cinit__ and the capsule was not checked to be valid.
            return -128

    @staticmethod
    cdef SyclQueue _create(DPCTLSyclQueueRef qref):
        """
        This function calls ``DPCTLQueue_Delete(qref)``.
        The user of this function must pass a copy to keep the
        qref argument alive.
        """
        if qref is NULL:
            raise SyclQueueCreationError("Queue creation failed.")
        cdef _SyclQueue ret = _SyclQueue.__new__(_SyclQueue)
        ret._context = SyclContext._create(DPCTLQueue_GetContext(qref))
        ret._device = SyclDevice._create(DPCTLQueue_GetDevice(qref))
        ret._queue_ref = qref
        # ret is a temporary, and will call DPCTLQueue_Delete(qref)
        return SyclQueue(ret)

    @staticmethod
    cdef SyclQueue _create_from_context_and_device(
        SyclContext ctx, SyclDevice dev, int props=0
    ):
        """
        Static factory method to create :class:`dpctl.SyclQueue` instance
        from given :class:`dpctl.SyclContext`, :class:`dpctl.SyclDevice`
        and optional integer ``props`` encoding the queue properties.
        """
        cdef _SyclQueue ret = _SyclQueue.__new__(_SyclQueue)
        cdef DPCTLSyclContextRef cref = ctx.get_context_ref()
        cdef DPCTLSyclDeviceRef dref = dev.get_device_ref()
        cdef DPCTLSyclQueueRef qref = NULL

        qref = DPCTLQueue_Create(
            cref,
            dref,
            NULL,
            props
        )
        if qref is NULL:
            raise SyclQueueCreationError("Queue creation failed.")
        ret._queue_ref = qref
        ret._context = ctx
        ret._device = dev
        return SyclQueue(ret)

    cdef int _populate_args(
        self,
        list args,
        void **kargs,
        _arg_data_type *kargty,
        list _converted
    ):
        cdef int ret = 0
        cdef bytes raw
        cdef object argty
        cdef object raw_arg
        for idx, arg in enumerate(args):
            if isinstance(arg, np.generic):
                # NumPy scalars are passed as their bytes, which are kept
                # alive in ``_converted`` until the arguments are set
                dt = arg.dtype
                if not is_supported_dtype(dt):
                    ret = -1
                    continue
                raw = <bytes>(arg.tobytes())
                argty = _arg_type_by_itemsize.get(len(raw))
                if argty is not None:
                    _converted.append(raw)
                    kargs[idx] = <void*>PyBytes_AS_STRING(raw)
                    kargty[idx] = <_arg_data_type><int>argty
                elif DPCTLRawKernelArg_Available():
                    raw_arg = RawKernelArg(raw)
                    _converted.append(raw_arg)
                    kargs[idx] = <void*>(<size_t>raw_arg._ref)
                    kargty[idx] = _arg_data_type._RAW_KERNEL_ARG
                else:
                    ret = -1
            elif isinstance(arg, ctypes.c_char):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._INT8_T
            elif isinstance(arg, ctypes.c_uint8):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._UINT8_T
            elif isinstance(arg, ctypes.c_short):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._INT16_T
            elif isinstance(arg, ctypes.c_ushort):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._UINT16_T
            elif isinstance(arg, ctypes.c_int):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._INT32_T
            elif isinstance(arg, ctypes.c_uint):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._UINT32_T
            elif isinstance(arg, ctypes.c_longlong):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._INT64_T
            elif isinstance(arg, ctypes.c_ulonglong):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._UINT64_T
            elif isinstance(arg, ctypes.c_float):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._FLOAT
            elif isinstance(arg, ctypes.c_double):
                kargs[idx] = <void*><size_t>(ctypes.addressof(arg))
                kargty[idx] = _arg_data_type._DOUBLE
            elif isinstance(arg, _Memory):
                kargs[idx] = <void*>(<size_t>arg._pointer)
                kargty[idx] = _arg_data_type._VOID_PTR
            elif isinstance(arg, WorkGroupMemory):
                kargs[idx] = <void*>(<size_t>arg._ref)
                kargty[idx] = _arg_data_type._WORK_GROUP_MEMORY
            elif isinstance(arg, LocalAccessor):
                kargs[idx] = <void*>((<LocalAccessor>arg).addressof())
                kargty[idx] = _arg_data_type._LOCAL_ACCESSOR
            elif isinstance(arg, RawKernelArg):
                kargs[idx] = <void*>(<size_t>arg._ref)
                kargty[idx] = _arg_data_type._RAW_KERNEL_ARG
            else:
                ret = -1
        return ret

    cdef int _populate_range(self, size_t Range[3], list S, size_t nS):

        cdef int ret = 0

        if nS == 1:
            Range[0] = <size_t>S[0]
            Range[1] = 1
            Range[2] = 1
        elif nS == 2:
            Range[0] = <size_t>S[0]
            Range[1] = <size_t>S[1]
            Range[2] = 1
        elif nS == 3:
            Range[0] = <size_t>S[0]
            Range[1] = <size_t>S[1]
            Range[2] = <size_t>S[2]
        else:
            ret = -1

        return ret

    cdef cpp_bool equals(self, SyclQueue q):
        """ Returns true if the :class:`.SyclQueue` argument ``q`` has the
            same ``._queue_ref`` attribute as this :class:`.SyclQueue`.
        """
        return DPCTLQueue_AreEq(self._queue_ref, q.get_queue_ref())

    def __eq__(self, other):
        """
        Returns True if two :class:`dpctl.SyclQueue` compared arguments have
        the same underlying ``DPCTLSyclQueueRef`` object.

        Returns:
            bool:
                ``True`` if the two :class:`dpctl.SyclQueue` objects
                point to the same ``DPCTLSyclQueueRef`` object, otherwise
                ``False``.
        """
        if isinstance(other, SyclQueue):
            return self.equals(<SyclQueue> other)
        else:
            return False

    @property
    def backend(self):
        """ Returns the ``backend_type`` enum value for this queue.

        Returns:
            backend_type:
                The backend for the queue.
        """
        cdef _backend_type BE = DPCTLQueue_GetBackend(self._queue_ref)
        if BE == _backend_type._OPENCL:
            return backend_type.opencl
        elif BE == _backend_type._LEVEL_ZERO:
            return backend_type.level_zero
        elif BE == _backend_type._CUDA:
            return backend_type.cuda
        elif BE == _backend_type._HIP:
            return backend_type.hip
        elif BE == _backend_type._OPENMP:
            return backend_type.openmp
        else:
            raise ValueError("Unknown backend type.")

    @property
    def sycl_context(self):
        """
        Returns :class:`SyclContext` underlying this queue.

        Returns:
            :class:`SyclContext`
                SYCL context underlying this queue
        """
        return self._context

    @property
    def sycl_device(self):
        """
        Returns :class:`.SyclDevice` targeted by this queue.

        Returns:
            :class:`SyclDevice`
                SYCL device targeted by this queue
        """
        return self._device

    cpdef SyclContext get_sycl_context(self):
        return self._context

    cpdef SyclDevice get_sycl_device(self):
        return self._device

    cdef DPCTLSyclQueueRef get_queue_ref(self):
        return self._queue_ref

    def addressof_ref(self):
        """
        Returns the address of the C API ``DPCTLSyclQueueRef`` pointer as
        integral value of type ``size_t``.

        Returns:
            int:
                The address of the ``DPCTLSyclQueueRef`` object used to create
                this :class:`dpctl.SyclQueue` object cast to ``size_t`` type.
        """
        return <size_t>self._queue_ref

    cpdef SyclEvent keep_args_alive(self, object args, object depends=None):
        """ SyclQueue.keep_args_alive(args, depends=None)

        Keeps objects in ``args`` alive until the work on this queue that uses
        them completes.

        Args:
            args (object):
                Python object to keep alive, typically a tuple of the arguments
                passed to an offloaded task.
            depends (Iterable[dpctl.SyclEvent], optional):
                Gating events. On an out-of-order queue these decide when the
                objects stop being used, so every task using them must be
                covered. Default: ``None``.

        Returns:
            dpctl.SyclEvent:
                An event that completes once ``args`` have stopped being used.
                Its completion does not mean that ``args`` were released, only
                that releasing them has come due.

        Raises:
            TypeError:
                If ``depends`` is not an iterable of :class:`dpctl.SyclEvent`.
            RuntimeError:
                If the release could not be scheduled. The reference taken on
                ``args`` is then leaked deliberately, as the work using them
                may still be running.

        Increments the reference count of ``args`` and defers the matching
        decrement until an empty kernel, submitted to this queue after
        ``depends``, has completed. On an in-order queue it is ordered after
        everything submitted before it, so ``depends`` may be omitted.

        It is suggested to call this on the queue running the work that uses
        ``args``: the kernel is ordered only against work submitted to the queue
        it goes to, so on any other queue ``depends`` alone gates the release.

        :Example:
            .. code-block:: python

                import dpctl

                q = dpctl.SyclQueue()
                e = q.submit_async(kernel, [x_usm], [n])
                q.keep_args_alive((x_usm,), [e])

                # an in-order queue needs no event
                q_in_order = dpctl.SyclQueue(property="in_order")
                q_in_order.submit_async(kernel, [y_usm], [n])
                q_in_order.keep_args_alive((y_usm,))

        .. note::
            On a free-threaded build, the thread dropping the reference does not
            own the object, so its ``__del__`` may run later than the decrement.
        """
        cdef size_t nDE = 0
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclQueueRef QRef = self.get_queue_ref()
        cdef PyObject *args_raw = NULL
        cdef int status = -1
        cdef tuple dep_events = ()

        if depends is not None:
            # a copy, so that its length is that of what it iterates over
            dep_events = tuple(depends)
        nDE = len(dep_events)

        if nDE > 0:
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if not depEvents:
                raise MemoryError()
            for idx, de in enumerate(dep_events):
                if isinstance(de, SyclEvent):
                    depEvents[idx] = (<SyclEvent>de).get_event_ref()
                else:
                    free(depEvents)
                    raise TypeError(
                        "An iterable of dpctl.SyclEvent is expected"
                    )

        # increment reference counts to list of arguments
        Py_INCREF(args)
        args_raw = <PyObject *>args

        # schedule decrement
        with nogil:
            ERef = async_dec_ref(
                QRef, &args_raw, 1, depEvents, nDE, &status
            )

        free(depEvents)
        if status != 0:
            # nothing will drop the reference taken above, and it is leaked
            # deliberately: the work in depends, and whatever this queue has
            # already been given, may still be using args
            raise RuntimeError("Could not schedule keep_args_alive")

        return SyclEvent._create(ERef)

    cpdef SyclEvent _submit_keep_args_alive(
        self,
        object args,
        list dEvents
    ):
        """ SyclQueue._submit_keep_args_alive(args, events)

        Keeps objects in ``args`` alive until tasks associated with events
        complete.

        Args:
            args(object):
                Python object to keep alive.
                Typically a tuple with arguments to offloaded tasks
            events(tuple[dpctl.SyclEvent]):
                Gating events.
                The list or tuple of events associated with tasks
                working on Python objects collected in ``args``.
        Returns:
            dpctl.SyclEvent
               An event for an empty kernel submitted to this queue after
               ``events``. It says when ``args`` stop being used, not when they
               were released: see :meth:`dpctl.SyclQueue.keep_args_alive` for
               when the reference taken is dropped.

        .. deprecated:: 0.24.0
           The method is deprecated, use
           :meth:`dpctl.SyclQueue.keep_args_alive` instead, which this now
           calls and which behaves identically.
        """
        warnings.warn(
            "dpctl.SyclQueue._submit_keep_args_alive is deprecated and will "
            "be removed in a future release. Use "
            "dpctl.SyclQueue.keep_args_alive instead.",
            DeprecationWarning,
            # a cpdef method has no frame, so the caller's is the first
            stacklevel=1,
        )

        return self.keep_args_alive(args, dEvents)

    cpdef SyclEvent submit_async(
        self,
        SyclKernel kernel,
        list args,
        list gS,
        list lS=None,
        list dEvents=None
    ):
        """
        Asynchronously submit :class:`dpctl.compiler.SyclKernel` for execution.

        Args:
            kernel (dpctl.compiler.SyclKernel):
                SYCL kernel object
            args (list[object]):
                List of kernel arguments. A NumPy scalar is passed as its
                bytes, and must match the type of the kernel parameter.
            gS (list[int]):
                Global iteration range. Must be a list of length 1, 2, or 3.
            lS (list[int], optional):
                Local iteration range. Must be ``None`` or have the same
                length as ``gS`` and each element of ``gS`` must be divisible
                by respective element of ``lS``.
            dEvents (list[dpctl.SyclEvent], optional):
                List of events indicating ordering of this task relative
                to tasks associated with specified events.

        Returns:
            dpctl.SyclEvent:
                An event associated with submission of the kernel.

        .. note::
            One must ensure that the lifetime of all kernel arguments
            extends after the submitted task completes. It is not a concern for
            scalar arguments since they are passed by value, but for
            objects representing USM allocations which are passed to the kernel
            as unified address space pointers.

            One way of accomplishing this is to use
            :meth:`dpctl.SyclQueue.keep_args_alive`.

        Raises:
            ValueError:
                If the number of arguments in ``args`` does not match the
                number of arguments the kernel takes. A
                :class:`dpctl.LocalAccessor` may stand for up to 4 arguments,
                and the number of arguments of a kernel that can not be
                queried is not checked.
            TypeError:
                If an argument in ``args`` is of an unsupported type, such as
                a Python scalar.
            SyclKernelSubmitError:
                If ``kernel`` does not reference a ``sycl::kernel``, or if
                submission to the queue fails.
        """
        cdef void **kargs = NULL
        cdef _arg_data_type *kargty = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef DPCTLSyclEventRef Eref = NULL
        cdef int ret = 0
        cdef size_t gRange[3]
        cdef size_t lRange[3]
        cdef size_t nGS = len(gS)
        cdef size_t nLS = len(lS) if lS is not None else 0
        cdef size_t nDE = len(dEvents) if dEvents is not None else 0
        cdef size_t nArgs = len(args)
        cdef size_t nKA = 0
        cdef size_t nLA = 0
        cdef size_t i
        cdef list _converted = []

        if kernel.get_kernel_ref() is NULL:
            raise SyclKernelSubmitError(
                "The kernel can not be submitted, as it does not reference a "
                "``sycl::kernel``."
            )

        # Allocate the arrays to be sent to DPCTLQueue_Submit
        kargs = <void**>malloc(len(args) * sizeof(void*))
        if not kargs:
            raise MemoryError()
        kargty = (
            <_arg_data_type*>malloc(len(args)*sizeof(_arg_data_type))
        )
        if not kargty:
            free(kargs)
            raise MemoryError()
        # Create the array of dependent events if any
        if dEvents is not None and nDE > 0:
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if not depEvents:
                free(kargs)
                free(kargty)
                raise MemoryError()
            else:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        free(kargs)
                        free(kargty)
                        free(depEvents)
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )

        # populate the args and argstype arrays
        ret = self._populate_args(args, kargs, kargty, _converted)
        if ret == -1:
            free(kargs)
            free(kargty)
            free(depEvents)
            for arg in args:
                if (
                    isinstance(arg, (int, float, complex))
                    and not isinstance(arg, np.generic)
                ):
                    raise TypeError(
                        "Python scalars are not supported as kernel "
                        "arguments; pass a NumPy scalar matching the kernel "
                        "parameter type"
                    )
            raise TypeError("Unsupported type for a kernel argument")

        # the backend may not detect missing arguments, so check the number
        # of arguments here. In a kernel compiled from SYCL source, a
        # LocalAccessor is 4 arguments, while it is 1 in other kernels.
        nKA = DPCTLKernel_GetNumArgs(kernel.get_kernel_ref())
        if nKA != <size_t>-1:
            for i in range(nArgs):
                if kargty[i] == _arg_data_type._LOCAL_ACCESSOR:
                    nLA += 1
            if nArgs > nKA or nArgs + 3 * nLA < nKA:
                free(kargs)
                free(kargty)
                free(depEvents)
                msg = (
                    f"Kernel '{kernel.get_function_name()}' takes {nKA} "
                    f"argument(s), got {nArgs}."
                )
                if nLA > 0:
                    msg += (
                        f" {nLA} of them are dpctl.LocalAccessor, which is 4 "
                        "arguments in a kernel compiled from SYCL source and "
                        "1 in other kernels."
                    )
                raise ValueError(msg)

        if lS is None:
            ret = self._populate_range(gRange, gS, nGS)
            if ret == -1:
                free(kargs)
                free(kargty)
                free(depEvents)
                raise SyclKernelInvalidRangeError(
                    "Range with ", nGS, " not allowed. Range can only have "
                    "between one and three dimensions."
                )
            Eref = DPCTLQueue_SubmitRange(
                kernel.get_kernel_ref(),
                self.get_queue_ref(),
                kargs,
                kargty,
                len(args),
                gRange,
                nGS,
                depEvents,
                nDE
            )
        else:
            ret = self._populate_range(gRange, gS, nGS)
            if ret == -1:
                free(kargs)
                free(kargty)
                free(depEvents)
                raise SyclKernelInvalidRangeError(
                    "Range with ", nGS, " not allowed. Range can only have "
                    "between one and three dimensions."
                )
            ret = self._populate_range(lRange, lS, nLS)
            if ret == -1:
                free(kargs)
                free(kargty)
                free(depEvents)
                raise SyclKernelInvalidRangeError(
                    "Range with ", nLS, " not allowed. Range can only have "
                    "between one and three dimensions."
                )
            if nGS != nLS:
                free(kargs)
                free(kargty)
                free(depEvents)
                raise ValueError(
                    "Local and global ranges need to have same "
                    "number of dimensions."
                )
            Eref = DPCTLQueue_SubmitNDRange(
                kernel.get_kernel_ref(),
                self.get_queue_ref(),
                kargs,
                kargty,
                len(args),
                gRange,
                lRange,
                nGS,
                depEvents,
                nDE
            )
        free(kargs)
        free(kargty)
        free(depEvents)

        if Eref is NULL:
            raise SyclKernelSubmitError(
                "Kernel submission to Sycl queue failed."
            )

        return SyclEvent._create(Eref)

    cpdef SyclEvent submit(
        self,
        SyclKernel kernel,
        list args,
        list gS,
        list lS=None,
        list dEvents=None
    ):
        """
        Submit :class:`dpctl.compiler.SyclKernel` for execution.

        Args:
            kernel (dpctl.compiler.SyclKernel):
                SYCL kernel object
            args (list[object]):
                List of kernel arguments. A NumPy scalar is passed as its
                bytes, and must match the type of the kernel parameter.
            gS (list[int]):
                Global iteration range. Must be a list of length 1, 2, or 3.
            lS (list[int], optional):
                Local iteration range. Must be ``None`` or have the same
                length as ``gS`` and each element of ``gS`` must be divisible
                by respective element of ``lS``.
            dEvents (list[dpctl.SyclEvent], optional):
                List of events indicating ordering of this task relative
                to tasks associated with specified events.

        Returns:
            dpctl.SyclEvent:
                An event which is always complete. May be ignored.

        .. note::
            :meth:`dpctl.SyclQueue.submit` is a synchronizing method.
            Use :meth:`dpctl.SyclQueue.submit_async` to avoid synchronization.

        Raises:
            ValueError:
                If the number of arguments in ``args`` does not match the
                number of arguments the kernel takes. A
                :class:`dpctl.LocalAccessor` may stand for up to 4 arguments,
                and the number of arguments of a kernel that can not be
                queried is not checked.
            TypeError:
                If an argument in ``args`` is of an unsupported type, such as
                a Python scalar.
            SyclKernelSubmitError:
                If ``kernel`` does not reference a ``sycl::kernel``, or if
                submission to the queue fails.
        """
        cdef SyclEvent e = self.submit_async(kernel, args, gS, lS, dEvents)
        e.wait()
        return e

    cpdef void wait(self):
        with nogil:
            DPCTLQueue_Wait(self._queue_ref)

    cpdef memcpy(self, dest, src, size_t count):
        """Copy memory from `src` to `dst`"""
        cdef DPCTLSyclEventRef ERef = NULL

        ERef = _memcpy_impl(<SyclQueue>self, dest, src, count, NULL, 0)
        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.memcpy operation encountered an error"
            )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef SyclEvent memcpy_async(
        self, dest, src, size_t count, list dEvents=None
    ):
        """Copy memory from ``src`` to ``dst``

        .. note::
            Neither ``src`` nor ``dest`` is kept alive while the copy runs.
            Pass them to :meth:`dpctl.SyclQueue.keep_args_alive` with the
            returned event, or wait on the event, before releasing them.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef size_t nDE = 0

        if dEvents is None:
            ERef = _memcpy_impl(<SyclQueue>self, dest, src, count, NULL, 0)
        else:
            nDE = len(dEvents)
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if depEvents is NULL:
                raise MemoryError()
            try:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )
                ERef = _memcpy_impl(self, dest, src, count, depEvents, nDE)
            finally:
                free(depEvents)

        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.memcpy operation encountered an error"
            )

        return SyclEvent._create(ERef)

    cpdef copy(self, dest, src, size_t count, dtype="u1"):
        """Copy ``count`` elements of type ``dtype`` from ``src`` to
        ``dest`` and wait.

        Internally, this dispatches ``sycl::queue::copy``. The number of
        bytes transferred is ``count`` multiplied by the size of ``dtype``.
        The default ``dtype`` of ``"u1"`` (a single byte) makes the default
        a byte-wise copy.

        This is a synchronizing variant corresponding to
        :meth:`dpctl.SyclQueue.copy_async`.

        Args:
            dest:
                Destination USM object or Python object supporting
                writable buffer protocol.
            src:
                Source USM object or Python object supporting buffer
                protocol.
            count (int):
                Number of elements to copy.
            dtype (optional):
                Data type of the elements to copy, anything accepted by
                :class:`numpy.dtype`. Determines the element size used to
                convert ``count`` into a byte count.
                Defaults to ``"u1"`` (one byte per element).

        Raises:
            ValueError:
                If ``count`` elements of ``dtype`` do not fit in ``src``
                or ``dest``.
        """
        cdef DPCTLSyclEventRef ERef = NULL

        ERef = _copy_impl(<SyclQueue>self, dest, src, count, NULL, 0, dtype)
        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.copy operation encountered an error"
            )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef SyclEvent copy_async(
        self, dest, src, size_t count, list dEvents=None, dtype="u1"
    ):
        """Copy ``count`` elements of type ``dtype`` from ``src`` to
        ``dest`` asynchronously.

        Internally, this dispatches ``sycl::queue::copy``. The number of
        bytes transferred is ``count`` multiplied by the size of ``dtype``.
        The default ``dtype`` of ``"u1"`` (a single byte) makes the default
        a byte-wise copy.

        Args:
            dest:
                Destination USM object or Python object supporting
                writable buffer protocol.
            src:
                Source USM object or Python object supporting buffer
                protocol.
            count (int):
                Number of elements to copy.
            dEvents (list[dpctl.SyclEvent], optional):
                Events that this copy depends on.
            dtype (optional):
                Data type of the elements to copy, anything accepted by
                :class:`numpy.dtype`. Determines the element size used to
                convert ``count`` into a byte count.
                Defaults to ``"u1"`` (one byte per element).

        Returns:
            dpctl.SyclEvent:
                Event associated with the copy operation.

        Raises:
            ValueError:
                If ``count`` elements of ``dtype`` do not fit in ``src``
                or ``dest``.

        .. note::
            Neither ``src`` nor ``dest`` is kept alive while the copy runs.
            Pass them to :meth:`dpctl.SyclQueue.keep_args_alive` with the
            returned event, or wait on the event, before releasing them.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef size_t nDE = 0

        if dEvents is None:
            ERef = _copy_impl(<SyclQueue>self, dest, src, count, NULL, 0, dtype)
        else:
            nDE = len(dEvents)
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if depEvents is NULL:
                raise MemoryError()
            try:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )
                ERef = _copy_impl(self, dest, src, count, depEvents, nDE, dtype)
            finally:
                free(depEvents)

        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.copy operation encountered an error"
            )

        return SyclEvent._create(ERef)

    cpdef fill(self, dest, value, size_t count, dtype="u1"):
        """Fill ``dest`` with ``count`` copies of ``value`` and wait.

        Internally, this dispatches ``sycl::queue::fill``, which sets each of
        the ``count`` elements of ``dest`` to ``value``. The number of bytes
        written is ``count`` multiplied by the size of ``dtype``. The default
        ``dtype`` of ``"u1"`` (a single byte) makes the default a byte-wise
        fill, analogous to ``memset``.

        This is a synchronizing variant corresponding to
        :meth:`dpctl.SyclQueue.fill_async`.

        Args:
            dest (dpctl.memory._Memory):
                Destination USM allocation to fill.
            value:
                Value used to fill ``dest``, converted to ``dtype``. Integral
                ``dtype`` values expect an integer, floating-point ones a real
                number and complex ones a complex number. Other data types are
                converted by NumPy.
            count (int):
                Number of elements to fill.
            dtype (optional):
                Data type of the fill elements, anything accepted by
                :class:`numpy.dtype` of 1, 2, 4, 8, or 16 bytes. Determines
                the element size and how ``value`` is interpreted.
                Defaults to ``"u1"`` (one byte per element).

        Raises:
            TypeError:
                If ``dest`` is not a ``dpctl.memory._Memory`` USM allocation.
            ValueError:
                If ``dtype`` is unrecognized, or ``value`` cannot be
                represented as ``dtype``.
            OverflowError:
                If ``count`` is negative.
            RuntimeError:
                If the fill operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL

        ERef = _fill_impl(<SyclQueue>self, dest, value, count, dtype, NULL, 0)
        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.fill operation encountered an error"
            )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef SyclEvent fill_async(
        self, dest, value, size_t count, list dEvents=None, dtype="u1"
    ):
        """Fill ``dest`` with ``count`` copies of ``value`` asynchronously.

        Internally, this dispatches ``sycl::queue::fill``, which sets each of
        the ``count`` elements of ``dest`` to ``value``. The number of bytes
        written is ``count`` multiplied by the size of ``dtype``. The default
        ``dtype`` of ``"u1"`` (a single byte) makes the default a byte-wise
        fill, analogous to ``memset``.

        Note:
            The returned event does not keep ``dest`` alive. Keep ``dest``
            alive until the event completes, otherwise its USM allocation
            may be freed mid-operation, causing a use-after-free.

        Args:
            dest (dpctl.memory._Memory):
                Destination USM allocation to fill.
            value:
                Value used to fill ``dest``, converted to ``dtype``. Integral
                ``dtype`` values expect an integer, floating-point ones a real
                number and complex ones a complex number. Other data types are
                converted by NumPy.
            count (int):
                Number of elements to fill.
            dEvents (list[dpctl.SyclEvent], optional):
                Events that this fill depends on.
            dtype (optional):
                Data type of the fill elements, anything accepted by
                :class:`numpy.dtype` of 1, 2, 4, 8, or 16 bytes. Determines
                the element size and how ``value`` is interpreted.
                Defaults to ``"u1"`` (one byte per element).

        Returns:
            dpctl.SyclEvent:
                Event associated with the fill operation.

        Raises:
            TypeError:
                If ``dest`` is not a ``dpctl.memory._Memory`` USM allocation,
                or ``dEvents`` is not a sequence of :class:`dpctl.SyclEvent`.
            ValueError:
                If ``dtype`` is unrecognized, or ``value`` cannot be
                represented as ``dtype``.
            OverflowError:
                If ``count`` is negative.
            RuntimeError:
                If the fill operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef size_t nDE = 0

        if dEvents is None:
            ERef = _fill_impl(
                <SyclQueue>self, dest, value, count, dtype, NULL, 0
            )
        else:
            nDE = len(dEvents)
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if depEvents is NULL:
                raise MemoryError()
            try:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )
                ERef = _fill_impl(
                    <SyclQueue>self, dest, value, count, dtype, depEvents, nDE
                )
            finally:
                free(depEvents)

        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.fill_async operation encountered an error"
            )

        return SyclEvent._create(ERef)

    cpdef memset(self, mem, int val, size_t count=0):
        """Fill USM allocation ``mem`` with the byte value ``val`` and wait.

        Internally, this dispatches ``sycl::queue::memset``. The operation is
        byte-wise: ``count`` bytes are set, each to the same value ``val``.

        This is a synchronizing variant corresponding to
        :meth:`dpctl.SyclQueue.memset_async`.

        Args:
            mem:
                Destination USM allocation, an instance of
                :class:`dpctl.memory._Memory`.
            val (int):
                Value to fill ``mem`` with. Following ``sycl::queue::memset``,
                it is interpreted as an ``unsigned char``, i.e. only the least
                significant byte is used.
            count (int, optional):
                Number of bytes to fill. If ``0`` or greater than the size of
                ``mem``, the whole allocation is filled. Default: ``0``.

        Raises:
            TypeError:
                If ``mem`` is not an instance of :class:`dpctl.memory._Memory`.
            OverflowError:
                If ``val`` does not fit in a C ``int`` or ``count`` is
                negative.
            RuntimeError:
                If the memset operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef uint8_t byte_val = <uint8_t>val

        ERef = _memset_impl(<SyclQueue>self, mem, byte_val, count, NULL, 0)
        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.memset operation encountered an error"
            )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef SyclEvent memset_async(
        self, mem, int val, size_t count=0, list dEvents=None
    ):
        """Fill USM allocation ``mem`` with the byte value ``val``
        asynchronously.

        Internally, this dispatches ``sycl::queue::memset``. The operation is
        byte-wise: ``count`` bytes are set, each to the same value ``val``.

        Note:
            The returned event does not keep ``mem`` alive. Keep ``mem``
            alive until the event completes, otherwise its USM allocation
            may be freed mid-operation, causing a use-after-free.

        Args:
            mem:
                Destination USM allocation, an instance of
                :class:`dpctl.memory._Memory`.
            val (int):
                Value to fill ``mem`` with. Following ``sycl::queue::memset``,
                it is interpreted as an ``unsigned char``, i.e. only the least
                significant byte is used.
            count (int, optional):
                Number of bytes to fill. If ``0`` or greater than the size of
                ``mem``, the whole allocation is filled. Default: ``0``.
            dEvents (list[dpctl.SyclEvent], optional):
                Events that this operation depends on.

        Returns:
            dpctl.SyclEvent:
                Event associated with the memset operation.

        Raises:
            TypeError:
                If ``mem`` is not an instance of :class:`dpctl.memory._Memory`,
                or ``dEvents`` is not a sequence of :class:`dpctl.SyclEvent`.
            OverflowError:
                If ``val`` does not fit in a C ``int`` or ``count`` is
                negative.
            RuntimeError:
                If the memset operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef size_t nDE = 0
        cdef uint8_t byte_val = <uint8_t>val

        if dEvents is None:
            ERef = _memset_impl(<SyclQueue>self, mem, byte_val, count, NULL, 0)
        else:
            nDE = len(dEvents)
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if depEvents is NULL:
                raise MemoryError()
            try:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )
                ERef = _memset_impl(
                    <SyclQueue>self, mem, byte_val, count, depEvents, nDE
                )
            finally:
                free(depEvents)

        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.memset_async operation encountered an error"
            )

        return SyclEvent._create(ERef)

    cpdef prefetch(self, mem, size_t count=0):
        """Prefetch ``count`` bytes of USM allocation ``mem`` to the device
        of this queue and wait.

        Internally, this dispatches ``sycl::queue::prefetch``.

        This is a synchronizing variant corresponding to
        :meth:`dpctl.SyclQueue.prefetch_async`.

        Args:
            mem:
                USM allocation to prefetch, an instance of
                :class:`dpctl.memory._Memory`.
            count (int, optional):
                Number of bytes to prefetch. If ``0`` or greater than the
                size of ``mem``, the whole allocation is prefetched.
                Default: ``0``.

        Raises:
            TypeError:
                If ``mem`` is not an instance of :class:`dpctl.memory._Memory`.
            OverflowError:
                If ``count`` is negative.
            RuntimeError:
                If the prefetch operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL

        ERef = _prefetch_impl(<SyclQueue>self, mem, count, NULL, 0)
        if (ERef is NULL):
            raise RuntimeError("SyclQueue.prefetch encountered an error")
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef SyclEvent prefetch_async(
        self, mem, size_t count=0, list dEvents=None
    ):
        """Prefetch ``count`` bytes of USM allocation ``mem`` to the device
        of this queue asynchronously.

        Internally, this dispatches ``sycl::queue::prefetch``.

        Note:
            The returned event does not keep ``mem`` alive. Keep ``mem``
            alive until the event completes, otherwise its USM allocation
            may be freed mid-operation, causing a use-after-free.

        Args:
            mem:
                USM allocation to prefetch, an instance of
                :class:`dpctl.memory._Memory`.
            count (int, optional):
                Number of bytes to prefetch. If ``0`` or greater than the
                size of ``mem``, the whole allocation is prefetched.
                Default: ``0``.
            dEvents (list[dpctl.SyclEvent], optional):
                Events that this operation depends on.

        Returns:
            dpctl.SyclEvent:
                Event associated with the prefetch operation.

        Raises:
            TypeError:
                If ``mem`` is not an instance of :class:`dpctl.memory._Memory`,
                or ``dEvents`` is not a sequence of :class:`dpctl.SyclEvent`.
            OverflowError:
                If ``count`` is negative.
            RuntimeError:
                If the prefetch operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef size_t nDE = 0

        if dEvents is None:
            ERef = _prefetch_impl(<SyclQueue>self, mem, count, NULL, 0)
        else:
            nDE = len(dEvents)
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if depEvents is NULL:
                raise MemoryError()
            try:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )
                ERef = _prefetch_impl(
                    <SyclQueue>self, mem, count, depEvents, nDE
                )
            finally:
                free(depEvents)

        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.prefetch_async operation encountered an error"
            )

        return SyclEvent._create(ERef)

    cpdef mem_advise(self, mem, size_t count, int advice):
        """Give the device of this queue the advice ``advice`` about
        ``count`` bytes of USM allocation ``mem`` and wait.

        Internally, this dispatches ``sycl::queue::mem_advise``.

        This is a synchronizing variant corresponding to
        :meth:`dpctl.SyclQueue.mem_advise_async`.

        Args:
            mem:
                USM allocation to advise on, an instance of
                :class:`dpctl.memory._Memory`.
            count (int):
                Number of bytes to advise on. If ``0`` or greater than the
                size of ``mem``, the advice applies to the whole allocation.
            advice (int):
                Device-defined advice. ``0`` reverts the allocation to the
                default behavior.

        Raises:
            TypeError:
                If ``mem`` is not an instance of :class:`dpctl.memory._Memory`.
            OverflowError:
                If ``count`` is negative or ``advice`` does not fit in a C
                ``int``.
            RuntimeError:
                If the ``mem_advise`` operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL

        ERef = _mem_advise_impl(<SyclQueue>self, mem, count, advice, NULL, 0)
        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.mem_advise operation encountered an error"
            )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef SyclEvent mem_advise_async(
        self, mem, size_t count, int advice, list dEvents=None
    ):
        """Give the device of this queue the advice ``advice`` about
        ``count`` bytes of USM allocation ``mem`` asynchronously.

        Internally, this dispatches ``sycl::queue::mem_advise``.

        Note:
            The returned event does not keep ``mem`` alive. Keep ``mem``
            alive until the event completes, otherwise its USM allocation
            may be freed mid-operation, causing a use-after-free.

        Args:
            mem:
                USM allocation to advise on, an instance of
                :class:`dpctl.memory._Memory`.
            count (int):
                Number of bytes to advise on. If ``0`` or greater than the
                size of ``mem``, the advice applies to the whole allocation.
            advice (int):
                Device-defined advice. ``0`` reverts the allocation to the
                default behavior.
            dEvents (list[dpctl.SyclEvent], optional):
                Events that this operation depends on.

        Returns:
            dpctl.SyclEvent:
                Event associated with the ``mem_advise`` operation.

        Raises:
            TypeError:
                If ``mem`` is not an instance of :class:`dpctl.memory._Memory`,
                or ``dEvents`` is not a sequence of :class:`dpctl.SyclEvent`.
            OverflowError:
                If ``count`` is negative or ``advice`` does not fit in a C
                ``int``.
            RuntimeError:
                If the ``mem_advise`` operation encountered an error.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef size_t nDE = 0

        if dEvents is None:
            ERef = _mem_advise_impl(
                <SyclQueue>self, mem, count, advice, NULL, 0
            )
        else:
            nDE = len(dEvents)
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if depEvents is NULL:
                raise MemoryError()
            try:
                for idx, de in enumerate(dEvents):
                    if isinstance(de, SyclEvent):
                        depEvents[idx] = (<SyclEvent>de).get_event_ref()
                    else:
                        raise TypeError(
                            "A sequence of dpctl.SyclEvent is expected"
                        )
                ERef = _mem_advise_impl(
                    <SyclQueue>self, mem, count, advice, depEvents, nDE
                )
            finally:
                free(depEvents)

        if (ERef is NULL):
            raise RuntimeError(
                "SyclQueue.mem_advise_async operation encountered an error"
            )

        return SyclEvent._create(ERef)

    @property
    def is_in_order(self):
        """``True`` if :class:`.SyclQueue`` is in-order,
        ``False`` if it is out-of-order.

        :Example:

            ..code-block:: python

                >>> import dpctl
                >>> q = dpctl.SyclQueue("cpu")
                >>> q.is_in_order
                False
                >>> q = dpctl.SyclQueue("cpu", property="in_order")
                >>> q.is_in_order
                True

        Returns:
            bool:
                Indicates whether this :class:`.SyclQueue` was created
                with ``property="in_order"``.

        .. note::
            Unless requested otherwise, :class:`.SyclQueue` is constructed
            to support out-of-order execution.
        """
        return DPCTLQueue_IsInOrder(self._queue_ref)

    @property
    def has_enable_profiling(self):
        """
        ``True`` if :class:`.SyclQueue` was constructed with
        ``"enabled_profiling"`` property, ``False`` otherwise.

        :Example:

            ..code-block:: python

                >>> import dpctl
                >>> q = dpctl.SyclQueue("cpu")
                >>> q.has_enable_profiling
                False
                >>> q = dpctl.SyclQueue("cpu", property="enable_profiling")
                >>> q.has_enable_profiling
                True

        Returns:
            bool:
                Whether profiling information for tasks submitted
                to this :class:`.SyclQueue` is being collected.

        .. note::
            Profiling information can be accessed using
            properties
            :attr:`dpctl.SyclEvent.profiling_info_submit`,
            :attr:`dpctl.SyclEvent.profiling_info_start`, and
            :attr:`dpctl.SyclEvent.profiling_info_end`. It is
            also necessary for proper working of
            :class:`dpctl.SyclTimer`.

            Collection of profiling information is not enabled
            by default.
        """
        return DPCTLQueue_HasEnableProfiling(self._queue_ref)

    @property
    def __name__(self):
        "The name of :class:`dpctl.SyclQueue` object"
        return "SyclQueue"

    def __repr__(self):
        cdef cpp_bool in_order = DPCTLQueue_IsInOrder(self._queue_ref)
        cdef cpp_bool en_prof = DPCTLQueue_HasEnableProfiling(self._queue_ref)
        if in_order or en_prof:
            prop = []
            if in_order:
                prop.append("in_order")
            if en_prof:
                prop.append("enable_profiling")
            return (
                f"<dpctl.{self.__name__} at {hex(id(self))}, property={prop}>"
            )
        else:
            return f"<dpctl.{self.__name__} at {hex(id(self))}>"

    def __hash__(self):
        """
        Returns a hash value by hashing the underlying ``sycl::queue`` object.

        Returns:
            int:
                Hash value of this :class:`.SyclQueue` instance
        """
        return DPCTLQueue_Hash(self._queue_ref)

    def __reduce__(self):
        """Pickles the queue's context, device, and properties.

        Raises:
            pickle.PicklingError: if the queue's device is not a root device,
                or its context is not the default context of that device.
        """
        cdef DPCTLSyclContextRef CRef = NULL
        cdef bint is_default_ctx = False
        if self._device.parent_device is not None:
            raise pickle.PicklingError(
                f"Cannot pickle {self!r}: its device is not a root device"
            )
        CRef = DPCTLDeviceMgr_GetCachedContext(self._device.get_device_ref())
        if CRef is not NULL:
            is_default_ctx = DPCTLContext_AreEq(
                CRef, self._context.get_context_ref()
            )
            DPCTLContext_Delete(CRef)
        if not is_default_ctx:
            raise pickle.PicklingError(
                f"Cannot pickle {self!r}: its context is not the default "
                "context of its device"
            )
        props = []
        if DPCTLQueue_IsInOrder(self._queue_ref):
            props.append("in_order")
        if DPCTLQueue_HasEnableProfiling(self._queue_ref):
            props.append("enable_profiling")
        return _rebuild_queue, (self._context, self._device, tuple(props))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    def _get_capsule(self):
        cdef DPCTLSyclQueueRef QRef = NULL
        QRef = DPCTLQueue_Copy(self._queue_ref)
        if (QRef is NULL):
            raise ValueError("SyclQueue copy failed.")
        return pycapsule.PyCapsule_New(
            <void *>QRef, "SyclQueueRef", &_queue_capsule_deleter
        )

    cpdef SyclEvent submit_barrier(self, dependent_events=None):
        """
        Submits a barrier to this queue.

        Args:
            dependent_events:
                list[dpctl.SyclEvent]:
                    List or tuple of events that must complete
                    before this task may begin execution.

        Returns:
            dpctl.SyclEvent:
                Event associated with the submitted task
        """
        cdef DPCTLSyclEventRef *depEvents = NULL
        cdef DPCTLSyclEventRef ERef = NULL
        cdef size_t nDE = 0
        # Create the array of dependent events if any
        if (dependent_events is None or
            (isinstance(dependent_events, collections.abc.Sequence) and
             all([type(de) is SyclEvent for de in dependent_events]))):
            nDE = 0 if dependent_events is None else len(dependent_events)
        else:
            raise TypeError(
                "dependent_events must either None, or a sequence of "
                "`dpctl.SyclEvent` objects"
            )
        if nDE > 0:
            depEvents = (
                <DPCTLSyclEventRef*>malloc(nDE*sizeof(DPCTLSyclEventRef))
            )
            if not depEvents:
                raise MemoryError()
            else:
                for idx, de in enumerate(dependent_events):
                    depEvents[idx] = (<SyclEvent>de).get_event_ref()

        ERef = DPCTLQueue_SubmitBarrierForEvents(
            self.get_queue_ref(), depEvents, nDE)
        if (depEvents is not NULL):
            free(depEvents)
        if ERef is NULL:
            raise SyclKernelSubmitError(
                "Barrier submission to Sycl queue failed."
            )

        return SyclEvent._create(ERef)

    @staticmethod
    def is_get_last_event_available():
        """Returns ``True`` if dpctl was built with a compiler that supports
        the DPC++ ``sycl_ext_oneapi_in_order_queue_events`` extension used by
        :meth:`dpctl.SyclQueue.get_last_event`.
        """
        return DPCTLQueue_GetLastEvent_Available()

    def get_last_event(self):
        """
        get_last_event()

        Returns the event of the last command submitted to an in-order queue.

        Wraps ``sycl::queue::ext_oneapi_get_last_event()`` from the
        experimental DPC++ ``sycl_ext_oneapi_in_order_queue_events``
        extension.

        Returns:
            dpctl.SyclEvent | None:
                Event of the last submitted command, or ``None`` if no
                command was submitted to the queue.

        Raises:
            RuntimeError:
                If the extension is not available, see
                :meth:`dpctl.SyclQueue.is_get_last_event_available`.
            ValueError:
                If the queue is not in-order.
        """
        cdef DPCTLSyclEventRef ERef = NULL
        if not DPCTLQueue_GetLastEvent_Available():
            raise RuntimeError(
                "sycl_ext_oneapi_in_order_queue_events extension not available"
            )
        if not DPCTLQueue_IsInOrder(self._queue_ref):
            raise ValueError("get_last_event requires an in-order queue")
        ERef = DPCTLQueue_GetLastEvent(self._queue_ref)
        if ERef is NULL:
            return None
        return SyclEvent._create(ERef)

    @property
    def name(self):
        """Returns the device name for the device
        associated with this queue.

        Returns:
            str:
                The name of the device as a string.
        """
        return self.sycl_device.name

    @property
    def driver_version(self):
        """Returns the driver version for the device
        associated with this queue.

        Returns:
            str:
                The driver version of the device as a string.
        """
        return self.sycl_device.driver_version

    def print_device_info(self):
        """ Print information about the SYCL device
        associated with this queue.
        """
        self.sycl_device.print_device_info()


cdef api DPCTLSyclQueueRef SyclQueue_GetQueueRef(SyclQueue q):
    """
    C-API function to get opaque queue reference from
    :class:`dpctl.SyclQueue` instance.
    """
    return q.get_queue_ref()


cdef api SyclQueue SyclQueue_Make(DPCTLSyclQueueRef QRef):
    """
    C-API function to create :class:`dpctl.SyclQueue` instance
    from the given opaque queue reference.
    """
    cdef DPCTLSyclQueueRef copied_QRef = DPCTLQueue_Copy(QRef)
    return SyclQueue._create(copied_QRef)


cdef api int SyclQueue_DeferRelease(
    DPCTLSyclQueueRef QRef,
    DPCTLSyclEventRef *depERefs,
    size_t nDepERefs,
    void (*release)(void *) noexcept nogil,
    void *data,
    DPCTLSyclEventRef markerERef
) noexcept nogil:
    """
    C-API function to call ``release(data)`` once an empty kernel, submitted
    to ``QRef`` after ``depERefs``, has completed. The kernel's event is
    assigned to the ``sycl::event`` behind ``markerERef``.

    ``release`` is called with the GIL held. Returns 0 on success, and 1 if
    nothing was deferred, in which case ``release`` is never called.
    """
    return defer_release(
        QRef, depERefs, nDepERefs, release, data, markerERef
    )


cdef bint drain_releases():
    """Run the releases deferred for offloaded tasks that have completed.

    Returns whether there were any.

    Expects the caller to hold the GIL, as a release runs arbitrary Python code.
    """
    return drain_deferred_releases()


def _drain_deferred_releases():
    """_drain_deferred_releases()

    Release the objects held for offloaded tasks that have completed, dropping
    the references taken for them.
    """
    drain_releases()


def _start_deferred_release_watcher():
    """_start_deferred_release_watcher()

    Run deferred releases on dpctl's own thread, starting it if it is stopped.
    """
    with nogil:
        start_deferred_release_watcher()


def _stop_deferred_release_watcher():
    """_stop_deferred_release_watcher()

    Stop dpctl's thread, waiting up to a second for the release in progress,
    and keep it stopped until it is started again. What is still held stays
    held.
    """
    with nogil:
        stop_deferred_release_watcher()


def _reset_deferred_releases_after_fork():
    """_reset_deferred_releases_after_fork()

    Make deferred releases work in the child of a fork, which has no copy of
    dpctl's thread.
    """
    reset_deferred_releases_after_fork()


# runs while the interpreter is still up so the thread can be waited for
atexit.register(_stop_deferred_release_watcher)

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_deferred_releases_after_fork)


cdef class _WorkGroupMemory:
    def __dealloc__(self):
        if(self._mem_ref):
            DPCTLWorkGroupMemory_Delete(self._mem_ref)

cdef class WorkGroupMemory:
    """
    WorkGroupMemory(nbytes)
    Python class representing the ``work_group_memory`` class from the
    Workgroup Memory oneAPI SYCL extension for low-overhead allocation of local
    memory shared by the workitems in a workgroup.

    This class is intended be used as kernel argument when launching kernels.

    This is based on a DPC++ SYCL extension and only available in newer
    versions. Use ``is_available()`` to check availability in your build.

    There are multiple ways to create a `WorkGroupMemory`.

    - If the constructor is invoked with just a single argument, this argument
      is interpreted as the number of bytes to allocated in the shared local
      memory.

    - If the constructor is invoked with two arguments, the first argument is
      interpreted as the datatype of the local memory, anything accepted by
      :class:`numpy.dtype`, e.g. ``"f4"``.
      The second argument is interpreted as the number of elements to allocate.
      The number of bytes to allocate is then computed from the byte size of
      the data type and the element count.

    Args:
        args:
            Variadic argument, see class documentation.

    Raises:
        TypeError: In case of incorrect arguments given to constructors,
                   unexpected types of input arguments.
    """
    def __cinit__(self, *args):
        cdef size_t nbytes
        if not DPCTLWorkGroupMemory_Available():
            raise RuntimeError("Workgroup memory extension not available")

        if not (0 < len(args) < 3):
            raise TypeError(
                "WorkGroupMemory constructor takes 1 or 2 arguments, but "
                f"{len(args)} were given"
            )

        if len(args) == 1:
            if not isinstance(args[0], numbers.Integral):
                raise TypeError(
                    "WorkGroupMemory single argument constructor expects "
                    f"first argument to be `int` but got {type(args[0])}"
                )
            nbytes = <size_t>(args[0])
        else:
            if not isinstance(args[1], numbers.Integral):
                raise TypeError(
                    "WorkGroupMemory constructor expects second argument to "
                    f"be `int`, but got {type(args[1])}"
                )
            dtype = args[0]
            count = <size_t>(args[1])
            try:
                byte_size = as_dtype(dtype).itemsize
            except ValueError:
                raise TypeError(f"Unrecognized type value: '{dtype}'")

            nbytes = count * byte_size

        self._mem_ref = DPCTLWorkGroupMemory_Create(nbytes)

    # Check whether the work_group_memory extension is available
    @staticmethod
    def is_available():
        return DPCTLWorkGroupMemory_Available()

    @property
    def _ref(self):
        """Returns the address of the C API ``DPCTLWorkGroupMemoryRef``
        pointer as a ``size_t``.
        """
        return <size_t>self._mem_ref


cdef class _RawKernelArg:
    def __dealloc__(self):
        if(self._arg_ref):
            DPCTLRawKernelArg_Delete(self._arg_ref)


cdef class RawKernelArg:
    """
    RawKernelArg(*args)
    Python class representing the ``raw_kernel_arg`` class from the Raw Kernel
    Argument oneAPI SYCL extension for passing binary data as data to kernels.

    This class is intended to be used as kernel argument when launching kernels.

    This is based on a DPC++ SYCL extension and only available in newer
    versions. Use ``is_available()`` to check availability in your build.

    There are multiple ways to create a ``RawKernelArg``.

    - If the constructor is invoked with just a single argument, this argument
      is expected to expose the Python buffer interface. The raw kernel arg will
      be constructed from the data in that buffer.

    - If the constructor is invoked with two arguments, the first argument is
      interpreted as the number of bytes in the binary argument, while the
      second argument is interpreted as a pointer to the data.

    Note that construction of the ``RawKernelArg`` copies the bytes, so
    modifications made after construction of the ``RawKernelArg`` will not be
    reflected in the kernel launch.

    Args:
        args:
            Variadic argument, see class documentation.

    Raises:
        TypeError: In case of incorrect arguments given to constructors,
                   unexpected types of input arguments.
    """
    def __cinit__(self, *args):
        cdef void* ptr = NULL
        cdef size_t count
        cdef int ret_code = 0
        cdef Py_buffer _buffer
        cdef bint _is_buf

        if not DPCTLRawKernelArg_Available():
            raise RuntimeError("Raw kernel arg extension not available")

        if not (0 < len(args) < 3):
            raise TypeError(
                "RawKernelArg constructor takes 1 or 2 arguments, but "
                f"{len(args)} were given"
            )

        if len(args) == 1:
            if not _is_buffer(args[0]):
                raise TypeError(
                    "RawKernelArg single argument constructor expects "
                    f"argument to be buffer but got {type(args[0])}")

            ret_code = PyObject_GetBuffer(args[0], &(_buffer),
                                          PyBUF_SIMPLE | PyBUF_ANY_CONTIGUOUS)
            if ret_code != 0:  # pragma: no cover
                raise RuntimeError("Could not access buffer")

            ptr = _buffer.buf
            count = _buffer.len
            _is_buf = True
        else:
            if not isinstance(args[0], numbers.Integral):
                raise TypeError(
                    "RawKernelArg constructor expects first argument to be "
                    f"`int`, but got {type(args[0])}"
                )
            if not isinstance(args[1], numbers.Integral):
                raise TypeError(
                    "RawKernelArg constructor expects second argument to be "
                    f"`int`, but got {type(args[1])}"
                )

            _is_buf = False
            count = args[0]
            ptr = <void*>(<unsigned long long>args[1])

        self._arg_ref = DPCTLRawKernelArg_Create(ptr, count)
        if(_is_buf):
            PyBuffer_Release(&(_buffer))

    @staticmethod
    def is_available():
        return DPCTLRawKernelArg_Available()

    @property
    def _ref(self):
        """Returns the address of the C API ``DPCTLRawKernelArgRef`` pointer
        as a ``size_t``.
        """
        return <size_t>self._arg_ref
