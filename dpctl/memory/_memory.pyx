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

"""This file implements Python buffer protocol using Sycl USM shared and host
allocators. The USM device allocator is also exposed through this module for
use in other Python modules.
"""


import dpctl

from cpython cimport Py_buffer, pycapsule
from cpython.bytes cimport PyBytes_AS_STRING, PyBytes_FromStringAndSize
from libc.stdint cimport SIZE_MAX

from dpctl._backend cimport (  # noqa: E211
    DPCTLaligned_alloc_device,
    DPCTLaligned_alloc_host,
    DPCTLaligned_alloc_shared,
    DPCTLContext_AreEq,
    DPCTLContext_Delete,
    DPCTLDevice_Copy,
    DPCTLEvent_Delete,
    DPCTLEvent_Wait,
    DPCTLIPCMem_Available,
    DPCTLIPCMem_CloseHandle,
    DPCTLIPCMem_FreeHandleData,
    DPCTLIPCMem_GetHandle,
    DPCTLIPCMem_OpenHandle,
    DPCTLQueue_Copy,
    DPCTLQueue_Create,
    DPCTLQueue_Delete,
    DPCTLQueue_GetContext,
    DPCTLQueue_Memcpy,
    DPCTLQueue_MemcpyWithEvents,
    DPCTLQueue_Memset,
    DPCTLSyclContextRef,
    DPCTLSyclDeviceRef,
    DPCTLSyclEventRef,
    DPCTLSyclQueueRef,
    DPCTLSyclUSMRef,
    DPCTLUSM_GetPointerDevice,
    DPCTLUSM_GetPointerType,
    _usm_type,
)

from .._sycl_context cimport SyclContext
from .._sycl_device cimport SyclDevice
from .._sycl_queue cimport (
    SyclQueue,
    drain_releases,
    set_pool_use_hooks,
    wait_for_releases,
)
from .._sycl_queue_manager cimport get_device_cached_queue

import atexit
import collections
import numbers
import os
import warnings

import numpy as np

__all__ = [
    "MemoryUSMShared",
    "MemoryUSMHost",
    "MemoryUSMDevice",
    "MemoryIPCDevice",
    "IPCMemoryHandle",
    "USMAllocationError",
    "SyclIPCGetMemHandle",
    "SyclIPCOpenMemHandle",
    "SyclIPCCloseMemHandle",
    "empty_cache",
    "get_cache_limit",
    "set_cache_limit",
    "get_max_split_size",
    "set_max_split_size",
    "get_pool_stats",
    "reset_peak_pool_stats",
]

include "_sycl_usm_array_interface_utils.pxi"

cdef extern from "Python.h":
    # safe to call without the GIL
    int PyGILState_Check() nogil


cdef extern from "memory_pool.hpp" namespace "dpctl::memory":
    const size_t block_granularity
    cdef struct MemoryPoolStats:
        size_t used_bytes
        size_t pending_bytes
        size_t cached_bytes
        size_t reserved_bytes
        size_t peak_used_bytes
        size_t peak_reserved_bytes
        size_t free_blocks
        size_t allocations
        size_t frees
        size_t failed_allocations


cdef extern from "_opaque_smart_ptr.hpp":
    void MemoryPool_GetStats(MemoryPoolStats *) nogil
    void MemoryPool_GetPoolStats(
        DPCTLSyclQueueRef, _usm_type, MemoryPoolStats *
    ) nogil
    void MemoryPool_ResetPeakStats() nogil
    void * OpaqueSmartPtr_Make(void *, DPCTLSyclQueueRef) nogil
    void * OpaqueSmartPtr_Allocate(
        size_t, _usm_type, DPCTLSyclQueueRef, bint
    ) nogil
    void * OpaqueSmartPtr_AllocateAfterReleased(
        size_t, _usm_type, DPCTLSyclQueueRef
    ) nogil
    bint OpaqueSmartPtr_FailsFast(
        size_t, _usm_type, DPCTLSyclQueueRef
    ) noexcept nogil
    void * OpaqueSmartPtr_Copy(void *) nogil
    void OpaqueSmartPtr_Delete(void *) nogil
    void * OpaqueSmartPtr_Get(void *) nogil
    bint OpaqueSmartPtr_IsPooled(void *) nogil
    bint OpaqueSmartPtr_RecordUse(void *, DPCTLSyclEventRef) noexcept nogil
    bint OpaqueSmartPtr_IsOwnedBy(void *, DPCTLSyclQueueRef) noexcept nogil
    bint OpaqueSmartPtr_RecordQueue(void *, DPCTLSyclQueueRef) noexcept nogil
    void * OpaqueSmartPtr_OwnerAt(
        const void *, DPCTLSyclQueueRef
    ) noexcept nogil
    void MemoryPool_EmptyCache(bint) nogil
    void MemoryPool_Shutdown() nogil
    size_t MemoryPool_GetCacheLimit() nogil
    void MemoryPool_SetCacheLimit(size_t) nogil
    size_t MemoryPool_GetMaxSplitSize() nogil
    void MemoryPool_SetMaxSplitSize(size_t) nogil
    size_t MemoryPool_Count() nogil
    double MemoryPool_GetPendingRatio() nogil
    void MemoryPool_SetPendingRatio(double) nogil
    size_t MemoryPool_GetPendingFloor() nogil
    void MemoryPool_SetPendingFloor(size_t) nogil
    double MemoryPool_GetPendingHeadroom() nogil
    void MemoryPool_SetPendingHeadroom(double) nogil
    double MemoryPool_GetGcThreshold() nogil
    void MemoryPool_SetGcThreshold(double) nogil
    bint MemoryPool_GetFailFast() nogil
    void MemoryPool_SetFailFast(bint) nogil


class USMAllocationError(Exception):
    """
    An exception raised when Unified Shared Memory (USM) allocation
    call returns a null pointer, signaling a failure to perform the allocation.
    Some common reasons for allocation failure are:

        * insufficient free memory to perform the allocation request
        * allocation size exceeds the maximum supported by targeted backend
    """
    pass


cdef void copy_via_host(void *dest_ptr, SyclQueue dest_queue,
                        void *src_ptr, SyclQueue src_queue, size_t nbytes):
    """
    Copies `nbytes` bytes from `src_ptr` USM memory to
    `dest_ptr` USM memory using host as the intermediary.

    This is useful when `src_ptr` and `dest_ptr` are bound to incompatible
    SYCL contexts.
    """
    # could also have used bytearray(nbytes)
    cdef unsigned char[::1] host_buf = np.empty((nbytes,), dtype="|u1")
    cdef DPCTLSyclEventRef E1Ref = NULL
    cdef DPCTLSyclEventRef *depEvs = [NULL,]
    cdef DPCTLSyclEventRef E2Ref = NULL

    E1Ref = DPCTLQueue_Memcpy(
        src_queue.get_queue_ref(),
        <void *>&host_buf[0],
        src_ptr,
        nbytes
    )
    depEvs[0] = E1Ref
    E2Ref = DPCTLQueue_MemcpyWithEvents(
        dest_queue.get_queue_ref(),
        dest_ptr,
        <void *>&host_buf[0],
        nbytes,
        depEvs,
        1
    )
    DPCTLEvent_Delete(E1Ref)
    with nogil:
        DPCTLEvent_Wait(E2Ref)
    DPCTLEvent_Delete(E2Ref)


def _to_memory(unsigned char[::1] b, str usm_kind, SyclQueue queue=None):
    """
    Constructs Memory of the same size as the argument on ``queue``
    and copies data into it"""
    cdef _Memory res

    if (usm_kind == "shared"):
        res = MemoryUSMShared(len(b), queue=queue)
    elif (usm_kind == "device"):
        res = MemoryUSMDevice(len(b), queue=queue)
    elif (usm_kind == "host"):
        res = MemoryUSMHost(len(b), queue=queue)
    else:
        raise ValueError(
            f"Unrecognized usm_kind={usm_kind} stored in the pickle"
        )
    res.copy_from_host(b)

    return res


cdef bint _is_pooled_alignment(Py_ssize_t alignment) noexcept nogil:
    """Whether allocations with ``alignment``, if any, come from the memory
    pool"""
    return alignment <= 0 or (
        <size_t>alignment <= block_granularity
        and (alignment & (alignment - 1)) == 0
    )


cdef void *_check_alignment(void *opaque, Py_ssize_t alignment) noexcept nogil:
    """Returns ``opaque``, or NULL after deleting it if its allocation is not
    aligned to ``alignment``"""
    if opaque is NULL or alignment <= 0:
        return opaque
    if (<size_t>OpaqueSmartPtr_Get(opaque)) % (<size_t>alignment) == 0:
        return opaque
    OpaqueSmartPtr_Delete(opaque)
    return NULL


cdef void *_usm_alloc(Py_ssize_t alignment, Py_ssize_t nbytes,
                      _usm_type kind, DPCTLSyclQueueRef QRef) noexcept nogil:
    """
    Allocates `nbytes` of USM of `kind`, returning the opaque pointer owning
    it, or NULL if it could not be done. Allocations with no alignment, or a
    power of two up to the pool's block granularity, come from the memory
    pool.
    """
    cdef DPCTLSyclUSMRef p = NULL
    cdef void *opaque = NULL

    if _is_pooled_alignment(alignment):
        opaque = OpaqueSmartPtr_Allocate(
            <size_t>nbytes, kind, QRef, not PyGILState_Check()
        )
        if opaque is NULL:
            return NULL
        opaque = _check_alignment(opaque, alignment)
        if opaque is not NULL:
            return opaque
        # the USM allocation the block is part of is less aligned

    if kind == _usm_type._USM_SHARED:
        p = DPCTLaligned_alloc_shared(alignment, nbytes, QRef)
    elif kind == _usm_type._USM_HOST:
        p = DPCTLaligned_alloc_host(alignment, nbytes, QRef)
    else:
        p = DPCTLaligned_alloc_device(alignment, nbytes, QRef)

    if p is NULL:
        return NULL
    return OpaqueSmartPtr_Make(<void *>p, QRef)


def _format_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024


def _allocation_failure_message(nbytes, usm_type, queue):
    msg = f"USM allocation of {_format_bytes(nbytes)} failed"
    if get_cache_limit() == 0:
        return msg
    stats = get_pool_stats(queue, usm_type)
    return (
        f"{msg}; dpctl's memory pool for this device and USM kind has "
        f"{_format_bytes(stats['reserved_bytes'])} reserved, of which "
        f"{_format_bytes(stats['used_bytes'])} is in use, "
        f"{_format_bytes(stats['pending_bytes'])} released while offloaded "
        f"work may still use it, and {_format_bytes(stats['cached_bytes'])} "
        f"cached"
    )


cdef class _Memory:
    """ Internal class implementing methods common to
        MemoryUSMShared, MemoryUSMDevice, MemoryUSMHost
    """
    cdef _cinit_empty(self):
        self._memory_ptr = NULL
        self._opaque_ptr = NULL
        self.nbytes = 0
        self.queue = None
        self.refobj = None

    cdef _cinit_alloc(self, Py_ssize_t alignment, Py_ssize_t nbytes,
                      bytes ptr_type, SyclQueue queue):
        cdef void *opaque = NULL
        cdef _usm_type kind
        cdef DPCTLSyclQueueRef QRef = NULL
        cdef size_t batch = 1
        cdef size_t waited = 0
        cdef DPCTLSyclQueueRef waitQRef = NULL
        cdef bint fail_fast = False

        self._cinit_empty()

        if (nbytes > 0):
            if ptr_type == b"shared":
                kind = _usm_type._USM_SHARED
            elif ptr_type == b"host":
                kind = _usm_type._USM_HOST
            elif ptr_type == b"device":
                kind = _usm_type._USM_DEVICE
            else:
                raise RuntimeError(
                    f"Pointer type '{ptr_type.decode('UTF-8')}' is not "
                    "recognized"
                )

            if queue is None:
                queue = get_device_cached_queue(dpctl.SyclDevice())

            QRef = queue.get_queue_ref()
            with nogil:
                opaque = _usm_alloc(alignment, nbytes, kind, QRef)

            if opaque is NULL:
                # the objects held for tasks that have completed may account
                # for enough memory for a second attempt to succeed, and
                # dpctl's thread may not have got to them yet
                if drain_releases():
                    with nogil:
                        opaque = _usm_alloc(alignment, nbytes, kind, QRef)

            if opaque is NULL:
                # cannot succeed, so not worth waiting for queued work
                fail_fast = OpaqueSmartPtr_FailsFast(<size_t>nbytes, kind, QRef)

            if opaque is NULL and not fail_fast:
                with nogil:
                    MemoryPool_EmptyCache(True)
                    opaque = _usm_alloc(alignment, nbytes, kind, QRef)

            if (
                opaque is NULL and not fail_fast
                and _is_pooled_alignment(alignment)
            ):
                # the blocks released to the pool while in use
                with nogil:
                    opaque = _check_alignment(
                        OpaqueSmartPtr_AllocateAfterReleased(
                            <size_t>nbytes, kind, QRef
                        ),
                        alignment,
                    )

            # the objects held for tasks still running on this device, or on
            # any for host memory, a growing number at a time
            batch = 1
            waitQRef = NULL
            if kind != _usm_type._USM_HOST:
                waitQRef = QRef
            while opaque is NULL and not fail_fast:
                with nogil:
                    waited = wait_for_releases(batch, waitQRef)
                # what has come due since the last drain too
                if drain_releases() or waited > 0:
                    with nogil:
                        MemoryPool_EmptyCache(True)
                        opaque = _usm_alloc(alignment, nbytes, kind, QRef)
                if waited < batch:
                    break
                batch *= 2

            if opaque is not NULL:
                self._opaque_ptr = opaque
                self._memory_ptr = <DPCTLSyclUSMRef>OpaqueSmartPtr_Get(opaque)
                self.nbytes = nbytes
                self.queue = queue
            else:
                raise USMAllocationError(
                    _allocation_failure_message(
                        nbytes, ptr_type.decode("UTF-8"), queue
                    )
                )
        else:
            raise ValueError(
                "Number of bytes of request allocation must be positive."
            )

    cdef _cinit_other(self, object other):
        cdef _Memory other_mem
        if isinstance(other, _Memory):
            other_mem = <_Memory> other
            self.nbytes = other_mem.nbytes
            self.queue = other_mem.queue
            if other_mem._opaque_ptr is NULL:
                self._memory_ptr = other_mem._memory_ptr
                self._opaque_ptr = NULL
                self.refobj = other.reference_obj
            else:
                self._memory_ptr = other_mem._memory_ptr
                self._opaque_ptr = OpaqueSmartPtr_Copy(other_mem._opaque_ptr)
                self.refobj = None
        elif hasattr(other, "__sycl_usm_array_interface__"):
            other_iface = other.__sycl_usm_array_interface__
            if isinstance(other_iface, dict):
                other_buf = _USMBufferData.from_sycl_usm_ary_iface(other_iface)
                self._opaque_ptr = NULL
                self._memory_ptr = <DPCTLSyclUSMRef>other_buf.p
                self.nbytes = other_buf.nbytes
                self.queue = other_buf.queue
                self.refobj = other
            else:
                raise ValueError(
                    f"Argument {other} does not correctly expose"
                    "`__sycl_usm_array_interface__`."
                )
        else:
            raise ValueError(
                f"Argument {other} does not expose "
                "`__sycl_usm_array_interface__`."
            )

    def __dealloc__(self):
        if not (self._opaque_ptr is NULL):
            OpaqueSmartPtr_Delete(self._opaque_ptr)
        self._cinit_empty()

    cdef DPCTLSyclUSMRef get_data_ptr(self):
        return self._memory_ptr

    cdef void* get_opaque_ptr(self):
        return self._opaque_ptr

    cdef _getbuffer(self, Py_buffer *buffer, int flags):
        # memory_ptr is Ref which is pointer to SYCL type. For USM it is void*.
        cdef SyclContext ctx = self._context
        cdef _usm_type UsmTy = DPCTLUSM_GetPointerType(
            self._memory_ptr, ctx.get_context_ref()
        )
        if UsmTy == _usm_type._USM_DEVICE:
            raise ValueError("USM Device memory is not host accessible")
        buffer.buf = <void *>self._memory_ptr
        buffer.format = "B"                     # byte
        buffer.internal = NULL                  # see References
        buffer.itemsize = 1
        buffer.len = self.nbytes
        buffer.ndim = 1
        buffer.obj = self
        buffer.readonly = 0
        buffer.shape = &self.nbytes
        buffer.strides = &buffer.itemsize
        buffer.suboffsets = NULL                # for pointer arrays only

    @property
    def nbytes(self):
        """Extent of this USM buffer in bytes."""
        return self.nbytes

    @property
    def size(self):
        """Extent of this USM buffer in bytes."""
        return self.nbytes

    @property
    def _pointer(self):
        """
        USM pointer at the start of this buffer
        represented as Python integer.
        """
        return <size_t>(self._memory_ptr)

    @property
    def _context(self):
        """:class:`dpctl.SyclContext` the USM pointer is bound to. """
        return self.queue.get_sycl_context()

    @property
    def _queue(self):
        """
        :class:`dpctl.SyclQueue` with :class:`dpctl.SyclContext` the
        USM allocation is bound to and :class:`dpctl.SyclDevice` it was
        allocated on.
        """
        return self.queue

    @property
    def reference_obj(self):
        """
        Reference to the Python object owning this USM buffer.
        """
        return self.refobj

    @property
    def sycl_context(self):
        """:class:`dpctl.SyclContext` the USM pointer is bound to."""
        return self.queue.get_sycl_context()

    @property
    def sycl_device(self):
        """:class:`dpctl.SyclDevice` the USM pointer is bound to."""
        return self.queue.get_sycl_device()

    @property
    def sycl_queue(self):
        """
        :class:`dpctl.SyclQueue` with :class:`dpctl.SyclContext` the
        USM allocation is bound to and :class:`dpctl.SyclDevice` it was
        allocated on.
        """
        return self.queue

    def __repr__(self):
        return (
            f"<SYCL(TM) USM-{self.get_usm_type()} allocation of {self.nbytes} "
            f"bytes at {hex(<object>(<size_t>self._memory_ptr))}>"
        )

    def __len__(self):
        return self.nbytes

    def __sizeof__(self):
        return self.nbytes

    def __bytes__(self):
        return self.tobytes()

    def __reduce__(self):
        """Pickles a host copy of the data and the queue. See
        :class:`dpctl.SyclQueue` for how the queue is restored.
        """
        return (
            _to_memory, (self.copy_to_host(), self.get_usm_type(), self.queue)
        )

    @property
    def __sycl_usm_array_interface__(self):
        """
        Dictionary encoding information about USM allocation.

        Contains the following fields:

            * ``"data"`` (tuple[int, bool])
                unified address space pointer presented as Python integer
                and a Boolean value of 'writable' flag. If ``False`` the
                allocation is read-only. The return flag is always set to
                writable.
            * ``"shape"`` (tuple[int])
                Extent of array in bytes. Shape is always 1-tuple for
                this object.
            * ``"strides"`` (tuple[int] | None)
                Strides describing array layout, or ``None`` if allocation is
                C-contiguous. Always ``None``.
            * ``"typestr"`` (str)
                Typestring encoding values of allocation. This field is always
                set to ``"|u1"`` representing unsigned bytes.
            * ``"version"`` (int)
                Always ``1``.
            * ``"syclobj"`` (:class:`dpctl.SyclQueue`)
                Queue associated with this class instance.

        """
        cdef dict iface = {
            "data": (<size_t>(<void *>self._memory_ptr),
                     True),  # bool(self.writable)),
            "shape": (self.nbytes,),
            "strides": None,
            "typestr": "|u1",
            "version": 1,
            "syclobj": self.queue,
        }
        return iface

    def get_usm_type(self, syclobj=None):
        """
        get_usm_type(syclobj=None)

        Returns the type of USM allocation using :class:`dpctl.SyclContext`
        carried by ``syclobj`` keyword argument. Value of ``None`` is understood
        to query against ``self.sycl_context`` - the context used to create the
        allocation.
        """
        cdef SyclContext ctx
        cdef SyclQueue q
        if syclobj is None:
            ctx = self._context
            return _Memory.get_pointer_type(
                self._memory_ptr, ctx
            ).decode("UTF-8")
        elif isinstance(syclobj, SyclContext):
            ctx = <SyclContext>(syclobj)
            return _Memory.get_pointer_type(
                self._memory_ptr, ctx
            ).decode("UTF-8")
        elif isinstance(syclobj, SyclQueue):
            q = <SyclQueue>(syclobj)
            ctx = q.get_sycl_context()
            return _Memory.get_pointer_type(
                self._memory_ptr, ctx
            ).decode("UTF-8")
        raise TypeError(
            "syclobj keyword can be either None, or an instance of "
            "SyclContext or SyclQueue"
        )

    def get_usm_type_enum(self, syclobj=None):
        """
        get_usm_type(syclobj=None)

        Returns the type of USM allocation using :class:`dpctl.SyclContext`
        carried by ``syclobj`` keyword argument. Value of ``None`` is understood
        to query against ``self.sycl_context`` - the context used to create the
        allocation.
        """
        cdef SyclContext ctx
        cdef SyclQueue q
        if syclobj is None:
            ctx = self._context
            return _Memory.get_pointer_type_enum(
                self._memory_ptr, ctx
            )
        elif isinstance(syclobj, SyclContext):
            ctx = <SyclContext>(syclobj)
            return _Memory.get_pointer_type_enum(
                self._memory_ptr, ctx
            )
        elif isinstance(syclobj, SyclQueue):
            q = <SyclQueue>(syclobj)
            ctx = q.get_sycl_context()
            return _Memory.get_pointer_type_enum(
                self._memory_ptr, ctx
            )
        raise TypeError(
            "syclobj keyword can be either None, or an instance of "
            "SyclContext or SyclQueue"
        )

    def record_queue(self, SyclQueue queue not None):
        """record_queue(queue)

        Records that work submitted to ``queue`` uses this memory, for an
        allocation from the memory pool. Once released, the allocation is not
        reused before the work submitted to ``queue`` until then has
        completed, which a barrier submitted to ``queue`` on release tracks.

        Work on the queue that owns the allocation needs no record, see
        :ref:`dpctl_memory_pool`, nor does work covered by
        :meth:`dpctl.SyclQueue.keep_args_alive`.

        Args:
            queue (dpctl.SyclQueue):
                Queue whose work uses the memory.

        Returns:
            bool:
                ``True`` if the use was recorded, and ``False`` if the memory
                does not come from the pool, in which case it must be kept
                alive for the work, e.g. with
                :meth:`dpctl.SyclQueue.keep_args_alive`.
        """
        cdef void *opaque = _pooled_opaque(self)
        if opaque is NULL:
            return False
        return OpaqueSmartPtr_RecordQueue(opaque, queue.get_queue_ref())

    cpdef copy_to_host(self, obj=None):
        """
        Copy content of instance's memory into memory of ``obj``, or allocate
        NumPy array of ``obj`` is ``None``.
        """
        # Cython does the right thing here
        cdef unsigned char[::1] host_buf = obj
        cdef DPCTLSyclEventRef ERef = NULL

        if (host_buf is None):
            # Python object did not have buffer interface
            # allocate new memory
            obj = np.empty((self.nbytes,), dtype="|u1")
            host_buf = obj
        elif (<Py_ssize_t>len(host_buf) < self.nbytes):
            raise ValueError(
                f"Destination object is too small to accommodate {self.nbytes} "
                "bytes"
            )
        # call kernel to copy from
        ERef = DPCTLQueue_Memcpy(
            self.queue.get_queue_ref(),
            <void *>&host_buf[0],      # destination
            <void *>self._memory_ptr,  # source
            <size_t>self.nbytes
        )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

        return obj

    cpdef copy_from_host(self, object obj):
        """
        Copy content of Python buffer provided by ``obj`` to instance memory.
        """
        cdef const unsigned char[::1] host_buf = obj
        cdef Py_ssize_t buf_len = len(host_buf)
        cdef DPCTLSyclEventRef ERef = NULL

        if (buf_len > self.nbytes):
            raise ValueError(
                "Source object is too large to be accommodated in "
                f"{self.nbytes} bytes buffer"
            )
        # call kernel to copy from
        ERef = DPCTLQueue_Memcpy(
            self.queue.get_queue_ref(),
            <void *>self._memory_ptr,  # destination
            <void *>&host_buf[0],      # source
            <size_t>buf_len
        )
        with nogil:
            DPCTLEvent_Wait(ERef)
        DPCTLEvent_Delete(ERef)

    cpdef copy_from_device(self, object sycl_usm_ary):
        """
        Copy SYCL memory underlying the argument object into
        the memory of the instance
        """
        cdef _USMBufferData src_buf
        cdef DPCTLSyclEventRef ERef = NULL
        cdef bint same_contexts = False
        cdef SyclQueue this_queue = None
        cdef SyclQueue src_queue = None

        if not hasattr(sycl_usm_ary, "__sycl_usm_array_interface__"):
            raise ValueError(
                "Object does not implement "
                "`__sycl_usm_array_interface__` protocol"
            )
        sycl_usm_ary_iface = sycl_usm_ary.__sycl_usm_array_interface__
        if isinstance(sycl_usm_ary_iface, dict):
            src_buf = _USMBufferData.from_sycl_usm_ary_iface(sycl_usm_ary_iface)

            if (src_buf.nbytes > self.nbytes):
                raise ValueError(
                    "Source object is too large to "
                    f"be accommondated in {self.nbytes} bytes buffer"
                )

            src_queue = src_buf.queue
            this_queue = self.queue
            same_contexts = DPCTLContext_AreEq(
                src_queue.get_sycl_context().get_context_ref(),
                this_queue.get_sycl_context().get_context_ref()
                )
            if (same_contexts):
                ERef = DPCTLQueue_Memcpy(
                    this_queue.get_queue_ref(),
                    <void *>self._memory_ptr,
                    <void *>src_buf.p,
                    <size_t>src_buf.nbytes
                )
                with nogil:
                    DPCTLEvent_Wait(ERef)
                DPCTLEvent_Delete(ERef)
            else:
                copy_via_host(
                    <void *>self._memory_ptr, this_queue,  # dest
                    <void *>src_buf.p, src_queue,          # src
                    <size_t>src_buf.nbytes
                )
        else:
            raise TypeError

    cpdef memset(self, unsigned short val = 0):
        """
        Populates this USM allocation with given value.
        """
        cdef DPCTLSyclEventRef ERef = NULL

        ERef = DPCTLQueue_Memset(
            self.queue.get_queue_ref(),
            <void *>self._memory_ptr,  # destination
            <int> val,
            self.nbytes)

        if ERef is not NULL:
            DPCTLEvent_Wait(ERef)
            DPCTLEvent_Delete(ERef)
            return
        else:
            raise RuntimeError(
                "Call to memset resulted in an error"
            )

    cpdef bytes tobytes(self):
        """
        Constructs bytes object populated with copy of USM memory.
        """
        cdef Py_ssize_t nb = self.nbytes
        cdef bytes b = PyBytes_FromStringAndSize(NULL, nb)
        # convert bytes to memory view
        cdef unsigned char* ptr = <unsigned char*>PyBytes_AS_STRING(b)
        # string is null terminated
        cdef unsigned char[::1] mv = (<unsigned char[:(nb + 1):1]>ptr)[:nb]
        self.copy_to_host(mv)  # output is discarded
        return b

    @staticmethod
    cdef SyclDevice get_pointer_device(DPCTLSyclUSMRef p, SyclContext ctx):
        """
        Returns sycl device used to allocate given pointer ``p`` in
        given sycl context ``ctx``
        """
        cdef DPCTLSyclDeviceRef dref = DPCTLUSM_GetPointerDevice(
            p, ctx.get_context_ref()
        )
        cdef DPCTLSyclDeviceRef dref_copy = DPCTLDevice_Copy(dref)
        if (dref_copy is NULL):
            raise RuntimeError("Could not create a copy of sycl device")
        return SyclDevice._create(dref_copy)  # deletes the argument

    @staticmethod
    cdef bytes get_pointer_type(DPCTLSyclUSMRef p, SyclContext ctx):
        """
        get_pointer_type(p, ctx)

        Gives the SYCL(TM) USM pointer type, using ``sycl::get_pointer_type``,
        returning one of 4 possible strings: ``'shared'``, ``'host'``,
        ``'device'``, or ``'unknown'``.

        Args:
            p: DPCTLSyclUSMRef
                A pointer to test the type of.
            ctx: :class:`dpctl.SyclContext`
                Python object providing :class:`dpctl.SyclContext` against
                which to query for the pointer type.
        Returns:
            ``b'unknown'`` if the pointer does not represent USM allocation
            made using given context. Otherwise, returns ``b'shared'``,
            ``b'device'``, or ``b'host'`` type of the allocation.
        """
        cdef _usm_type usm_ty = DPCTLUSM_GetPointerType(
            p, ctx.get_context_ref()
        )
        if usm_ty == _usm_type._USM_DEVICE:
            return b"device"
        elif usm_ty == _usm_type._USM_SHARED:
            return b"shared"
        elif usm_ty == _usm_type._USM_HOST:
            return b"host"
        else:
            return b"unknown"

    @staticmethod
    cdef _usm_type get_pointer_type_enum(DPCTLSyclUSMRef p, SyclContext ctx):
        """
        get_pointer_type(p, ctx)

        Gives the SYCL(TM) USM pointer type, using ``sycl::get_pointer_type``,
        returning an enum value.

        Args:
            p: DPCTLSyclUSMRef
                A pointer to test the type of.
            ctx: :class:`dpctl.SyclContext`
                Python object providing :class:`dpctl.SyclContext` against
                which to query for the pointer type.
        Returns:
            An enum value corresponding to the type of allocation.
        """
        cdef _usm_type usm_ty = DPCTLUSM_GetPointerType(
            p, ctx.get_context_ref()
        )
        return usm_ty

    @staticmethod
    cdef object create_from_usm_pointer_size_qref(
        DPCTLSyclUSMRef USMRef, Py_ssize_t nbytes,
        DPCTLSyclQueueRef QRef, object memory_owner=None
    ):
        r"""
        Create appropriate ``MemoryUSM*`` object from pre-allocated
        USM memory bound to SYCL context in the reference SYCL queue.

        Memory will be freed by ``MemoryUSM*`` object for default
        value of ``memory_owner`` keyword. The non-default value should
        be an object whose dealloc slot frees the memory.

        The object may not be a no-op dummy Python object to
        delay freeing the memory until later times.
        """
        cdef _usm_type usm_ty
        cdef DPCTLSyclContextRef CRef = NULL
        cdef DPCTLSyclQueueRef QRef_copy = NULL
        cdef _Memory _mem
        cdef object mem_ty
        if nbytes <= 0:
            raise ValueError("Number of bytes must must be positive")
        if (QRef is NULL):
            raise TypeError("Argument DPCTLSyclQueueRef is NULL")
        CRef = DPCTLQueue_GetContext(QRef)
        if (CRef is NULL):
            raise ValueError("Could not retrieve context from QRef")
        usm_ty = DPCTLUSM_GetPointerType(USMRef, CRef)
        DPCTLContext_Delete(CRef)
        if usm_ty == _usm_type._USM_SHARED:
            mem_ty = MemoryUSMShared
        elif usm_ty == _usm_type._USM_DEVICE:
            mem_ty = MemoryUSMDevice
        elif usm_ty == _usm_type._USM_HOST:
            mem_ty = MemoryUSMHost
        else:
            raise ValueError(
                "Argument pointer is not bound to "
                "context in the given queue"
            )
        res = _Memory.__new__(_Memory)
        _mem = <_Memory> res
        _mem._cinit_empty()
        _mem.nbytes = nbytes
        QRef_copy = DPCTLQueue_Copy(QRef)
        if QRef_copy is NULL:
            raise ValueError("Referenced queue could not be copied.")
        try:
            # _create steals ownership of QRef_copy
            _mem.queue = SyclQueue._create(QRef_copy)
        except dpctl.SyclQueueCreationError as sqce:
            raise ValueError(
                "SyclQueue object could not be created from "
                "copy of referenced queue"
            ) from sqce
        if memory_owner is None:
            _mem._memory_ptr = USMRef
            # assume ownership of USM allocation via smart pointer
            _mem._opaque_ptr = OpaqueSmartPtr_Make(<void *>USMRef, QRef)
            _mem.refobj = None
        else:
            _mem._memory_ptr = USMRef
            _mem._opaque_ptr = NULL
            _mem.refobj = memory_owner
        _out = mem_ty(<object>_mem)
        return _out


cdef class MemoryUSMShared(_Memory):
    """
    MemoryUSMShared(nbytes, alignment=0, queue=None)

    An object representing allocation of SYCL USM-shared memory.

    Args:
        nbytes (int)
            number of bytes to allocated.
            Expected to be positive.
        alignment (int, optional):
            allocation alignment request. Allocations with
            a non-positive ``alignment``, or a power of two
            up to 512, come from the
            :ref:`memory pool <dpctl_memory_pool>`, and
            others from ``sycl::aligned_alloc_*``.
            Default: `0`.
        queue (:class:`dpctl.SyclQueue`, optional):
            SYCL queue associated with return allocation
            instance. Allocation is performed on the device
            associated with the queue, and is bound to
            SYCL context from the queue.
            If ``queue`` is ``None`` a cached
            default-constructed :class:`dpctl.SyclQueue` is
            used to allocate memory.
    """
    def __cinit__(self, other, *, Py_ssize_t alignment=0,
                  SyclQueue queue=None, int copy=False):
        if (isinstance(other, numbers.Integral)):
            self._cinit_alloc(alignment, <Py_ssize_t>other, b"shared", queue)
        else:
            self._cinit_other(other)
            if (self.get_usm_type() != "shared"):
                if copy:
                    self._cinit_alloc(0, <Py_ssize_t>self.nbytes,
                                      b"shared", queue)
                    self.copy_from_device(other)
                else:
                    raise ValueError(
                        f"USM pointer in the argument {other} is not a "
                        "USM shared pointer. "
                        "Zero-copy operation is not possible with "
                        "copy=False. "
                        "Either use copy=True, or use a constructor "
                        f"appropriate for type '{self.get_usm_type()}'"
                    )

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        self._getbuffer(buffer, flags)


cdef class MemoryUSMHost(_Memory):
    """
    MemoryUSMHost(nbytes, alignment=0, queue=None)

    An object representing allocation of SYCL USM-host memory.

    Args:
        nbytes (int)
            number of bytes to allocated.
            Expected to be positive.
        alignment (int, optional):
            allocation alignment request. Allocations with
            a non-positive ``alignment``, or a power of two
            up to 512, come from the
            :ref:`memory pool <dpctl_memory_pool>`, and
            others from ``sycl::aligned_alloc_*``.
            Default: `0`.
        queue (:class:`dpctl.SyclQueue`, optional):
            SYCL queue associated with return allocation
            instance. Allocation is made in host memory accessible
            to all device in the SYCL context from the queue.
            Allocation is bound to SYCL context from the queue.
            If ``queue`` is ``None`` a cached
            default-constructed :class:`dpctl.SyclQueue` is
            used to allocate memory.
    """
    def __cinit__(self, other, *, Py_ssize_t alignment=0,
                  SyclQueue queue=None, int copy=False):
        if (isinstance(other, numbers.Integral)):
            self._cinit_alloc(alignment, <Py_ssize_t>other, b"host", queue)
        else:
            self._cinit_other(other)
            if (self.get_usm_type() != "host"):
                if copy:
                    self._cinit_alloc(
                        0, <Py_ssize_t>self.nbytes, b"host", queue
                    )
                    self.copy_from_device(other)
                else:
                    raise ValueError(
                        f"USM pointer in the argument {other} is "
                        "not a USM host pointer. "
                        "Zero-copy operation is not possible with copy=False. "
                        "Either use copy=True, or use a constructor "
                        f"appropriate for type '{self.get_usm_type()}'"
                    )

    def __getbuffer__(self, Py_buffer *buffer, int flags):
        self._getbuffer(buffer, flags)


cdef class MemoryUSMDevice(_Memory):
    """
    MemoryUSMDevice(nbytes, alignment=0, queue=None)

    Class representing allocation of SYCL USM-device memory.

    Args:
        nbytes (int)
            number of bytes to allocated.
            Expected to be positive.
        alignment (int, optional):
            allocation alignment request. Allocations with
            a non-positive ``alignment``, or a power of two
            up to 512, come from the
            :ref:`memory pool <dpctl_memory_pool>`, and
            others from ``sycl::aligned_alloc_*``.
            Default: `0`.
        queue (:class:`dpctl.SyclQueue`, optional):
            SYCL queue associated with return allocation
            instance. Allocation is performed on the device
            associated with the queue, and is bound to
            SYCL context from the queue.
            If ``queue`` is ``None`` a cached
            default-constructed :class:`dpctl.SyclQueue` is
            used to allocate memory.
    """
    def __cinit__(self, other, *, Py_ssize_t alignment=0,
                  SyclQueue queue=None, int copy=False):
        if (isinstance(other, numbers.Integral)):
            self._cinit_alloc(alignment, <Py_ssize_t>other, b"device", queue)
        else:
            self._cinit_other(other)
            if (self.get_usm_type() != "device"):
                if copy:
                    self._cinit_alloc(
                        0, <Py_ssize_t>self.nbytes, b"device", queue
                    )
                    self.copy_from_device(other)
                else:
                    raise ValueError(
                        f"USM pointer in the argument {other} is not "
                        "a USM device pointer. "
                        "Zero-copy operation is not possible with copy=False. "
                        "Either use copy=True, or use a constructor "
                        f"appropriate for type '{self.get_usm_type()}'"
                    )


cdef void _close_ipc_ptr(DPCTLSyclUSMRef ptr, DPCTLSyclQueueRef qref) noexcept:
    """Close an IPC-mapped pointer using the context derived from *qref*."""
    cdef DPCTLSyclContextRef ctx_ref
    if ptr is NULL:
        return
    ctx_ref = DPCTLQueue_GetContext(qref)
    DPCTLIPCMem_CloseHandle(ptr, ctx_ref)
    DPCTLContext_Delete(ctx_ref)


cdef class MemoryIPCDevice(MemoryUSMDevice):
    """
    Class representing memory object backed by an IPC-mapped USM device pointer.

    This class is not intended to be instantiated directly.
    """

    @property
    def is_closed(self):
        """Whether the IPC mapping has been closed."""
        return self._memory_ptr is NULL

    def __dealloc__(self):
        if self._memory_ptr is not NULL:
            _close_ipc_ptr(self._memory_ptr, self.queue.get_queue_ref())
            self._memory_ptr = NULL

    @staticmethod
    cdef object create_ipc_from_usm_pointer_size_qref(
        DPCTLSyclUSMRef USMRef,
        Py_ssize_t nbytes,
        DPCTLSyclQueueRef QRef,
    ):
        """Create a MemoryIPCDevice wrapping an IPC-mapped pointer.

        Takes **sole ownership** of *USMRef*.  On any failure the mapping
        is closed exactly once before the exception propagates.
        """
        cdef DPCTLSyclQueueRef QRef_copy = NULL
        cdef _Memory base

        if QRef is NULL:
            raise TypeError("Argument DPCTLSyclQueueRef is NULL")
        if nbytes <= 0:
            _close_ipc_ptr(USMRef, QRef)
            raise ValueError("Number of bytes must be positive")

        base = _Memory.__new__(_Memory)
        base._cinit_empty()
        base._memory_ptr = USMRef
        base.nbytes = nbytes

        QRef_copy = DPCTLQueue_Copy(QRef)
        if QRef_copy is NULL:
            _close_ipc_ptr(USMRef, QRef)
            base._memory_ptr = NULL
            raise ValueError("Referenced queue could not be copied.")
        try:
            base.queue = SyclQueue._create(QRef_copy)
        except dpctl.SyclQueueCreationError as sqce:
            _close_ipc_ptr(USMRef, QRef)
            base._memory_ptr = NULL
            raise ValueError(
                "SyclQueue object could not be created from "
                "copy of referenced queue"
            ) from sqce

        try:
            result = MemoryIPCDevice(<object>base)
        except Exception:
            # MemoryIPCDevice.__dealloc__ already closed the IPC handle.
            # Null base to prevent base's dealloc from acting on it.
            base._memory_ptr = NULL
            raise
        base._memory_ptr = NULL  # ownership fully transferred to result
        return result


def as_usm_memory(obj):
    """
    as_usm_memory(obj)

    Converts Python object with ``__sycl_usm_array_interface__`` property
    to one of :class:`.MemoryUSMShared`, :class:`.MemoryUSMDevice`, or
    :class:`.MemoryUSMHost` instances depending on the type of USM allocation
    they represent.

    Raises:
        ValueError
            When object does not expose the ``__sycl_usm_array_interface__``,
            or it is malformed
        TypeError
            When unexpected types of entries in the interface are encountered
        SyclQueueCreationError
            When a :class:`dpctl.SyclQueue` could not be created from the
            information given by the interface
    """
    cdef _Memory res = _Memory.__new__(_Memory)
    cdef str kind
    res._cinit_empty()
    res._cinit_other(obj)
    kind = res.get_usm_type()
    if kind == "shared":
        return MemoryUSMShared(res)
    elif kind == "device":
        return MemoryUSMDevice(res)
    elif kind == "host":
        return MemoryUSMHost(res)
    else:
        raise ValueError(
            "Could not determine the type "
            "USM allocation represented by argument {}".
            format(obj)
        )


def empty_cache():
    """empty_cache()

    Frees the USM allocations that dpctl caches for reuse and that have no
    part in use or released while offloaded work may still use it, after
    releasing the objects held for offloaded tasks that have completed.
    Waits for the work on in-order queues that may still use their cached
    blocks.
    """
    drain_releases()
    with nogil:
        MemoryPool_EmptyCache(True)


def get_cache_limit():
    """get_cache_limit()

    Returns the number of bytes dpctl may cache for reuse in total, or
    ``None`` if there is no limit.
    """
    cdef size_t limit = MemoryPool_GetCacheLimit()
    if limit == SIZE_MAX:
        return None
    return limit


def set_cache_limit(nbytes):
    """set_cache_limit(nbytes)

    Sets the number of bytes dpctl may cache for reuse in total. ``None``
    removes the limit, and ``0`` stops caching. The cache is emptied if it
    holds more than the new limit. Free parts of USM allocations that are
    partly in use stay cached until the rest is released.

    The initial limit is ``0`` if the environment variable ``DPCTL_USM_POOL``
    is ``0``, and no limit otherwise.
    """
    cdef size_t limit = SIZE_MAX
    if nbytes is not None:
        if nbytes < 0:
            raise ValueError("Cache limit must be non-negative")
        limit = <size_t>nbytes
    with nogil:
        MemoryPool_SetCacheLimit(limit)


def get_max_split_size():
    """get_max_split_size()

    Returns the size in bytes from which cached blocks are neither split nor
    used for smaller allocations, or ``None`` if there is none.
    """
    cdef size_t nbytes = MemoryPool_GetMaxSplitSize()
    if nbytes == SIZE_MAX:
        return None
    return nbytes


def set_max_split_size(nbytes):
    """set_max_split_size(nbytes)

    Sets the size in bytes from which cached blocks are neither split nor
    used for allocations smaller than it, nor for allocations more than 1 MiB
    smaller than the block. ``None`` removes the limit, which is the default.

    Blocks kept whole can be freed by :func:`empty_cache` while smaller
    allocations are in use. A limit of at most 20 MiB also stops requests
    below 10 MiB from sharing 20 MiB allocations. The limit must be larger
    than 1 MiB.
    """
    cdef size_t limit = SIZE_MAX
    if nbytes is not None:
        if nbytes <= 1024 * 1024:
            raise ValueError("Maximal split size must be larger than 1 MiB")
        limit = <size_t>nbytes
    MemoryPool_SetMaxSplitSize(limit)


def get_pool_stats(queue=None, usm_type=None):
    """get_pool_stats(queue=None, usm_type=None)

    Returns a dictionary of the statistics of dpctl's memory pools, in total,
    or of the pool for the context and device of ``queue`` and USM kind
    ``usm_type``, ``"device"``, ``"shared"`` or ``"host"``, if both are given.

    The bytes of the blocks of the pools' USM allocations that are in use are
    ``"used_bytes"``, that were released while offloaded work may still use
    them ``"pending_bytes"``, and that are cached for reuse ``"cached_bytes"``.
    The bytes of the USM allocations are ``"reserved_bytes"``, and the highest
    used and reserved bytes since the last :func:`reset_peak_pool_stats` are
    ``"peak_used_bytes"`` and ``"peak_reserved_bytes"``. ``"free_blocks"`` is
    the number of cached blocks, and ``"num_allocations"``, ``"num_frees"``
    and ``"num_failed_allocations"`` count the USM allocations that the pools
    made, freed, and failed to make.

    The totals include pools that :func:`empty_cache` dropped for having no
    USM allocation left.
    """
    cdef MemoryPoolStats stats
    cdef _usm_type kind
    cdef DPCTLSyclQueueRef QRef = NULL

    if (queue is None) != (usm_type is None):
        raise TypeError("queue and usm_type must be given together")
    if queue is None:
        with nogil:
            MemoryPool_GetStats(&stats)
    else:
        if not isinstance(queue, SyclQueue):
            raise TypeError(
                f"Expected dpctl.SyclQueue, got {type(queue).__name__}"
            )
        if usm_type == "device":
            kind = _usm_type._USM_DEVICE
        elif usm_type == "shared":
            kind = _usm_type._USM_SHARED
        elif usm_type == "host":
            kind = _usm_type._USM_HOST
        else:
            raise ValueError(
                f"usm_type must be 'device', 'shared' or 'host', got "
                f"{usm_type!r}"
            )
        QRef = (<SyclQueue>queue).get_queue_ref()
        with nogil:
            MemoryPool_GetPoolStats(QRef, kind, &stats)
    return {
        "used_bytes": stats.used_bytes,
        "pending_bytes": stats.pending_bytes,
        "cached_bytes": stats.cached_bytes,
        "reserved_bytes": stats.reserved_bytes,
        "peak_used_bytes": stats.peak_used_bytes,
        "peak_reserved_bytes": stats.peak_reserved_bytes,
        "free_blocks": stats.free_blocks,
        "num_allocations": stats.allocations,
        "num_frees": stats.frees,
        "num_failed_allocations": stats.failed_allocations,
    }


def reset_peak_pool_stats():
    """reset_peak_pool_stats()

    Sets the peak used and reserved bytes of dpctl's memory pools, in total
    and of each pool, to the current ones.
    """
    with nogil:
        MemoryPool_ResetPeakStats()


def _get_pending_limit():
    """_get_pending_limit()

    Returns ``(ratio, floor, headroom)``: an allocation that misses the memory
    pool's cache waits for released blocks, rather than allocating more,
    while the bytes released while in use exceed the larger of ``floor`` and
    the smaller of ``ratio`` times the bytes in use and ``headroom`` times the
    device memory not in use or cached by the pool. A negative ``ratio`` means
    no limit, and a negative ``headroom`` no device memory term. ``floor`` is
    ``None`` while each device uses its default, 128 MiB for CPU devices and
    512 MiB for others.
    """
    cdef size_t floor = MemoryPool_GetPendingFloor()
    return (
        MemoryPool_GetPendingRatio(),
        None if floor == SIZE_MAX else floor,
        MemoryPool_GetPendingHeadroom(),
    )


def _set_pending_limit(ratio=None, floor=None, headroom=None):
    """_set_pending_limit(ratio=None, floor=None, headroom=None)

    Sets the limit described by :func:`_get_pending_limit`, leaving the parts
    given as ``None`` unchanged. A negative ``floor`` restores the default of
    each device.
    """
    if ratio is not None:
        MemoryPool_SetPendingRatio(float(ratio))
    if floor is not None:
        MemoryPool_SetPendingFloor(SIZE_MAX if floor < 0 else <size_t>floor)
    if headroom is not None:
        MemoryPool_SetPendingHeadroom(float(headroom))


def _get_gc_threshold():
    """_get_gc_threshold()

    Returns the fraction of a device's memory above which the memory pool
    frees cached memory of the device, oldest first, before allocating more.
    A value not in (0, 1) means it does not.
    """
    return MemoryPool_GetGcThreshold()


def _set_gc_threshold(fraction):
    """_set_gc_threshold(fraction)

    Sets the fraction described by :func:`_get_gc_threshold`.
    """
    MemoryPool_SetGcThreshold(float(fraction))


def _get_fail_fast():
    """_get_fail_fast()

    Returns whether device allocations larger than the device memory fail
    without waiting for queued work, as they cannot succeed.
    """
    return bool(MemoryPool_GetFailFast())


def _set_fail_fast(flag):
    """_set_fail_fast(flag)

    Sets the behavior described by :func:`_get_fail_fast`.
    """
    MemoryPool_SetFailFast(bool(flag))


def _pool_count():
    """_pool_count()

    Returns the number of pools, one per context, device and USM kind
    allocated from.
    """
    return MemoryPool_Count()


def _is_pooled(_Memory mem):
    """_is_pooled(mem)

    Returns whether the allocation ``mem`` owns comes from the memory pool.
    """
    return _pooled_opaque(mem) is not NULL


def _is_owned_by(_Memory mem, SyclQueue queue):
    """_is_owned_by(mem, queue)

    Returns whether the pooled allocation ``mem`` owns is owned by the
    in-order ``queue``, which then reuses it without waiting once released.
    """
    cdef void *opaque = _pooled_opaque(mem)
    return opaque is not NULL and OpaqueSmartPtr_IsOwnedBy(
        opaque, queue.get_queue_ref()
    )


def _shutdown_memory_pool():
    """_shutdown_memory_pool()

    Frees the cached USM allocations and frees those released from now on
    directly.
    """
    with nogil:
        MemoryPool_Shutdown()


# runs while the SYCL runtime is still up
atexit.register(_shutdown_memory_pool)


def _configure_pool_from_environment():
    """Sets the cache limit, maximal split size and pending limit from
    ``DPCTL_USM_POOL_CACHE_LIMIT``, ``DPCTL_USM_POOL_MAX_SPLIT_SIZE`` and
    ``DPCTL_USM_POOL_PENDING_FLOOR``, numbers of bytes, and
    ``DPCTL_USM_POOL_PENDING_RATIO``, a number, warning about and ignoring
    invalid values.
    ``DPCTL_USM_POOL=0`` takes precedence over the cache limit."""
    settings = [
        ("DPCTL_USM_POOL_MAX_SPLIT_SIZE", lambda v: set_max_split_size(int(v))),
        ("DPCTL_USM_POOL_PENDING_RATIO",
         lambda v: _set_pending_limit(ratio=float(v))),
        ("DPCTL_USM_POOL_PENDING_FLOOR",
         lambda v: _set_pending_limit(floor=int(v))),
        ("DPCTL_USM_POOL_PENDING_HEADROOM",
         lambda v: _set_pending_limit(headroom=float(v))),
        ("DPCTL_USM_POOL_GC_THRESHOLD",
         lambda v: _set_gc_threshold(float(v))),
    ]
    if os.environ.get("DPCTL_USM_POOL") == "0":
        set_cache_limit(0)
    else:
        settings.append(
            ("DPCTL_USM_POOL_CACHE_LIMIT", lambda v: set_cache_limit(int(v)))
        )
    for name, setter in settings:
        value = os.environ.get(name)
        if value is None:
            continue
        try:
            setter(value)
        except (ValueError, OverflowError) as e:
            warnings.warn(
                f"Ignoring {name}={value!r}: {e}", RuntimeWarning, stacklevel=2
            )


_configure_pool_from_environment()


cdef void *_pooled_opaque(object obj) noexcept:
    """The opaque pointer of the pooled allocation ``obj`` owns, or NULL"""
    cdef void *opaque = NULL
    if isinstance(obj, _Memory):
        opaque = (<_Memory>obj)._opaque_ptr
        if opaque is not NULL and OpaqueSmartPtr_IsPooled(opaque):
            return opaque
    return NULL


cdef class _PooledOwner:
    """Shares ownership of a pooled block found by its address"""
    cdef void *_opaque_ptr

    def __cinit__(self):
        self._opaque_ptr = NULL

    def __dealloc__(self):
        if self._opaque_ptr is not NULL:
            OpaqueSmartPtr_Delete(self._opaque_ptr)


cdef object _carried_memory(object obj):
    """``obj`` if it is a ``_Memory``, its ``usm_data`` if that is one, or
    None"""
    if isinstance(obj, _Memory):
        return obj
    try:
        mem = getattr(obj, "usm_data", None)
    except Exception:
        return None
    return mem if isinstance(mem, _Memory) else None


cdef object _suai_owner(object obj, DPCTLSyclQueueRef QRef):
    """A new owner of the pooled block in use, in the context of ``QRef``,
    that the ``__sycl_usm_array_interface__`` of ``obj`` points into, or
    None"""
    cdef size_t ptr = 0
    cdef void *opaque = NULL
    cdef _PooledOwner owner
    try:
        iface = getattr(obj, "__sycl_usm_array_interface__", None)
        if not isinstance(iface, dict):
            return None
        data = iface.get("data")
        if not isinstance(data, tuple) or not data:
            return None
        ptr = <size_t>data[0]
    except Exception:
        return None
    opaque = OpaqueSmartPtr_OwnerAt(<void *>ptr, QRef)
    if opaque is NULL:
        return None
    owner = _PooledOwner.__new__(_PooledOwner)
    owner._opaque_ptr = opaque
    return owner


cdef object _pooled_owner(object obj, DPCTLSyclQueueRef QRef):
    """An object owning the pooled allocation that ``obj`` is or carries, or
    None: ``obj`` itself, its ``usm_data``, or, for objects with neither, a
    new owner of the block its ``__sycl_usm_array_interface__`` points
    into."""
    mem = _carried_memory(obj)
    if mem is not None:
        return mem if _pooled_opaque(mem) is not NULL else None
    return _suai_owner(obj, QRef)


cdef void *_owner_opaque(object owner) noexcept:
    """The opaque pointer of an owner from ``_pooled_owner``"""
    if isinstance(owner, _Memory):
        return (<_Memory>owner)._opaque_ptr
    return (<_PooledOwner>owner)._opaque_ptr


cdef bint _record_use(void *opaque, DPCTLSyclEventRef ERef) noexcept nogil:
    """Records that the work behind ``ERef`` may use a pooled allocation"""
    return OpaqueSmartPtr_RecordUse(opaque, ERef)


cdef bint _owned_by(void *opaque, DPCTLSyclQueueRef QRef) noexcept nogil:
    """Whether a pooled allocation is owned by the in-order queue"""
    return OpaqueSmartPtr_IsOwnedBy(opaque, QRef)


set_pool_use_hooks(_pooled_owner, _owner_opaque, _record_use, _owned_by)


cdef api void * Memory_GetOpaquePointer(_Memory obj):
    "Opaque pointer value"
    return obj.get_opaque_ptr()

cdef api DPCTLSyclUSMRef Memory_GetUsmPointer(_Memory obj):
    "Pointer of USM allocation"
    return obj.get_data_ptr()

cdef api DPCTLSyclContextRef Memory_GetContextRef(_Memory obj):
    "Context reference to which USM allocation is bound"
    return obj.queue._context.get_context_ref()

cdef api DPCTLSyclQueueRef Memory_GetQueueRef(_Memory obj):
    """Queue associated with this allocation, used
    for copying, population, etc."""
    return obj.queue.get_queue_ref()

cdef api size_t Memory_GetNumBytes(_Memory obj):
    "Size of the allocation in bytes."
    return <size_t>obj.nbytes

cdef api object Memory_Make(
    DPCTLSyclUSMRef ptr,
    size_t nbytes,
    DPCTLSyclQueueRef QRef,
    object owner
):
    "Create _Memory Python object from preallocated memory."
    return _Memory.create_from_usm_pointer_size_qref(
        ptr, nbytes, QRef, memory_owner=owner
    )


cdef api void *Memory_PoolAllocate(
    size_t nbytes,
    _usm_type kind,
    DPCTLSyclQueueRef QRef
) noexcept nogil:
    """Allocates USM through the memory pool, returning the opaque pointer
    owning it, or NULL if it could not be allocated. Does not need the GIL.
    Waits for the blocks released to the pool while in use only if called
    without the GIL, as the work using them may need it."""
    cdef bint may_wait = not PyGILState_Check()
    cdef void *opaque = OpaqueSmartPtr_Allocate(nbytes, kind, QRef, may_wait)
    if opaque is NULL and OpaqueSmartPtr_FailsFast(nbytes, kind, QRef):
        return NULL
    if opaque is NULL:
        MemoryPool_EmptyCache(may_wait)
        opaque = OpaqueSmartPtr_Allocate(nbytes, kind, QRef, may_wait)
    if opaque is NULL and not PyGILState_Check():
        opaque = OpaqueSmartPtr_AllocateAfterReleased(nbytes, kind, QRef)
    return opaque

cdef api DPCTLSyclUSMRef Memory_PoolGetPointer(void *opaque) noexcept nogil:
    "USM pointer owned by an opaque pointer from Memory_PoolAllocate"
    return <DPCTLSyclUSMRef>OpaqueSmartPtr_Get(opaque)

cdef api void Memory_PoolRelease(void *opaque) noexcept nogil:
    """Deletes an opaque pointer from Memory_PoolAllocate. The USM returns to
    the pool once nothing else owns it, so no work may still be using it."""
    OpaqueSmartPtr_Delete(opaque)

cdef api int Memory_PoolOwns(void *opaque) noexcept nogil:
    """1 if the allocation owned by an opaque pointer, a
    ``std::shared_ptr<void> *``, comes from the memory pool, and 0 otherwise"""
    return 1 if OpaqueSmartPtr_IsPooled(opaque) else 0

cdef api int Memory_PoolRecordUse(
    void *opaque, DPCTLSyclEventRef ERef
) noexcept nogil:
    """Records that the work behind ``ERef`` may use the pooled allocation
    owned by an opaque pointer, a ``std::shared_ptr<void> *``, so that the
    pool does not reuse it before that work completes. Returns 1 if it was
    recorded, and 0 if the allocation is not pooled or recording failed."""
    return 1 if OpaqueSmartPtr_RecordUse(opaque, ERef) else 0

cdef api int Memory_PoolIsOwnedBy(
    void *opaque, DPCTLSyclQueueRef QRef
) noexcept nogil:
    """1 if the pooled allocation owned by an opaque pointer, a
    ``std::shared_ptr<void> *``, is owned by the in-order queue behind
    ``QRef``, which then reuses it only for work submitted after the work
    using it, and 0 otherwise"""
    return 1 if OpaqueSmartPtr_IsOwnedBy(opaque, QRef) else 0

cdef api int Memory_PoolRecordQueue(
    void *opaque, DPCTLSyclQueueRef QRef
) noexcept nogil:
    """Records that work submitted to the queue behind ``QRef`` may use the
    pooled allocation owned by an opaque pointer, a
    ``std::shared_ptr<void> *``. Once released, the allocation is not reused
    before the work submitted there until then has completed. Returns 1 if it
    was recorded, and 0 if the allocation is not pooled or recording
    failed."""
    return 1 if OpaqueSmartPtr_RecordQueue(opaque, QRef) else 0

cdef api void Memory_PoolEmptyCache() noexcept nogil:
    """Frees the USM allocations cached by the memory pool. Waits for the
    work on in-order queues that may still use cached blocks only if called
    without the GIL."""
    MemoryPool_EmptyCache(not PyGILState_Check())


# ─── IPC Memory Handle ────────────────────────────────────────────────

cdef class IPCMemoryHandle:
    """Wrapper around a SYCL IPC memory handle.

    Instances are created by passing a :class:`MemoryUSMDevice` to the
    constructor. The resulting object exposes :meth:`to_bytes` which
    returns an opaque ``bytes`` payload suitable for inter-process
    transport (e.g. via pickle, ZMQ, shared-memory).

    On the receiving side, call :meth:`IPCMemoryHandle.open` with the
    payload and a target device to obtain a :class:`MemoryIPCDevice`
    backed by the IPC-mapped memory.

    Parameters
    ----------
    usm_memory : MemoryUSMDevice
        USM device memory object whose pointer to export.

    Raises
    ------
    TypeError
        If *usm_memory* is not a MemoryUSMDevice instance.
    RuntimeError
        If IPC memory is not supported or the handle export fails.

    Examples
    --------
    Sender process::

        from dpctl.memory import MemoryUSMDevice, IPCMemoryHandle
        mem = MemoryUSMDevice(4096)
        handle = IPCMemoryHandle(mem)
        raw = handle.to_bytes()  # send to another process

    Receiver process::

        from dpctl.memory import IPCMemoryHandle
        mapped_mem = IPCMemoryHandle.open(raw, device, nbytes=4096)
        # ... use mapped_mem ...
        IPCMemoryHandle.close_mapping(mapped_mem)
    """

    cdef bytes _handle_bytes
    cdef SyclContext _ctx
    cdef void *_opaque_ptr
    cdef bint _closed

    def __cinit__(self):
        self._handle_bytes = None
        self._ctx = None
        self._opaque_ptr = NULL
        self._closed = False

    @staticmethod
    def is_available():
        """Return whether IPC memory support is available in this build.

        Returns
        -------
        bool
            ``True`` if IPC memory functions are available, ``False``
            otherwise (stub build without oneAPI IPC support).
        """
        return bool(DPCTLIPCMem_Available())

    def __init__(self, _Memory usm_memory not None):
        if not DPCTLIPCMem_Available():
            raise RuntimeError("IPC memory not supported in this build")

        if not isinstance(usm_memory, MemoryUSMDevice):
            raise TypeError(
                "IPC handles are only supported for USM device "
                "allocations, not " + type(usm_memory).__name__
            )

        cdef DPCTLSyclUSMRef ptr = usm_memory._memory_ptr
        if ptr is NULL:
            raise ValueError("USM memory object has a null pointer")

        cdef void *src_opaque = usm_memory._opaque_ptr
        if src_opaque is NULL:
            raise ValueError(
                "USM memory object does not own its allocation"
            )

        cdef SyclDevice dev = usm_memory.sycl_device
        if not dev.has_aspect_ext_oneapi_ipc_memory:
            raise RuntimeError(
                "Device does not support IPC memory "
                "(aspect::ext_oneapi_ipc_memory)"
            )

        cdef SyclQueue q = usm_memory.queue
        cdef SyclContext context = q.sycl_context

        cdef DPCTLSyclContextRef ctx_ref = context.get_context_ref()
        cdef char *data_out = NULL
        cdef size_t size_out = 0

        cdef int rc = DPCTLIPCMem_GetHandle(ptr, ctx_ref, &data_out, &size_out)
        if rc != 0:
            raise RuntimeError(
                "DPCTLIPCMem_GetHandle failed \u2014 IPC handle export failed"
            )

        try:
            self._handle_bytes = PyBytes_FromStringAndSize(
                data_out, <Py_ssize_t>size_out)
        finally:
            DPCTLIPCMem_FreeHandleData(data_out)

        self._opaque_ptr = OpaqueSmartPtr_Copy(src_opaque)
        self._ctx = context
        self._closed = False

    def to_bytes(self):
        """Return the raw IPC handle data as ``bytes``.

        The returned object can be pickled, sent over a socket, or
        written to shared memory for another process to consume via
        :meth:`open`.
        """
        if self._closed:
            raise RuntimeError("IPC handle has already been closed")
        return self._handle_bytes

    @staticmethod
    def open(bytes handle_bytes not None,
             SyclDevice device not None,
             Py_ssize_t nbytes):
        """Open an IPC handle in this process.

        Parameters
        ----------
        handle_bytes : bytes
            Opaque payload from :meth:`to_bytes` (possibly from another
            process).
        device : dpctl.SyclDevice
            Device to map the memory on.
        nbytes : int
            Byte size of the original allocation. Must be > 0.

        Returns
        -------
        MemoryIPCDevice
            A USM device memory object backed by the IPC-mapped pointer.
            Call :meth:`close_mapping` when done.

        Raises
        ------
        RuntimeError
            If the device does not support IPC memory or the handle
            cannot be opened.
        ValueError
            If *nbytes* <= 0.
        """
        if not DPCTLIPCMem_Available():
            raise RuntimeError("IPC memory not supported in this build")

        if not device.has_aspect_ext_oneapi_ipc_memory:
            raise RuntimeError(
                "Device does not support IPC memory "
                "(aspect::ext_oneapi_ipc_memory)"
            )

        if nbytes <= 0:
            raise ValueError("nbytes must be > 0 for IPC open")

        cdef const char *raw = PyBytes_AS_STRING(handle_bytes)
        cdef size_t raw_size = <size_t>len(handle_bytes)

        cdef SyclContext context = device.sycl_platform.default_context

        cdef DPCTLSyclContextRef ctx_ref = context.get_context_ref()
        cdef DPCTLSyclDeviceRef dev_ref = device.get_device_ref()

        cdef DPCTLSyclUSMRef mapped_ptr = DPCTLIPCMem_OpenHandle(
            raw, raw_size, ctx_ref, dev_ref)
        if mapped_ptr is NULL:
            raise RuntimeError("DPCTLIPCMem_OpenHandle failed")

        cdef SyclQueue q
        try:
            q = dpctl.SyclQueue(context, device)
        except Exception:
            DPCTLIPCMem_CloseHandle(mapped_ptr, ctx_ref)
            raise

        # Ownership of mapped_ptr transfers unconditionally to the helper.
        # It will close the mapping on any failure; on success the returned
        # MemoryIPCDevice owns it.
        return MemoryIPCDevice.create_ipc_from_usm_pointer_size_qref(
            mapped_ptr, nbytes, q.get_queue_ref())

    @staticmethod
    def close_mapping(MemoryUSMDevice usm_memory not None):
        """Explicitly close an IPC mapping.

        After calling this, *usm_memory* is invalidated and must not be
        used again.

        Parameters
        ----------
        usm_memory : MemoryIPCDevice
            The memory object returned by :meth:`open`.
        """
        cdef DPCTLSyclUSMRef ptr
        cdef DPCTLSyclContextRef ctx_ref

        if not DPCTLIPCMem_Available():
            raise RuntimeError("IPC memory not supported in this build")

        if not isinstance(usm_memory, MemoryIPCDevice):
            raise RuntimeError(
                "close_mapping called on a non-IPC memory object; "
                "this method is only valid for IPC-mapped memory"
            )

        ptr = usm_memory._memory_ptr
        if ptr is NULL:
            return

        ctx_ref = DPCTLQueue_GetContext(usm_memory.queue.get_queue_ref())
        DPCTLIPCMem_CloseHandle(ptr, ctx_ref)
        DPCTLContext_Delete(ctx_ref)

        usm_memory._memory_ptr = NULL
        usm_memory.nbytes = 0

    def close(self):
        """Mark this handle object as closed."""
        self._closed = True

    def __dealloc__(self):
        if self._opaque_ptr is not NULL:
            OpaqueSmartPtr_Delete(self._opaque_ptr)
            self._opaque_ptr = NULL
        self._closed = True

    def __repr__(self):
        cdef Py_ssize_t sz = 0
        if self._handle_bytes is not None:
            sz = len(self._handle_bytes)
        return (
            f"IPCMemoryHandle(size={sz}, closed={self._closed})"
        )


# ─── SYCL IPC free functions ──────────────────────────────────────────

def SyclIPCGetMemHandle(MemoryUSMDevice usm_memory not None):
    """Export a USM device allocation as IPC handle bytes.

    Parameters
    ----------
    usm_memory : MemoryUSMDevice
        USM device memory to export.

    Returns
    -------
    bytes
        Opaque IPC handle data for cross-process transport.
    """
    cdef IPCMemoryHandle h = IPCMemoryHandle(usm_memory)
    return h.to_bytes()


def SyclIPCOpenMemHandle(bytes handle_bytes not None,
                         SyclDevice device not None,
                         Py_ssize_t nbytes):
    """Open an IPC handle and return a mapped MemoryIPCDevice.

    Parameters
    ----------
    handle_bytes : bytes
        Opaque payload from :func:`SyclIPCGetMemHandle`.
    device : dpctl.SyclDevice
        Device to map the memory on.
    nbytes : int
        Byte size of the original allocation.

    Returns
    -------
    MemoryIPCDevice
        Mapped IPC memory. Must be closed with :func:`SyclIPCCloseMemHandle`.
    """
    return IPCMemoryHandle.open(handle_bytes, device, nbytes)


def SyclIPCCloseMemHandle(MemoryUSMDevice usm_memory not None):
    """Close an IPC memory mapping.

    After this call, *usm_memory* is invalidated.

    Parameters
    ----------
    usm_memory : MemoryIPCDevice
        The memory object returned by :func:`SyclIPCOpenMemHandle`.
    """
    IPCMemoryHandle.close_mapping(usm_memory)
