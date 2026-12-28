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

""" This file declares the SyclQueue extension type.
"""

from libcpp cimport bool as cpp_bool

from ._backend cimport (
    DPCTLSyclDeviceRef,
    DPCTLSyclEventRef,
    DPCTLSyclQueueRef,
    DPCTLSyclRawKernelArgRef,
    DPCTLSyclWorkGroupMemoryRef,
    _arg_data_type,
)
from ._sycl_context cimport SyclContext
from ._sycl_device cimport SyclDevice
from ._sycl_event cimport SyclEvent
from .compiler._compiler cimport SyclKernel


cdef public api class _SyclQueue [
    object Py_SyclQueueObject, type Py_SyclQueueType
]:
    """ Python data owner class for a sycl::queue.
    """
    cdef DPCTLSyclQueueRef _queue_ref
    cdef SyclContext _context
    cdef SyclDevice _device


cdef public api class SyclQueue (_SyclQueue) [
    object PySyclQueueObject, type PySyclQueueType
]:
    """ Python wrapper class for a sycl::queue.
    """
    # lets dpctl.utils.SequentialOrderManager hold queues by weak reference;
    # here rather than in _SyclQueue, so that it follows the vtable pointer and
    # leaves the offsets that extensions built against earlier dpctl use as
    # they were
    cdef object __weakref__
    cdef int _init_queue_default(self, int)
    cdef int _init_queue_from__SyclQueue(self, _SyclQueue)
    cdef int _init_queue_from_DPCTLSyclDeviceRef(self, DPCTLSyclDeviceRef, int)
    cdef int _init_queue_from_device(self, SyclDevice, int)
    cdef int _init_queue_from_filter_string(self, const char *, int)
    cdef int _init_queue_from_context_and_device(
        self, SyclContext, SyclDevice, int
    )
    cdef int _init_queue_from_capsule(self, object)
    cdef int _populate_args(
        self,
        list args,
        void **kargs,
        _arg_data_type *kargty,
        list _converted
    )
    cdef int _populate_range(self, size_t Range[3], list gS, size_t nGS)

    @staticmethod
    cdef SyclQueue _create(DPCTLSyclQueueRef qref)

    @staticmethod
    cdef SyclQueue _create_from_context_and_device(
        SyclContext ctx, SyclDevice dev, int props=*
    )
    cdef cpp_bool equals(self, SyclQueue q)
    cpdef SyclContext get_sycl_context(self)
    cpdef SyclDevice get_sycl_device(self)
    cdef DPCTLSyclQueueRef get_queue_ref(self)
    cpdef SyclEvent _submit_keep_args_alive(
        self,
        object args,
        list dEvents
    )
    cpdef SyclEvent submit_async(
        self,
        SyclKernel kernel,
        list args,
        list gS,
        list lS=*,
        list dEvents=*
    )
    cpdef SyclEvent submit(
        self,
        SyclKernel kernel,
        list args,
        list gS,
        list lS=*,
        list dEvents=*
    )
    cpdef void wait(self)
    cdef DPCTLSyclQueueRef get_queue_ref(self)
    cpdef memcpy(self, dest, src, size_t count)
    cpdef SyclEvent memcpy_async(self, dest, src, size_t count, list dEvents=*)
    cpdef copy(self, dest, src, size_t count, dtype=*)
    cpdef SyclEvent copy_async(
        self, dest, src, size_t count, list dEvents=*, dtype=*
    )
    cpdef fill(self, dest, value, size_t count, dtype=*)
    cpdef SyclEvent fill_async(
        self, dest, value, size_t count, list dEvents=*, dtype=*
    )
    cpdef memset(self, mem, int val, size_t count=*)
    cpdef SyclEvent memset_async(
        self, mem, int val, size_t count=*, list dEvents=*
    )
    cpdef prefetch(self, ptr, size_t count=*)
    cpdef mem_advise(self, ptr, size_t count, int mem)
    cpdef SyclEvent submit_barrier(self, dependent_events=*)
    # after existing methods, to keep their vtable slots
    cpdef SyclEvent keep_args_alive(self, object args, object depends=*)

cdef public api class _WorkGroupMemory [
    object Py_WorkGroupMemoryObject, type Py_WorkGroupMemoryType
]:
    cdef DPCTLSyclWorkGroupMemoryRef _mem_ref

cdef public api class WorkGroupMemory(_WorkGroupMemory) [
    object PyWorkGroupMemoryObject, type PyWorkGroupMemoryType
]:
    pass

cdef public api class _RawKernelArg [
    object Py_RawKernelArgObject, type Py_RawKernelArgType
]:
    cdef DPCTLSyclRawKernelArgRef _arg_ref

cdef public api class RawKernelArg(_RawKernelArg) [
    object PyRawKernelArgObject, type PyRawKernelArgType
]:
    pass

cdef bint drain_releases()
cdef size_t wait_for_releases(
    size_t max_items, DPCTLSyclQueueRef QRef
) noexcept nogil

# returns an object owning the pooled allocation an object is or carries, or
# None
ctypedef object (*pooled_owner_fn)(object, DPCTLSyclQueueRef)
# returns the opaque pointer of an owner from pooled_owner_fn
ctypedef void *(*owner_opaque_fn)(object) noexcept
# records a use of a pooled allocation, returning whether it was recorded
ctypedef bint (*record_use_fn)(void *, DPCTLSyclEventRef) noexcept nogil
# whether a pooled allocation is owned by the in-order queue
ctypedef bint (*owned_by_fn)(void *, DPCTLSyclQueueRef) noexcept nogil
cdef void set_pool_use_hooks(
    pooled_owner_fn, owner_opaque_fn, record_use_fn, owned_by_fn
) noexcept
