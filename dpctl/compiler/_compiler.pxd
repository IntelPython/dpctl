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


"""The Cython declarations for the functions defined in _compiler.pyx.
"""


from .._backend cimport (
    DPCTLSyclDeviceImageRef,
    DPCTLSyclInputKernelBundleRef,
    DPCTLSyclKernelBundleRef,
    DPCTLSyclKernelIdRef,
    DPCTLSyclKernelRef,
    DPCTLSyclObjectKernelBundleRef,
)
from .._sycl_context cimport SyclContext
from .._sycl_device cimport SyclDevice
from .._sycl_queue cimport SyclQueue


cdef api class SyclKernel [object PySyclKernelObject, type PySyclKernelType]:
    ''' Wraps a sycl::kernel object created from an OpenCL interoperability
        kernel.
    '''
    cdef DPCTLSyclKernelRef _kernel_ref
    cdef str _function_name
    cdef DPCTLSyclKernelRef get_kernel_ref (self)

    @staticmethod
    cdef SyclKernel _create (DPCTLSyclKernelRef kref, str name)


cdef api class SyclKernelId [
    object PySyclKernelIdObject, type PySyclKernelIdType
]:
    """ Wraps a ``sycl::kernel_id`` object.
    """
    cdef DPCTLSyclKernelIdRef _kernel_id_ref
    cdef DPCTLSyclKernelIdRef get_kernel_id_ref(self)

    @staticmethod
    cdef SyclKernelId _create(DPCTLSyclKernelIdRef kid_ref)


cdef api class SyclKernelBundle [
    object PySyclKernelBundleObject, type PySyclKernelBundleType
]:
    """
    Wraps a sycl::kernel_bundle<sycl::bundle_state::executable> object created
    by using SYCL interoperability layer for OpenCL and Level-Zero backends.
    SyclKernelBundle exposes the C API from
    dpctl_sycl_kernel_bundle_interface.h.
    A SyclKernelBundle can be created from either a source string or a SPIR-V
    binary file.
    """
    cdef DPCTLSyclKernelBundleRef _kernel_bundle_ref
    cdef bint _is_sycl_source
    cdef DPCTLSyclInputKernelBundleRef _input_ref
    cdef DPCTLSyclObjectKernelBundleRef _object_ref
    cdef int _state

    @staticmethod
    cdef SyclKernelBundle _create (DPCTLSyclKernelBundleRef kbref,
                                   bint _is_sycl_source)

    @staticmethod
    cdef SyclKernelBundle _create_input (DPCTLSyclInputKernelBundleRef kbref)

    @staticmethod
    cdef SyclKernelBundle _create_object (DPCTLSyclObjectKernelBundleRef kbref)

    cdef DPCTLSyclKernelBundleRef get_kernel_bundle_ref (self)
    cdef DPCTLSyclInputKernelBundleRef get_input_kernel_bundle_ref (self)
    cdef DPCTLSyclObjectKernelBundleRef get_object_kernel_bundle_ref (self)
    cdef _require_executable (self, str what)
    cdef bint _device_image_has_kernel (
        self, size_t index, SyclKernelId kernel_id, SyclDevice device
    )
    cpdef SyclKernel get_sycl_kernel(self, str kernel_name)


cdef class SyclDeviceImage:
    """ A device image of a :class:`SyclKernelBundle`.
    """
    cdef SyclKernelBundle _kernel_bundle
    cdef size_t _index
    cdef DPCTLSyclDeviceImageRef _image_ref
    cdef int _state


cpdef create_kernel_bundle_from_source (
    SyclQueue q, unicode source, unicode copts=*
)
cpdef create_kernel_bundle_from_spirv (
    SyclQueue q,
    const unsigned char[::1] IL,
    unicode copts=*,
    list specializations=*,
)

cpdef create_kernel_bundle_from_sycl_source(SyclQueue q, unicode source,
                                            list headers=*,
                                            list registered_names=*,
                                            list copts=*)

cpdef bint is_sycl_source_compilation_available()

cpdef tuple get_kernel_ids()

cpdef bint is_compatible(object kernel_ids, SyclDevice device)
