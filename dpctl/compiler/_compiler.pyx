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

"""Implements a Python interface for SYCL's kernel bundle and kernel runtime
classes.

The module also provides functions to create a SYCL kernel bundle from either
an OpenCL source string or a SPIR-V binary file.

"""

from cpython.buffer cimport (
    Py_buffer,
    PyBUF_ANY_CONTIGUOUS,
    PyBUF_SIMPLE,
    PyBuffer_Release,
    PyObject_CheckBuffer,
    PyObject_GetBuffer,
)
from cpython.bytes cimport PyBytes_FromStringAndSize
from libc.stdint cimport UINT32_MAX, uint32_t
from libc.stdlib cimport free, malloc
from libc.string cimport memcmp, memcpy
from libcpp cimport bool as cpp_bool

from dpctl._backend cimport (  # noqa: E211, E402;
    DPCTLBuildOptionList_Append,
    DPCTLBuildOptionList_Create,
    DPCTLBuildOptionList_Delete,
    DPCTLBuildOptionListRef,
    DPCTLCString_Delete,
    DPCTLDevice_AreEq,
    DPCTLDevice_Delete,
    DPCTLDeviceImage_HasKernel,
    DPCTLDeviceVector_CreateFromArray,
    DPCTLDeviceVector_Delete,
    DPCTLDeviceVector_GetAt,
    DPCTLDeviceVector_Size,
    DPCTLDeviceVectorRef,
    DPCTLInputKernelBundle_Build,
    DPCTLInputKernelBundle_CanCreateFromContext,
    DPCTLInputKernelBundle_Compile,
    DPCTLInputKernelBundle_ContainsSpecializationConstants,
    DPCTLInputKernelBundle_Copy,
    DPCTLInputKernelBundle_CreateFromContext,
    DPCTLInputKernelBundle_CreateFromContextWithSelector,
    DPCTLInputKernelBundle_Delete,
    DPCTLInputKernelBundle_DeviceImageHasKernel,
    DPCTLInputKernelBundle_GetBackend,
    DPCTLInputKernelBundle_GetContext,
    DPCTLInputKernelBundle_GetDevices,
    DPCTLInputKernelBundle_GetKernelIds,
    DPCTLInputKernelBundle_GetNumDeviceImages,
    DPCTLInputKernelBundle_HasKernelId,
    DPCTLInputKernelBundle_IsEmpty,
    DPCTLInputKernelBundle_Join,
    DPCTLInputKernelBundle_NativeSpecializationConstant,
    DPCTLKernel_Copy,
    DPCTLKernel_Delete,
    DPCTLKernel_GetCompileNumSubGroups,
    DPCTLKernel_GetCompileNumSubGroupsForDevice,
    DPCTLKernel_GetCompileSubGroupSize,
    DPCTLKernel_GetCompileSubGroupSizeForDevice,
    DPCTLKernel_GetDevices,
    DPCTLKernel_GetMaxNumSubGroups,
    DPCTLKernel_GetMaxNumSubGroupsForDevice,
    DPCTLKernel_GetMaxSubGroupSize,
    DPCTLKernel_GetMaxSubGroupSizeForDevice,
    DPCTLKernel_GetNumArgs,
    DPCTLKernel_GetPreferredWorkGroupSizeMultiple,
    DPCTLKernel_GetPreferredWorkGroupSizeMultipleForDevice,
    DPCTLKernel_GetPrivateMemSize,
    DPCTLKernel_GetPrivateMemSizeForDevice,
    DPCTLKernel_GetWorkGroupSize,
    DPCTLKernel_GetWorkGroupSizeForDevice,
    DPCTLKernelBuildLog_Create,
    DPCTLKernelBuildLog_Delete,
    DPCTLKernelBuildLog_Get,
    DPCTLKernelBuildLogRef,
    DPCTLKernelBundle_CanCreateFromContext,
    DPCTLKernelBundle_ContainsSpecializationConstants,
    DPCTLKernelBundle_Copy,
    DPCTLKernelBundle_CreateFromContext,
    DPCTLKernelBundle_CreateFromContextWithSelector,
    DPCTLKernelBundle_CreateFromOCLSourceWithBuildLog,
    DPCTLKernelBundle_CreateFromSpirvWithBuildLog,
    DPCTLKernelBundle_CreateFromSYCLSource,
    DPCTLKernelBundle_CreateFromSYCLSource_Available,
    DPCTLKernelBundle_Delete,
    DPCTLKernelBundle_DeviceImageHasKernel,
    DPCTLKernelBundle_GetBackend,
    DPCTLKernelBundle_GetContext,
    DPCTLKernelBundle_GetDevices,
    DPCTLKernelBundle_GetKernel,
    DPCTLKernelBundle_GetKernelById,
    DPCTLKernelBundle_GetKernelIds,
    DPCTLKernelBundle_GetNumDeviceImages,
    DPCTLKernelBundle_GetSyclKernel,
    DPCTLKernelBundle_HasKernel,
    DPCTLKernelBundle_HasKernelId,
    DPCTLKernelBundle_HasSyclKernel,
    DPCTLKernelBundle_IsEmpty,
    DPCTLKernelBundle_Join,
    DPCTLKernelBundle_NativeSpecializationConstant,
    DPCTLKernelId_AreEq,
    DPCTLKernelId_Copy,
    DPCTLKernelId_Delete,
    DPCTLKernelId_GetAll,
    DPCTLKernelId_GetName,
    DPCTLKernelId_Hash,
    DPCTLKernelId_IsCompatible,
    DPCTLKernelId_LoadLibrary,
    DPCTLKernelIdVector_CreateFromArray,
    DPCTLKernelIdVector_Delete,
    DPCTLKernelIdVector_GetAt,
    DPCTLKernelIdVector_Size,
    DPCTLKernelIdVectorRef,
    DPCTLKernelNameList_Append,
    DPCTLKernelNameList_Create,
    DPCTLKernelNameList_Delete,
    DPCTLKernelNameListRef,
    DPCTLObjectKernelBundle_CanCreateFromContext,
    DPCTLObjectKernelBundle_ContainsSpecializationConstants,
    DPCTLObjectKernelBundle_Copy,
    DPCTLObjectKernelBundle_CreateFromContext,
    DPCTLObjectKernelBundle_CreateFromContextWithSelector,
    DPCTLObjectKernelBundle_Delete,
    DPCTLObjectKernelBundle_DeviceImageHasKernel,
    DPCTLObjectKernelBundle_GetBackend,
    DPCTLObjectKernelBundle_GetContext,
    DPCTLObjectKernelBundle_GetDevices,
    DPCTLObjectKernelBundle_GetKernelIds,
    DPCTLObjectKernelBundle_GetNumDeviceImages,
    DPCTLObjectKernelBundle_HasKernelId,
    DPCTLObjectKernelBundle_IsEmpty,
    DPCTLObjectKernelBundle_Join,
    DPCTLObjectKernelBundle_Link,
    DPCTLObjectKernelBundle_NativeSpecializationConstant,
    DPCTLSyclContextRef,
    DPCTLSyclDeviceImageRef,
    DPCTLSyclDeviceRef,
    DPCTLSyclInputKernelBundleRef,
    DPCTLSyclKernelBundleRef,
    DPCTLSyclKernelIdRef,
    DPCTLSyclKernelRef,
    DPCTLSyclObjectKernelBundleRef,
    DPCTLVirtualHeaderList_Append,
    DPCTLVirtualHeaderList_Create,
    DPCTLVirtualHeaderList_Delete,
    DPCTLVirtualHeaderListRef,
    _backend_type,
    _spec_const,
)

import numbers
import os
import warnings

import numpy as np

from dpctl._dtype_utils import as_dtype, is_supported_dtype
from dpctl.enum_types import backend_type

__all__ = [
    "build",
    "compile",
    "create_kernel_bundle_from_source",
    "create_kernel_bundle_from_spirv",
    "create_kernel_bundle_from_sycl_source",
    "get_kernel_bundle",
    "get_kernel_ids",
    "has_kernel_bundle",
    "is_compatible",
    "is_sycl_source_compilation_available",
    "join",
    "link",
    "load_kernel_library",
    "SyclDeviceImage",
    "SyclInputKernelBundle",
    "SyclKernel",
    "SyclKernelBundle",
    "SyclKernelBundleCompilationError",
    "SyclKernelId",
    "SyclObjectKernelBundle",
    "SpecializationConstant",
]

cdef class SyclKernelBundleCompilationError(Exception):
    """This exception is raised when a ``sycl::kernel_bundle`` could not be
       created, compiled, linked, built or joined.
    """
    pass


cpdef bint is_sycl_source_compilation_available():
    """Returns True if dpctl was built with compiler that supports the DPC++
       `kernel_compiler` extension API used by
       :func:`create_kernel_bundle_from_sycl_source`.

       Device support is separate; callers should also check
       ``q.sycl_device.can_compile('sycl')`` (or similar) for specific devices.
    """
    return DPCTLKernelBundle_CreateFromSYCLSource_Available()


cdef enum _kernel_bundle_state:
    _KB_STATE_EXECUTABLE = 0
    _KB_STATE_INPUT = 1
    _KB_STATE_OBJECT = 2


cdef object _backend_type_to_enum(_backend_type BTy):
    if BTy == _backend_type._CUDA:
        return backend_type.cuda
    elif BTy == _backend_type._HIP:
        return backend_type.hip
    elif BTy == _backend_type._LEVEL_ZERO:
        return backend_type.level_zero
    elif BTy == _backend_type._OPENCL:
        return backend_type.opencl
    else:
        raise ValueError("Unknown backend type.")


cdef str _state_to_str(int state):
    if state == _KB_STATE_INPUT:
        return "input"
    elif state == _KB_STATE_OBJECT:
        return "object"
    return "executable"


cdef _kernel_bundle_state _state_from_str(str state) except *:
    if state == "executable":
        return _KB_STATE_EXECUTABLE
    elif state == "input":
        return _KB_STATE_INPUT
    elif state == "object":
        return _KB_STATE_OBJECT
    raise ValueError(
        "Kernel bundle state must be 'input', 'object' or 'executable', "
        f"got '{state}'"
    )


cdef DPCTLDeviceVectorRef _device_vector(object devices) except *:
    """ Returns a new device vector, or NULL if ``devices`` is None."""
    cdef DPCTLSyclDeviceRef *DRefs = NULL
    cdef DPCTLDeviceVectorRef DVRef = NULL
    cdef size_t i
    if devices is None:
        return NULL
    if isinstance(devices, SyclDevice):
        devices = (devices,)
    devices = tuple(devices)
    for d in devices:
        if not isinstance(d, SyclDevice):
            raise TypeError(
                f"Expected a sequence of SyclDevice objects, got {type(d)}"
            )
    DRefs = <DPCTLSyclDeviceRef *>malloc(
        max(len(devices), 1) * sizeof(DPCTLSyclDeviceRef)
    )
    if DRefs is NULL:
        raise MemoryError()
    for i in range(<size_t>len(devices)):
        DRefs[i] = (<SyclDevice>devices[i]).get_device_ref()
    DVRef = DPCTLDeviceVector_CreateFromArray(len(devices), DRefs)
    free(DRefs)
    if DVRef is NULL:
        raise MemoryError()
    return DVRef


cdef DPCTLKernelIdVectorRef _kernel_id_vector(object kernel_ids) except *:
    """ Returns a new kernel id vector, or NULL if ``kernel_ids`` is None."""
    cdef DPCTLSyclKernelIdRef *KIdRefs = NULL
    cdef DPCTLKernelIdVectorRef KIdVRef = NULL
    cdef size_t i
    if kernel_ids is None:
        return NULL
    if isinstance(kernel_ids, SyclKernelId):
        kernel_ids = (kernel_ids,)
    kernel_ids = tuple(kernel_ids)
    for kid in kernel_ids:
        if not isinstance(kid, SyclKernelId):
            raise TypeError(
                f"Expected a sequence of SyclKernelId objects, got {type(kid)}"
            )
    KIdRefs = <DPCTLSyclKernelIdRef *>malloc(
        max(len(kernel_ids), 1) * sizeof(DPCTLSyclKernelIdRef)
    )
    if KIdRefs is NULL:
        raise MemoryError()
    try:
        for i in range(<size_t>len(kernel_ids)):
            KIdRefs[i] = _kernel_id_ref(<SyclKernelId>kernel_ids[i])
    except BaseException:
        free(KIdRefs)
        raise
    KIdVRef = DPCTLKernelIdVector_CreateFromArray(len(kernel_ids), KIdRefs)
    free(KIdRefs)
    if KIdVRef is NULL:
        raise MemoryError()
    return KIdVRef


cdef DPCTLSyclKernelIdRef _kernel_id_ref(SyclKernelId kid) except NULL:
    cdef DPCTLSyclKernelIdRef KIdRef = kid.get_kernel_id_ref()
    if KIdRef is NULL:
        raise ValueError("The SyclKernelId object wraps no kernel id")
    return KIdRef


cdef tuple _devices_from_vector(DPCTLDeviceVectorRef DVRef):
    """ Returns a tuple of SyclDevice objects and deletes ``DVRef``."""
    cdef size_t i
    if DVRef is NULL:
        raise ValueError("Internal error: NULL device vector encountered")
    devices = []
    for i in range(DPCTLDeviceVector_Size(DVRef)):
        devices.append(SyclDevice._create(DPCTLDeviceVector_GetAt(DVRef, i)))
    DPCTLDeviceVector_Delete(DVRef)
    return tuple(devices)


cdef tuple _kernel_ids_from_vector(DPCTLKernelIdVectorRef KIdVRef):
    """ Returns a tuple of SyclKernelId objects and deletes ``KIdVRef``."""
    cdef size_t i
    if KIdVRef is NULL:
        raise ValueError("Internal error: NULL kernel id vector encountered")
    kernel_ids = []
    for i in range(DPCTLKernelIdVector_Size(KIdVRef)):
        kernel_ids.append(
            SyclKernelId._create(DPCTLKernelIdVector_GetAt(KIdVRef, i))
        )
    DPCTLKernelIdVector_Delete(KIdVRef)
    return tuple(kernel_ids)


cdef class SyclKernel:
    """
    """
    @staticmethod
    cdef SyclKernel _create(DPCTLSyclKernelRef kref, str name):
        cdef SyclKernel ret = SyclKernel.__new__(SyclKernel)
        ret._kernel_ref = kref
        ret._function_name = name
        return ret

    def __dealloc__(self):
        DPCTLKernel_Delete(self._kernel_ref)

    def get_function_name(self):
        """ Returns the name of the ``sycl::kernel`` function.
        """
        return self._function_name

    def get_num_args(self):
        """ Returns the number of arguments for this kernel function.

        For a kernel compiled from SYCL source, this is the number of
        arguments of the backend kernel, in which a ``sycl::local_accessor``
        parameter is four arguments.

        Raises:
            RuntimeError:
                If the number of arguments can not be queried.
        """
        cdef size_t n = DPCTLKernel_GetNumArgs(self._kernel_ref)
        if n == <size_t>-1:
            raise RuntimeError(
                "The number of arguments of kernel "
                f"'{self._function_name}' can not be queried."
            )
        return n

    cdef DPCTLSyclKernelRef get_kernel_ref(self):
        """ Returns the ``DPCTLSyclKernelRef`` pointer for this SyclKernel.
        """
        return self._kernel_ref

    def addressof_ref(self):
        """ Returns the address of the C API ``DPCTLSyclKernelRef`` pointer
        as a ``size_t``.

        Returns:
            The address of the ``DPCTLSyclKernelRef`` pointer used to create
            this :class:`dpctl.SyclKernel` object cast to a ``size_t``.
        """
        return int(<size_t>self._kernel_ref)

    @property
    def num_args(self):
        """ Property equivalent to method call `SyclKernel.get_num_args()`
        """
        return self.get_num_args()

    def get_work_group_size(self, SyclDevice device=None):
        """get_work_group_size(device=None)

        Returns the maximum number of work-items in a work-group that can
        be used to execute the kernel on the device.

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef size_t v
        if device is None:
            v = DPCTLKernel_GetWorkGroupSize(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetWorkGroupSizeForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def work_group_size(self):
        """ Property equivalent to method call
        `SyclKernel.get_work_group_size()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_work_group_size` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.work_group_size is deprecated, "
            "use get_work_group_size() instead",
            DeprecationWarning,
        )
        return self.get_work_group_size()

    def get_preferred_work_group_size_multiple(self, SyclDevice device=None):
        """get_preferred_work_group_size_multiple(device=None)

        Returns a value, of which work-group size is preferred to be
        a multiple, for executing the kernel on the device.

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef size_t v
        if device is None:
            v = DPCTLKernel_GetPreferredWorkGroupSizeMultiple(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetPreferredWorkGroupSizeMultipleForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def preferred_work_group_size_multiple(self):
        """ Property equivalent to method call
        `SyclKernel.get_preferred_work_group_size_multiple()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_preferred_work_group_size_multiple` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.preferred_work_group_size_multiple "
            "is deprecated, use get_preferred_work_group_size_multiple() "
            "instead",
            DeprecationWarning,
        )
        return self.get_preferred_work_group_size_multiple()

    def get_private_mem_size(self, SyclDevice device=None):
        """get_private_mem_size(device=None)

        Returns the minimum amount of private memory, in bytes, used by each
        work-item in the kernel on the device.

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef size_t v
        if device is None:
            v = DPCTLKernel_GetPrivateMemSize(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetPrivateMemSizeForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def private_mem_size(self):
        """ Property equivalent to method call
        `SyclKernel.get_private_mem_size()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_private_mem_size` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.private_mem_size is deprecated, "
            "use get_private_mem_size() instead",
            DeprecationWarning,
        )
        return self.get_private_mem_size()

    def get_max_num_sub_groups(self, SyclDevice device=None):
        """get_max_num_sub_groups(device=None)

        Returns the maximum number of sub-groups for this kernel on the
        device.

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef uint32_t v
        if device is None:
            v = DPCTLKernel_GetMaxNumSubGroups(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetMaxNumSubGroupsForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def max_num_sub_groups(self):
        """ Property equivalent to method call
        `SyclKernel.get_max_num_sub_groups()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_max_num_sub_groups` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.max_num_sub_groups is deprecated, "
            "use get_max_num_sub_groups() instead",
            DeprecationWarning,
        )
        return self.get_max_num_sub_groups()

    def get_max_sub_group_size(self, SyclDevice device=None):
        """get_max_sub_group_size(device=None)

        Returns the maximum sub-group size for this kernel on the device.

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef uint32_t v
        if device is None:
            v = DPCTLKernel_GetMaxSubGroupSize(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetMaxSubGroupSizeForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def max_sub_group_size(self):
        """ Property equivalent to method call
        `SyclKernel.get_max_sub_group_size()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_max_sub_group_size` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.max_sub_group_size is deprecated, "
            "use get_max_sub_group_size() instead",
            DeprecationWarning,
        )
        return self.get_max_sub_group_size()

    def get_compile_num_sub_groups(self, SyclDevice device=None):
        """get_compile_num_sub_groups(device=None)

        Returns the number of sub-groups specified by this kernel, or 0
        (if not specified).

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef uint32_t v
        if device is None:
            v = DPCTLKernel_GetCompileNumSubGroups(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetCompileNumSubGroupsForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def compile_num_sub_groups(self):
        """ Property equivalent to method call
        `SyclKernel.get_compile_num_sub_groups()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_compile_num_sub_groups` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.compile_num_sub_groups is deprecated, "
            "use get_compile_num_sub_groups() instead",
            DeprecationWarning,
        )
        return self.get_compile_num_sub_groups()

    def get_compile_sub_group_size(self, SyclDevice device=None):
        """get_compile_sub_group_size(device=None)

        Returns the required sub-group size specified by this kernel, or 0
        (if not specified).

        Args:
            device (dpctl.SyclDevice, optional):
                A device of the kernel bundle of the kernel. Default:
                ``None``, meaning the first device of the kernel bundle.

        Raises:
            ValueError:
                If ``device`` is not a device of the kernel bundle.
        """
        cdef uint32_t v
        if device is None:
            v = DPCTLKernel_GetCompileSubGroupSize(self._kernel_ref)
        else:
            _check_kernel_device(self, device)
            v = DPCTLKernel_GetCompileSubGroupSizeForDevice(
                self._kernel_ref, device.get_device_ref()
            )
        return v

    @property
    def compile_sub_group_size(self):
        """ Property equivalent to method call
        `SyclKernel.get_compile_sub_group_size()`.

        .. deprecated:: 0.24.0
           Use :meth:`.get_compile_sub_group_size` instead.
        """
        warnings.warn(
            "dpctl.compiler.SyclKernel.compile_sub_group_size is deprecated, "
            "use get_compile_sub_group_size() instead",
            DeprecationWarning,
        )
        return self.get_compile_sub_group_size()


cdef _check_kernel_device(SyclKernel krn, SyclDevice device):
    """ Raises ValueError if ``device`` is not a device of the kernel bundle
    of ``krn``.
    """
    cdef DPCTLDeviceVectorRef DVRef = DPCTLKernel_GetDevices(
        krn.get_kernel_ref()
    )
    cdef DPCTLSyclDeviceRef DRef = device.get_device_ref()
    cdef DPCTLSyclDeviceRef KDRef = NULL
    cdef size_t i
    cdef bint found = False
    if DVRef is NULL:
        raise ValueError("Internal error: NULL device vector encountered")
    for i in range(DPCTLDeviceVector_Size(DVRef)):
        KDRef = DPCTLDeviceVector_GetAt(DVRef, i)
        found = DPCTLDevice_AreEq(KDRef, DRef)
        DPCTLDevice_Delete(KDRef)
        if found:
            break
    DPCTLDeviceVector_Delete(DVRef)
    if not found:
        raise ValueError(
            f"Device '{_device_description(device)}' is not a device of the "
            "kernel bundle of the kernel"
        )


cdef str _device_description(SyclDevice device):
    """ Returns the filter string of a root device, or the name and backend
    of another device.
    """
    if device.parent_device is None:
        try:
            return device.filter_string
        except ValueError:
            pass
    return f"{device.name} ({device.backend.name})"


cdef api DPCTLSyclKernelRef SyclKernel_GetKernelRef(SyclKernel ker):
    """ C-API function to access opaque kernel reference from
    Python object of type :class:`dpctl.compiler.SyclKernel`.
    """
    return ker.get_kernel_ref()


cdef api SyclKernel SyclKernel_Make(DPCTLSyclKernelRef KRef, const char *name):
    """
    C-API function to create :class:`dpctl.compiler.SyclKernel`
    instance from opaque sycl kernel reference.
    """
    cdef DPCTLSyclKernelRef copied_KRef = DPCTLKernel_Copy(KRef)
    if (name is NULL):
        return SyclKernel._create(copied_KRef, "default_name")
    else:
        return SyclKernel._create(copied_KRef, name.decode("utf-8"))


cdef class SyclKernelId:
    """ Wraps a ``sycl::kernel_id``, which identifies a kernel defined by the
    application.

    Kernel ids are obtained from :func:`.get_kernel_ids` and
    :meth:`.SyclKernelBundle.get_kernel_ids`.
    """
    @staticmethod
    cdef SyclKernelId _create(DPCTLSyclKernelIdRef kid_ref):
        """ Takes ownership of ``kid_ref``."""
        cdef SyclKernelId ret = SyclKernelId.__new__(SyclKernelId)
        ret._kernel_id_ref = kid_ref
        return ret

    def __init__(self):
        raise TypeError(
            "SyclKernelId objects are obtained from get_kernel_ids() and "
            "SyclKernelBundle.get_kernel_ids()"
        )

    def __dealloc__(self):
        DPCTLKernelId_Delete(self._kernel_id_ref)

    cdef DPCTLSyclKernelIdRef get_kernel_id_ref(self):
        """ Returns the ``DPCTLSyclKernelIdRef`` pointer for this SyclKernelId.
        """
        return self._kernel_id_ref

    @property
    def name(self):
        """ Returns the name of the kernel as known to the SYCL runtime.
        """
        cdef const char *cname = DPCTLKernelId_GetName(self._kernel_id_ref)
        if cname is NULL:
            raise ValueError("Internal error: NULL kernel name encountered")
        try:
            return cname.decode("utf-8")
        finally:
            DPCTLCString_Delete(cname)

    def addressof_ref(self):
        """ Returns the address of the C API ``DPCTLSyclKernelIdRef`` pointer
        as a ``size_t``.
        """
        return int(<size_t>self._kernel_id_ref)

    def __eq__(self, other):
        if not isinstance(other, SyclKernelId):
            return NotImplemented
        return DPCTLKernelId_AreEq(
            self._kernel_id_ref, (<SyclKernelId>other)._kernel_id_ref
        )

    def __hash__(self):
        return DPCTLKernelId_Hash(self._kernel_id_ref)

    def __repr__(self):
        return f"<dpctl.compiler.SyclKernelId '{self.name}'>"


cdef class _SyclKernelBundleBase:
    """ Base class of :class:`.SyclInputKernelBundle`,
    :class:`.SyclObjectKernelBundle` and :class:`.SyclKernelBundle`, with the
    queries common to all kernel bundle states.
    """

    @property
    def state(self):
        """ Returns the state of the kernel bundle: ``"input"``,
        ``"object"`` or ``"executable"``.
        """
        return _state_to_str(_bundle_state(self))

    @property
    def backend(self):
        """ Returns the ``backend_type`` enum value of the kernel bundle.
        """
        cdef int st = _bundle_state(self)
        cdef _backend_type BTy
        if st == _KB_STATE_INPUT:
            BTy = DPCTLInputKernelBundle_GetBackend(_input_ref(self))
        elif st == _KB_STATE_OBJECT:
            BTy = DPCTLObjectKernelBundle_GetBackend(_object_ref(self))
        else:
            BTy = DPCTLKernelBundle_GetBackend(_executable_ref(self))
        return _backend_type_to_enum(BTy)

    @property
    def sycl_context(self):
        """ Returns the :class:`dpctl.SyclContext` of the kernel bundle.
        """
        cdef int st = _bundle_state(self)
        cdef DPCTLSyclContextRef CRef
        if st == _KB_STATE_INPUT:
            CRef = DPCTLInputKernelBundle_GetContext(_input_ref(self))
        elif st == _KB_STATE_OBJECT:
            CRef = DPCTLObjectKernelBundle_GetContext(_object_ref(self))
        else:
            CRef = DPCTLKernelBundle_GetContext(_executable_ref(self))
        if CRef is NULL:
            raise ValueError("Internal error: NULL context encountered")
        return SyclContext._create(CRef)

    def get_devices(self):
        """ Returns a tuple of the :class:`dpctl.SyclDevice` objects
        associated with the kernel bundle.
        """
        cdef int st = _bundle_state(self)
        cdef DPCTLDeviceVectorRef DVRef
        if st == _KB_STATE_INPUT:
            DVRef = DPCTLInputKernelBundle_GetDevices(_input_ref(self))
        elif st == _KB_STATE_OBJECT:
            DVRef = DPCTLObjectKernelBundle_GetDevices(_object_ref(self))
        else:
            DVRef = DPCTLKernelBundle_GetDevices(_executable_ref(self))
        return _devices_from_vector(DVRef)

    @property
    def is_empty(self):
        """ Returns True if the kernel bundle contains no device images.
        """
        cdef int st = _bundle_state(self)
        if st == _KB_STATE_INPUT:
            return DPCTLInputKernelBundle_IsEmpty(_input_ref(self))
        elif st == _KB_STATE_OBJECT:
            return DPCTLObjectKernelBundle_IsEmpty(_object_ref(self))
        return DPCTLKernelBundle_IsEmpty(_executable_ref(self))

    def get_kernel_ids(self):
        """ Returns a tuple of :class:`.SyclKernelId` objects for the kernels
        in the kernel bundle.

        Kernel bundles created with the backend interoperability layer, e.g.
        from OpenCL source or SPIR-V, report no kernel ids.
        """
        cdef int st = _bundle_state(self)
        cdef DPCTLKernelIdVectorRef KIdVRef
        if st == _KB_STATE_INPUT:
            KIdVRef = DPCTLInputKernelBundle_GetKernelIds(_input_ref(self))
        elif st == _KB_STATE_OBJECT:
            KIdVRef = DPCTLObjectKernelBundle_GetKernelIds(_object_ref(self))
        else:
            KIdVRef = DPCTLKernelBundle_GetKernelIds(_executable_ref(self))
        return _kernel_ids_from_vector(KIdVRef)

    def has_kernel(self, SyclKernelId kernel_id not None,
                   SyclDevice device=None):
        """has_kernel(kernel_id, device=None)

        Returns True if the kernel bundle contains the kernel, compatible with
        ``device`` if one is given.

        Args:
            kernel_id (dpctl.compiler.SyclKernelId):
                Id of the kernel.
            device (dpctl.SyclDevice, optional):
                Device the kernel must be compatible with. Default: ``None``.

        Returns:
            bool:
                Whether the kernel bundle contains the kernel.
        """
        cdef int st = _bundle_state(self)
        cdef DPCTLSyclKernelIdRef KIdRef = _kernel_id_ref(kernel_id)
        cdef DPCTLSyclDeviceRef DRef = NULL
        if device is not None:
            DRef = device.get_device_ref()
        if st == _KB_STATE_INPUT:
            return DPCTLInputKernelBundle_HasKernelId(
                _input_ref(self), KIdRef, DRef
            )
        elif st == _KB_STATE_OBJECT:
            return DPCTLObjectKernelBundle_HasKernelId(
                _object_ref(self), KIdRef, DRef
            )
        return DPCTLKernelBundle_HasKernelId(
            _executable_ref(self), KIdRef, DRef
        )

    @property
    def contains_specialization_constants(self):
        """ Returns True if any device image of the kernel bundle uses
        SYCL specialization constants.
        """
        cdef int st = _bundle_state(self)
        if st == _KB_STATE_INPUT:
            return DPCTLInputKernelBundle_ContainsSpecializationConstants(
                _input_ref(self)
            )
        elif st == _KB_STATE_OBJECT:
            return DPCTLObjectKernelBundle_ContainsSpecializationConstants(
                _object_ref(self)
            )
        return DPCTLKernelBundle_ContainsSpecializationConstants(
            _executable_ref(self)
        )

    @property
    def native_specialization_constant(self):
        """ Returns True if all SYCL specialization constants of the kernel
        bundle are native to the backend.
        """
        cdef int st = _bundle_state(self)
        if st == _KB_STATE_INPUT:
            return DPCTLInputKernelBundle_NativeSpecializationConstant(
                _input_ref(self)
            )
        elif st == _KB_STATE_OBJECT:
            return DPCTLObjectKernelBundle_NativeSpecializationConstant(
                _object_ref(self)
            )
        return DPCTLKernelBundle_NativeSpecializationConstant(
            _executable_ref(self)
        )

    def get_device_images(self):
        """ Returns a tuple of the :class:`.SyclDeviceImage` objects of the
        kernel bundle.
        """
        cdef size_t n = _num_device_images(self)
        cdef size_t i
        cdef SyclDeviceImage img
        images = []
        for i in range(n):
            img = SyclDeviceImage.__new__(SyclDeviceImage)
            img._kernel_bundle = self
            img._index = i
            images.append(img)
        return tuple(images)


cdef int _bundle_state(_SyclKernelBundleBase kb) except -1:
    if isinstance(kb, SyclInputKernelBundle):
        return _KB_STATE_INPUT
    elif isinstance(kb, SyclObjectKernelBundle):
        return _KB_STATE_OBJECT
    elif isinstance(kb, SyclKernelBundle):
        return _KB_STATE_EXECUTABLE
    raise TypeError(f"Unexpected kernel bundle type {type(kb)}")


cdef _raise_no_ref(_SyclKernelBundleBase kb):
    raise ValueError(
        f"The {type(kb).__name__} object wraps no kernel bundle"
    )


cdef DPCTLSyclInputKernelBundleRef _input_ref(
    _SyclKernelBundleBase kb
) except NULL:
    cdef DPCTLSyclInputKernelBundleRef KBRef = (
        (<SyclInputKernelBundle>kb)._kernel_bundle_ref
    )
    if KBRef is NULL:
        _raise_no_ref(kb)
    return KBRef


cdef DPCTLSyclObjectKernelBundleRef _object_ref(
    _SyclKernelBundleBase kb
) except NULL:
    cdef DPCTLSyclObjectKernelBundleRef KBRef = (
        (<SyclObjectKernelBundle>kb)._kernel_bundle_ref
    )
    if KBRef is NULL:
        _raise_no_ref(kb)
    return KBRef


cdef DPCTLSyclKernelBundleRef _executable_ref(
    _SyclKernelBundleBase kb
) except NULL:
    cdef DPCTLSyclKernelBundleRef KBRef = (
        (<SyclKernelBundle>kb)._kernel_bundle_ref
    )
    if KBRef is NULL:
        _raise_no_ref(kb)
    return KBRef


cdef size_t _num_device_images(_SyclKernelBundleBase kb) except? 0:
    cdef int st = _bundle_state(kb)
    if st == _KB_STATE_INPUT:
        return DPCTLInputKernelBundle_GetNumDeviceImages(_input_ref(kb))
    elif st == _KB_STATE_OBJECT:
        return DPCTLObjectKernelBundle_GetNumDeviceImages(_object_ref(kb))
    return DPCTLKernelBundle_GetNumDeviceImages(_executable_ref(kb))


cdef bint _device_image_has_kernel(
    _SyclKernelBundleBase kb,
    size_t index,
    SyclKernelId kernel_id,
    SyclDevice device,
) except -1:
    cdef int st = _bundle_state(kb)
    cdef DPCTLSyclKernelIdRef KIdRef = _kernel_id_ref(kernel_id)
    cdef DPCTLSyclDeviceRef DRef = NULL
    if device is not None:
        DRef = device.get_device_ref()
    if st == _KB_STATE_INPUT:
        return DPCTLInputKernelBundle_DeviceImageHasKernel(
            _input_ref(kb), index, KIdRef, DRef
        )
    elif st == _KB_STATE_OBJECT:
        return DPCTLObjectKernelBundle_DeviceImageHasKernel(
            _object_ref(kb), index, KIdRef, DRef
        )
    return DPCTLKernelBundle_DeviceImageHasKernel(
        _executable_ref(kb), index, KIdRef, DRef
    )


cdef class SyclInputKernelBundle(_SyclKernelBundleBase):
    """ Wraps a ``sycl::kernel_bundle<sycl::bundle_state::input>`` object.

    Obtained from :func:`.get_kernel_bundle` with ``state="input"`` and
    :func:`.join`, and converted with :func:`.compile` and :func:`.build`.
    """

    @staticmethod
    cdef SyclInputKernelBundle _create(DPCTLSyclInputKernelBundleRef KBRef):
        cdef SyclInputKernelBundle ret = SyclInputKernelBundle.__new__(
            SyclInputKernelBundle
        )
        ret._kernel_bundle_ref = KBRef
        return ret

    def __dealloc__(self):
        DPCTLInputKernelBundle_Delete(self._kernel_bundle_ref)

    cdef DPCTLSyclInputKernelBundleRef get_kernel_bundle_ref(self):
        """ Returns the ``DPCTLSyclInputKernelBundleRef`` pointer for this
        kernel bundle.
        """
        return self._kernel_bundle_ref

    def addressof_ref(self):
        """ Returns the address of the C API ``DPCTLSyclInputKernelBundleRef``
        pointer as a ``size_t``.
        """
        return int(<size_t>self._kernel_bundle_ref)


cdef class SyclObjectKernelBundle(_SyclKernelBundleBase):
    """ Wraps a ``sycl::kernel_bundle<sycl::bundle_state::object>`` object.

    Obtained from :func:`.get_kernel_bundle` with ``state="object"``,
    :func:`.compile` and :func:`.join`, and converted with :func:`.link`.
    """

    @staticmethod
    cdef SyclObjectKernelBundle _create(DPCTLSyclObjectKernelBundleRef KBRef):
        cdef SyclObjectKernelBundle ret = SyclObjectKernelBundle.__new__(
            SyclObjectKernelBundle
        )
        ret._kernel_bundle_ref = KBRef
        return ret

    def __dealloc__(self):
        DPCTLObjectKernelBundle_Delete(self._kernel_bundle_ref)

    cdef DPCTLSyclObjectKernelBundleRef get_kernel_bundle_ref(self):
        """ Returns the ``DPCTLSyclObjectKernelBundleRef`` pointer for this
        kernel bundle.
        """
        return self._kernel_bundle_ref

    def addressof_ref(self):
        """ Returns the address of the C API ``DPCTLSyclObjectKernelBundleRef``
        pointer as a ``size_t``.
        """
        return int(<size_t>self._kernel_bundle_ref)


cdef class SyclKernelBundle(_SyclKernelBundleBase):
    """ Wraps a ``sycl::kernel_bundle<sycl::bundle_state::executable>``
    object.

    SyclKernelBundle exposes the C API from
    ``dpctl_sycl_kernel_bundle_interface.h``. A SyclKernelBundle can be
    created from an OpenCL C source string
    (:func:`.create_kernel_bundle_from_source`), a SPIR-V binary file
    (:func:`.create_kernel_bundle_from_spirv`), or a SYCL source string
    (:func:`.create_kernel_bundle_from_sycl_source`), using the SYCL
    interoperability layer of the OpenCL and Level-Zero backends.

    A SyclKernelBundle can also be created from the kernels compiled into the
    application with :func:`.get_kernel_bundle`, and obtained with
    :func:`.link`, :func:`.build` and :func:`.join`.

    Creation from SYCL source uses the DPC++ ``kernel_compiler`` extension,
    which requires both a compiler and a device that support it. Use
    :func:`.is_sycl_source_compilation_available` to check for compiler
    support.
    """

    @staticmethod
    cdef SyclKernelBundle _create(DPCTLSyclKernelBundleRef KBRef,
                                  bint is_sycl_source):
        cdef SyclKernelBundle ret = SyclKernelBundle.__new__(SyclKernelBundle)
        ret._kernel_bundle_ref = KBRef
        ret._is_sycl_source = is_sycl_source
        return ret

    def __dealloc__(self):
        DPCTLKernelBundle_Delete(self._kernel_bundle_ref)

    cdef DPCTLSyclKernelBundleRef get_kernel_bundle_ref(self):
        """ Returns the ``DPCTLSyclKernelBundleRef`` pointer for this
        kernel bundle.
        """
        return self._kernel_bundle_ref

    def get_kernel(self, SyclKernelId kernel_id not None):
        """get_kernel(kernel_id)

        Returns the kernel with the given id.

        Args:
            kernel_id (dpctl.compiler.SyclKernelId):
                Id of the kernel.

        Returns:
            dpctl.compiler.SyclKernel:
                The kernel object.

        Raises:
            ValueError:
                If the kernel bundle does not contain the kernel.
        """
        cdef DPCTLSyclKernelRef KRef = DPCTLKernelBundle_GetKernelById(
            _executable_ref(self), _kernel_id_ref(kernel_id)
        )
        if KRef is NULL:
            raise ValueError(
                f"Kernel '{kernel_id.name}' could not be obtained from the "
                "kernel bundle."
            )
        return SyclKernel._create(KRef, kernel_id.name)

    cpdef SyclKernel get_sycl_kernel(self, str kernel_name):
        """get_sycl_kernel(kernel_name)

        Returns the kernel with the given name defined in this kernel bundle.

        Args:
            kernel_name (str):
                Name of the kernel, as it appears in the kernel bundle. For a
                bundle created from a SPIR-V binary this is the name of the
                entry point, which for a kernel written in SYCL is the mangled
                name of its kernel class, e.g.
                ``'_ZTS20BasicSpecConstKernel'``.

        Returns:
            dpctl.compiler.SyclKernel:
                The kernel object.

        Raises:
            ValueError:
                If the kernel could not be created for any reason, e.g. on
                Level Zero for a kernel bundle with more than one device
                image, such as one made by :func:`.join`, whose kernels are
                obtained with :meth:`get_kernel` instead.
        """
        cdef bytes name = kernel_name.encode("utf8")
        cdef DPCTLSyclKernelBundleRef KBRef = _executable_ref(self)
        cdef DPCTLSyclKernelRef KRef = NULL

        # Level Zero creates an interoperability kernel only from a kernel
        # bundle with a single device image
        if (
            not self._is_sycl_source
            and DPCTLKernelBundle_GetBackend(KBRef) == _backend_type._LEVEL_ZERO
            and DPCTLKernelBundle_GetNumDeviceImages(KBRef) > 1
        ):
            raise ValueError(
                f"Kernel '{kernel_name}' can not be created by name from a "
                "Level Zero kernel bundle with more than one device image"
            )
        if self._is_sycl_source:
            KRef = DPCTLKernelBundle_GetSyclKernel(KBRef, name)
        else:
            KRef = DPCTLKernelBundle_GetKernel(KBRef, name)
        if KRef is NULL:
            # returning a SyclKernel with a NULL reference would defer the
            # failure to the submission of the kernel
            raise ValueError(
                f"Kernel '{kernel_name}' could not be created from the kernel "
                "bundle. The kernel bundle may not define a kernel with that "
                "name, or the module it was built from may require device "
                "libraries that were not linked into it."
            )
        return SyclKernel._create(KRef, kernel_name)

    def has_sycl_kernel(self, str kernel_name):
        name = kernel_name.encode("utf8")
        if self._is_sycl_source:
            return DPCTLKernelBundle_HasSyclKernel(
                self._kernel_bundle_ref, name
            )
        return DPCTLKernelBundle_HasKernel(self._kernel_bundle_ref, name)

    def addressof_ref(self):
        """Returns the address of the C API DPCTLSyclKernelBundleRef pointer
        as a long.

        Returns:
            The address of the ``DPCTLSyclKernelBundleRef`` pointer used to
            create this :class:`dpctl.SyclKernelBundle` object cast to a
            ``size_t``.
        """
        return int(<size_t>self._kernel_bundle_ref)


cdef class SyclDeviceImage:
    """ A device image of a kernel bundle, obtained from
    :meth:`.SyclKernelBundle.get_device_images`, or passed to the ``selector``
    of :func:`.get_kernel_bundle`, in which case it is valid only during the
    call of the selector.
    """
    def __init__(self):
        raise TypeError(
            "SyclDeviceImage objects are obtained from "
            "SyclKernelBundle.get_device_images()"
        )

    @property
    def state(self):
        """ Returns the state of the kernel bundle the device image belongs
        to.
        """
        if self._kernel_bundle is not None:
            return self._kernel_bundle.state
        return _state_to_str(self._state)

    def has_kernel(self, SyclKernelId kernel_id not None,
                   SyclDevice device=None):
        """has_kernel(kernel_id, device=None)

        Returns True if the device image contains the kernel, compatible with
        ``device`` if one is given.

        Args:
            kernel_id (dpctl.compiler.SyclKernelId):
                Id of the kernel.
            device (dpctl.SyclDevice, optional):
                Device the kernel must be compatible with. Default: ``None``.

        Returns:
            bool:
                Whether the device image contains the kernel.
        """
        cdef DPCTLSyclDeviceRef DRef = NULL
        if self._kernel_bundle is not None:
            return _device_image_has_kernel(
                self._kernel_bundle, self._index, kernel_id, device
            )
        if self._image_ref is NULL:
            raise ValueError(
                "A device image passed to a selector is valid only during "
                "the call of the selector"
            )
        if device is not None:
            DRef = device.get_device_ref()
        return DPCTLDeviceImage_HasKernel(
            self._image_ref, _kernel_id_ref(kernel_id), DRef
        )


cdef api DPCTLSyclKernelBundleRef SyclKernelBundle_GetKernelBundleRef(
    SyclKernelBundle kb
):
    """ C-API function to access opaque kernel bundle reference from
    Python object of type :class:`dpctl.compiler.SyclKernelBundle`.
    """
    return kb.get_kernel_bundle_ref()


cdef api SyclKernelBundle SyclKernelBundle_Make(DPCTLSyclKernelBundleRef KBRef):
    """
    C-API function to create :class:`dpctl.compiler.SyclKernelBundle`
    instance from opaque ``sycl::kernel_bundle<sycl::bundle_state::executable>``
    reference.
    """
    cdef DPCTLSyclKernelBundleRef copied_KBRef = DPCTLKernelBundle_Copy(KBRef)
    return SyclKernelBundle._create(copied_KBRef, False)


cdef api DPCTLSyclInputKernelBundleRef SyclInputKernelBundle_GetKernelBundleRef(
    SyclInputKernelBundle kb
):
    """ C-API function to access opaque kernel bundle reference from
    Python object of type :class:`dpctl.compiler.SyclInputKernelBundle`.
    """
    return kb.get_kernel_bundle_ref()


cdef api SyclInputKernelBundle SyclInputKernelBundle_Make(
    DPCTLSyclInputKernelBundleRef KBRef
):
    """
    C-API function to create :class:`dpctl.compiler.SyclInputKernelBundle`
    instance from opaque ``sycl::kernel_bundle<sycl::bundle_state::input>``
    reference.
    """
    cdef DPCTLSyclInputKernelBundleRef copied_KBRef = (
        DPCTLInputKernelBundle_Copy(KBRef)
    )
    return SyclInputKernelBundle._create(copied_KBRef)


cdef api DPCTLSyclObjectKernelBundleRef \
        SyclObjectKernelBundle_GetKernelBundleRef(SyclObjectKernelBundle kb):
    """ C-API function to access opaque kernel bundle reference from
    Python object of type :class:`dpctl.compiler.SyclObjectKernelBundle`.
    """
    return kb.get_kernel_bundle_ref()


cdef api SyclObjectKernelBundle SyclObjectKernelBundle_Make(
    DPCTLSyclObjectKernelBundleRef KBRef
):
    """
    C-API function to create :class:`dpctl.compiler.SyclObjectKernelBundle`
    instance from opaque ``sycl::kernel_bundle<sycl::bundle_state::object>``
    reference.
    """
    cdef DPCTLSyclObjectKernelBundleRef copied_KBRef = (
        DPCTLObjectKernelBundle_Copy(KBRef)
    )
    return SyclObjectKernelBundle._create(copied_KBRef)


cdef api DPCTLSyclKernelIdRef SyclKernelId_GetKernelIdRef(SyclKernelId kid):
    """ C-API function to access opaque kernel id reference from
    Python object of type :class:`dpctl.compiler.SyclKernelId`.
    """
    return kid.get_kernel_id_ref()


cdef api SyclKernelId SyclKernelId_Make(DPCTLSyclKernelIdRef KIdRef):
    """
    C-API function to create :class:`dpctl.compiler.SyclKernelId`
    instance from opaque ``sycl::kernel_id`` reference.
    """
    return SyclKernelId._create(DPCTLKernelId_Copy(KIdRef))


cdef class SpecializationConstant:
    """
    SpecializationConstant(spec_id, *args)

    Python class representing SYCL specialization constants that can be used
    when creating a :class:`dpctl.compiler.SyclKernelBundle` from SPIR-V.

    There are multiple ways to create a :class:`.SpecializationConstant`:

    - ``SpecializationConstant(spec_id, obj)``
      If the constructor is invoked with a single variadic argument, the
      argument is expected to be a NumPy scalar, or to either expose the
      Python buffer protocol or be coercible to a NumPy array. If the argument
      is coercible to a NumPy array or is one, its data type must be one whose
      values are plain bytes, e.g. bool, integral, floating point, structured,
      or ``ml_dtypes.bfloat16``. The specialization constant will be
      constructed from the data in the buffer

    - ``SpecializationConstant(spec_id, dtype, obj)``
      If the constructor is invoked with two variadic arguments, and the first
      argument is not an integer, it is interpreted as a data type, anything
      accepted by :class:`numpy.dtype`, and the second argument will be coerced
      to a NumPy array with that data type. The same restrictions on the data
      type apply.

    - ``SpecializationConstant(spec_id, nbytes, raw_ptr)``
      If the constructor is invoked with two variadic arguments where both are
      integers, the first argument is interpreted as the number of bytes and
      the second argument is interpreted as a pointer to the data.

    Note that DPC++ splits a specialization constant of a composite type into
    one specialization constant per scalar member, each with its own
    specialization ID. ``sycl::ext::oneapi::bfloat16`` is such a type, with a
    single 16-bit member.

    Note that construction of the :class:`.SpecializationConstant` copies the
    input, so modifications made after construction of the
    :class:`.SpecializationConstant` will not be reflected in the
    :class:`.SyclKernelBundle`.

    Args:
        spec_id (int):
            The SPIR-V specialization ID.
        args:
            Variadic argument, see class documentation.

    Raises:
        TypeError: In case of incorrect arguments given to constructor,
                   failure to coerce to a buffer, or unsupported data type when
                   coercing to a buffer.
        ValueError: If the provided object fails to construct a buffer.
    """

    cdef _spec_const _spec_const

    def __cinit__(self, spec_id, *args):
        cdef int ret_code = 0
        cdef object target_obj = None
        cdef object target_dtype = None
        cdef Py_buffer _local_buffer
        cdef void *copied_data

        if not isinstance(spec_id, numbers.Integral):
            raise TypeError(
                "Specialization constant ID must be of type `int`, got "
                f"{type(spec_id)}"
            )

        if len(args) == 0 or len(args) > 2:
            raise TypeError(
                "Constructor takes 2 or 3 arguments, got "
                f"{len(args) + 1}."
            )

        if spec_id < 0 or spec_id > UINT32_MAX:
            raise ValueError(
                "Specialization constant ID must fit in a 32-bit unsigned "
                f"integer (0 <= id <= {UINT32_MAX}), got {spec_id}"
            )
        self._spec_const.id = <uint32_t>spec_id

        if len(args) == 2:
            if (
                isinstance(args[0], numbers.Integral) and
                isinstance(args[1], numbers.Integral)
            ):
                if args[0] <= 0:
                    raise ValueError(
                        "Size must be a positive integer when constructing "
                        f"from a pointer and size, got {args[0]}"
                    )
                target_obj = PyBytes_FromStringAndSize(
                    <const char *><size_t>args[1], <Py_ssize_t>args[0]
                )
            else:
                try:
                    target_dtype = as_dtype(args[0])
                except ValueError as e:
                    raise TypeError(f"Invalid arguments: {e}") from None
                target_obj = np.ascontiguousarray(args[1], dtype=target_dtype)

        elif len(args) == 1:
            target_obj = args[0]
            if isinstance(target_obj, np.generic) or (
                not PyObject_CheckBuffer(target_obj)
            ):
                # attempt to coerce to a numpy array
                target_obj = np.ascontiguousarray(target_obj)

        if isinstance(target_obj, np.ndarray):
            target_dtype = target_obj.dtype
            if not is_supported_dtype(target_dtype):
                raise TypeError(
                    "Coercion of input to buffer resulted in an unsupported "
                    f"data type '{target_dtype}'. When coercing objects, "
                    "`SpecializationConstant` expects the data to coerce to a "
                    "data type whose values are plain bytes. To pass "
                    "arbitrary data, use a `memoryview` or `bytes` object, or "
                    "pass the pointer and size directly."
                )
            # not every NumPy data type supports the buffer protocol
            target_obj = target_obj.tobytes()

        ret_code = PyObject_GetBuffer(
            target_obj, &(_local_buffer), PyBUF_SIMPLE | PyBUF_ANY_CONTIGUOUS
        )
        if ret_code != 0:
            raise ValueError(
                "Failed to get buffer view for the provided object."
            )

        if _local_buffer.len <= 0:
            PyBuffer_Release(&(_local_buffer))
            raise ValueError(
                "Specialization constant value must not be zero-sized."
            )

        self._spec_const.size = <size_t>_local_buffer.len
        copied_data = malloc(self._spec_const.size)

        if copied_data == NULL:
            PyBuffer_Release(&(_local_buffer))
            raise MemoryError(
                "Failed to allocate memory for specialization constant data."
            )

        memcpy(copied_data, _local_buffer.buf, self._spec_const.size)
        self._spec_const.value = copied_data

        PyBuffer_Release(&(_local_buffer))

    def __dealloc__(self):
        if self._spec_const.value != NULL:
            free(<void*>self._spec_const.value)

    def __repr__(self):
        return f"SpecializationConstant({self._spec_const.id})"

    def __eq__(self, other):
        if not isinstance(other, SpecializationConstant):
            return NotImplemented
        cdef SpecializationConstant _other = <SpecializationConstant>other
        if (
            self._spec_const.id != _other._spec_const.id or
            self._spec_const.size != _other._spec_const.size
        ):
            return False
        if self._spec_const.value == _other._spec_const.value:
            return True
        return memcmp(
            self._spec_const.value,
            _other._spec_const.value,
            self._spec_const.size
        ) == 0

    def __hash__(self):
        cdef bytes value_bytes
        if self._spec_const.value != NULL:
            value_bytes = (<char *>self._spec_const.value)[
                :self._spec_const.size
            ]
        else:
            value_bytes = b""
        return hash((self._spec_const.id, value_bytes))

    @property
    def id(self):
        """Returns the specialization ID for this specialization constant."""
        return self._spec_const.id

    @property
    def size(self):
        """
        Returns the size in bytes of the data for this specialization constant.
        """
        return self._spec_const.size

    cdef size_t addressof(self):
        """
        Returns the address of the _spec_const for this
        :class:`.SpecializationConstant` cast to ``size_t``.
        """
        return <size_t>&(self._spec_const)

    def addressof_ref(self):
        """Returns the address of the ``_spec_const`` struct for this
        :class:`.SpecializationConstant` cast to ``size_t``.

        Returns:
            The address of the internal ``_spec_const`` struct used by
            this :class:`.SpecializationConstant` object cast to a
            ``size_t``.
        """
        return self.addressof()


cdef str _build_log_message(DPCTLKernelBuildLogRef BuildLog):
    cdef str log = str(DPCTLKernelBuildLog_Get(BuildLog), "utf-8")
    return log if log else "Could not create the kernel bundle"


cpdef create_kernel_bundle_from_source(SyclQueue q, str src, str copts=""):
    """
        Creates a Sycl interoperability kernel bundle from an OpenCL source
        string.

        We use the ``DPCTLKernelBundle_CreateFromOCLSource()`` C API function
        to create a ``sycl::kernel_bundle<sycl::bundle_state::executable>``
        from an OpenCL source program that can contain multiple kernels.
        Note: This function is currently only supported for the OpenCL backend.

        Parameters:
            q (:class:`dpctl.SyclQueue`)
                The :class:`dpctl.SyclQueue` for which the
                :class:`.SyclKernelBundle` is going to be built.
            src (str)
                Source string for an OpenCL program.
            copts (str, optional)
                Optional compilation flags that will be used
                when compiling the kernel bundle. Default: ``""``.

        Returns:
            kernel_bundle (:class:`.SyclKernelBundle`)
                A :class:`.SyclKernelBundle` object wrapping the
                ``sycl::kernel_bundle<sycl::bundle_state::executable>``
                returned by the C API.

        Raises:
            SyclKernelBundleCompilationError
                If a SYCL kernel bundle could not be created. The exception
                message contains the build log, if the source could not be
                built.
    """

    cdef DPCTLSyclKernelBundleRef KBref
    cdef bytes bSrc = src.encode("utf8")
    cdef bytes bCOpts = copts.encode("utf8")
    cdef const char *Src = <const char*>bSrc
    cdef const char *COpts = <const char*>bCOpts
    cdef DPCTLSyclContextRef CRef = q.get_sycl_context().get_context_ref()
    cdef DPCTLSyclDeviceRef DRef = q.get_sycl_device().get_device_ref()
    cdef DPCTLKernelBuildLogRef BuildLog = DPCTLKernelBuildLog_Create()
    try:
        KBref = DPCTLKernelBundle_CreateFromOCLSourceWithBuildLog(
            CRef, DRef, Src, COpts, BuildLog
        )
        if KBref is NULL:
            raise SyclKernelBundleCompilationError(
                _build_log_message(BuildLog)
            )
    finally:
        DPCTLKernelBuildLog_Delete(BuildLog)

    return SyclKernelBundle._create(KBref, False)


cpdef create_kernel_bundle_from_spirv(
    SyclQueue q,
    const unsigned char[::1] IL,
    str copts="",
    list specializations=None,
):
    """
        Creates a Sycl interoperability kernel bundle from an SPIR-V binary.

        We use the :c:func:`DPCTLKernelBundle_CreateFromOCLSpirv` C API function
        to create a ``sycl::kernel_bundle<sycl::bundle_state::executable>``
        object from an compiled SPIR-V binary file.

        Parameters:
            q (:class:`dpctl.SyclQueue`)
                The :class:`dpctl.SyclQueue` for which the
                :class:`.SyclKernelBundle` is going to be built.
            IL (bytes)
                SPIR-V binary IL file for an OpenCL program.
            copts (str, optional)
                Optional compilation flags that will be used
                when compiling the kernel bundle. Default: ``""``.
            specializations (list, optional)
                A list of :class:`.SpecializationConstant` objects to be used
                when creating the kernel bundle. Default: ``None``.
        Returns:
            kernel_bundle (:class:`.SyclKernelBundle`)
                A :class:`.SyclKernelBundle` object wrapping the
                ``sycl::kernel_bundle<sycl::bundle_state::executable>``
                returned by the C API.

        Raises:
            SyclKernelBundleCompilationError
                If a SYCL kernel bundle could not be created. The exception
                message contains the build log, if the SPIR-V binary could
                not be built.
    """

    cdef DPCTLSyclKernelBundleRef KBref
    cdef const unsigned char *dIL = &IL[0]
    cdef DPCTLSyclContextRef CRef = q.get_sycl_context().get_context_ref()
    cdef DPCTLSyclDeviceRef DRef = q.get_sycl_device().get_device_ref()
    cdef size_t length = IL.shape[0]
    cdef bytes bCOpts = copts.encode("utf8")
    cdef const char *COpts = <const char*>bCOpts
    cdef size_t num_spconsts
    cdef _spec_const *spconsts
    cdef SpecializationConstant spconst
    cdef DPCTLKernelBuildLogRef BuildLog = NULL

    if specializations is not None and len(specializations) > 0:
        num_spconsts = len(specializations)
        spconsts = <_spec_const *>(
            malloc(num_spconsts * sizeof(_spec_const))
        )
        if spconsts == NULL:
            raise MemoryError(
                "Failed to allocate memory for specialization constants."
            )
        for i, _spconst in enumerate(specializations):
            if not isinstance(_spconst, SpecializationConstant):
                free(spconsts)
                raise TypeError(
                    "All items in specializations must be of type "
                    f"`SpecializationConstant`, got {type(_spconst)}"
                )
            spconst = <SpecializationConstant>_spconst
            spconsts[i] = spconst._spec_const
    else:
        num_spconsts = 0
        spconsts = NULL
    try:
        BuildLog = DPCTLKernelBuildLog_Create()
        KBref = DPCTLKernelBundle_CreateFromSpirvWithBuildLog(
            CRef,
            DRef,
            <const void*>dIL,
            length, COpts,
            num_spconsts,
            spconsts,
            BuildLog,
        )
        if KBref is NULL:
            raise SyclKernelBundleCompilationError(
                _build_log_message(BuildLog)
            )
    finally:
        DPCTLKernelBuildLog_Delete(BuildLog)
        if spconsts != NULL:
            free(spconsts)

    return SyclKernelBundle._create(KBref, False)


cpdef create_kernel_bundle_from_sycl_source(SyclQueue q,
                                            unicode source,
                                            list headers=None,
                                            list registered_names=None,
                                            list copts=None):
    """
        Creates an executable SYCL kernel_bundle from SYCL source code.

        This uses the DPC++ ``kernel_compiler`` extension to create a
        ``sycl::kernel_bundle<sycl::bundle_state::executable>`` object from
        SYCL source code.

        Parameters:
            q (:class:`dpctl.SyclQueue`)
                The :class:`dpctl.SyclQueue` for which the
                :class:`.SyclKernelBundle` is going to be built.
            source (unicode)
                SYCL source code string.
            headers (list, optional)
                Optional list of virtual headers, where each entry in the list
                needs to be a tuple of header name and header content. See the
                documentation of the ``include_files`` property in the DPC++
                ``kernel_compiler`` extension for more information.
                Default: ``None``
            registered_names (list, optional)
                Optional list of kernel names to register. See the
                documentation of the ``registered_names`` property in the DPC++
                ``kernel_compiler`` extension for more information.
                Default: ``None``
            copts (list, optional)
                Optional list of compilation flags that will be used
                when compiling the program.
                Default: ``None``

        Returns:
            kernel_bundle (:class:`.SyclKernelBundle`)
                A :class:`.SyclKernelBundle` object wrapping the
                ``sycl::kernel_bundle<sycl::bundle_state::executable>``
                returned by the C API.

        Raises:
            SyclKernelBundleCompilationError
                If a SYCL kernel bundle could not be created. The exception
                message contains the build log for more details.
    """
    cdef DPCTLSyclKernelBundleRef KBref = NULL
    cdef DPCTLSyclContextRef CRef = q.get_sycl_context().get_context_ref()
    cdef DPCTLSyclDeviceRef DRef = q.get_sycl_device().get_device_ref()
    cdef bytes bSrc = source.encode("utf8")
    cdef const char *Src = <const char*>bSrc
    # initialized to NULL so that the `finally` clause below can release
    # whichever of these were created before an exception was raised
    cdef DPCTLBuildOptionListRef BuildOpts = NULL
    cdef DPCTLKernelNameListRef KernelNames = NULL
    cdef DPCTLVirtualHeaderListRef VirtualHeaders = NULL
    cdef DPCTLKernelBuildLogRef BuildLog = NULL
    cdef bytes bOpt
    cdef const char* sOpt
    cdef bytes bName
    cdef const char* sName
    cdef bytes bContent
    cdef const char* sContent
    cdef const char* buildLogContent

    if headers is None:
        headers = []
    if registered_names is None:
        registered_names = []
    if copts is None:
        copts = []

    try:
        BuildOpts = DPCTLBuildOptionList_Create()
        KernelNames = DPCTLKernelNameList_Create()
        VirtualHeaders = DPCTLVirtualHeaderList_Create()
        BuildLog = DPCTLKernelBuildLog_Create()

        for opt in copts:
            if not isinstance(opt, unicode):
                raise TypeError(
                    "Every element of `copts` must be a string, got "
                    f"{type(opt)}"
                )
            bOpt = opt.encode("utf8")
            sOpt = <const char*>bOpt
            DPCTLBuildOptionList_Append(BuildOpts, sOpt)

        for name in registered_names:
            if not isinstance(name, unicode):
                raise TypeError(
                    "Every element of `registered_names` must be a string, "
                    f"got {type(name)}"
                )
            bName = name.encode("utf8")
            sName = <const char*>bName
            DPCTLKernelNameList_Append(KernelNames, sName)

        for header in headers:
            if not isinstance(header, tuple) or len(header) != 2:
                raise TypeError(
                    "Every element of `headers` must be a 2-tuple of header "
                    "name and header content"
                )
            name, content = header
            if (
                not isinstance(name, unicode)
                or not isinstance(content, unicode)
            ):
                raise TypeError(
                    "Header names and header content must be strings, got "
                    f"({type(name)}, {type(content)})"
                )
            bName = name.encode("utf8")
            sName = <const char*>bName
            bContent = content.encode("utf8")
            sContent = <const char*>bContent
            DPCTLVirtualHeaderList_Append(VirtualHeaders, sName, sContent)

        KBref = DPCTLKernelBundle_CreateFromSYCLSource(
            CRef, DRef, Src, VirtualHeaders, KernelNames, BuildOpts, BuildLog
        )

        if KBref is NULL:
            buildLogContent = DPCTLKernelBuildLog_Get(BuildLog)
            raise SyclKernelBundleCompilationError(
                str(buildLogContent, "utf-8")
            )
    finally:
        DPCTLBuildOptionList_Delete(BuildOpts)
        DPCTLKernelNameList_Delete(KernelNames)
        DPCTLVirtualHeaderList_Delete(VirtualHeaders)
        DPCTLKernelBuildLog_Delete(BuildLog)

    return SyclKernelBundle._create(KBref, True)


cpdef tuple get_kernel_ids():
    """get_kernel_ids()

    Returns the ids of all kernels compiled into the application, including
    kernels of SYCL libraries loaded into the process.

    Returns:
        tuple:
            A tuple of :class:`.SyclKernelId` objects.
    """
    return _kernel_ids_from_vector(DPCTLKernelId_GetAll())


cpdef tuple load_kernel_library(object path):
    """load_kernel_library(path)

    Loads a shared library with SYCL device code and returns the ids of the
    kernels it registered with the SYCL runtime, making them available to
    :func:`.get_kernel_bundle`. This includes libraries compiled for CUDA or
    HIP devices, e.g. with ``-fsycl-targets=nvptx64-nvidia-cuda``.

    The ids are those of the kernels that appeared while the library was
    loaded, so they include the kernels of SYCL libraries it loaded as
    dependencies, e.g. oneMKL, which then return none when loaded
    themselves, and a kernel bundle for these ids also builds those kernels.
    The library is never unloaded. Loading a library again returns the same
    kernel ids; a library that was loaded by other means before returns none.

    Args:
        path (str, os.PathLike):
            Path of the shared library.

    Returns:
        tuple:
            A tuple of :class:`.SyclKernelId` objects.

    Raises:
        OSError:
            If the library could not be loaded.
    """
    cdef bytes bpath = os.fsencode(path)
    cdef DPCTLKernelIdVectorRef KIdVRef = DPCTLKernelId_LoadLibrary(
        <const char *>bpath
    )
    if KIdVRef is NULL:
        raise OSError(
            f"Could not load the kernel library '{os.fsdecode(bpath)}'"
        )
    return _kernel_ids_from_vector(KIdVRef)

cpdef bint is_compatible(object kernel_ids, SyclDevice device):
    """is_compatible(kernel_ids, device)

    Returns True if all given kernels can be used on the device.

    Args:
        kernel_ids (Sequence[dpctl.compiler.SyclKernelId]):
            Ids of the kernels.
        device (dpctl.SyclDevice):
            The device.

    Returns:
        bool:
            Whether the kernels are compatible with the device.
    """
    cdef DPCTLKernelIdVectorRef KIdVRef
    if device is None:
        raise TypeError("device must be a SyclDevice, got None")
    if kernel_ids is None:
        raise TypeError("kernel_ids must be a sequence of SyclKernelId objects")
    KIdVRef = _kernel_id_vector(kernel_ids)
    try:
        return DPCTLKernelId_IsCompatible(KIdVRef, device.get_device_ref())
    finally:
        DPCTLKernelIdVector_Delete(KIdVRef)


cdef cpp_bool _device_image_selector(
    DPCTLSyclDeviceImageRef ImgRef, void *UserData
) noexcept with gil:
    """ Calls the Python selector in ``UserData``, a list of the selector,
    the bundle state and the first exception raised by the selector.
    """
    cdef list data = <list>UserData
    cdef SyclDeviceImage img
    if data[2] is not None:
        return False
    img = SyclDeviceImage.__new__(SyclDeviceImage)
    img._image_ref = ImgRef
    img._state = data[1]
    try:
        return bool(data[0](img))
    except BaseException as e:
        data[2] = e
        return False
    finally:
        img._image_ref = NULL


cdef SyclContext _context_and_devices(object ctx, list devices_out):
    """ Returns the context for ``ctx`` and appends the default devices for
    ``ctx`` to ``devices_out``.
    """
    if isinstance(ctx, SyclQueue):
        devices_out.append((<SyclQueue>ctx).get_sycl_device())
        return (<SyclQueue>ctx).get_sycl_context()
    elif isinstance(ctx, SyclContext):
        return <SyclContext>ctx
    raise TypeError(
        f"Expected a SyclContext or a SyclQueue, got {type(ctx)}"
    )


def get_kernel_bundle(ctx, devices=None, kernel_ids=None,
                      str state="executable", selector=None):
    """get_kernel_bundle(ctx, devices=None, kernel_ids=None, \
state="executable", selector=None)

    Returns a kernel bundle with the kernels compiled into the application
    that are compatible with the given context and devices.

    Args:
        ctx (dpctl.SyclContext, dpctl.SyclQueue):
            The context of the kernel bundle. For a queue, its context is used
            and ``devices`` defaults to the device of the queue.
        devices (Sequence[dpctl.SyclDevice], optional):
            Devices of the kernel bundle. Default: ``None``, meaning the
            devices of the context.
        kernel_ids (Sequence[dpctl.compiler.SyclKernelId], optional):
            Ids of the kernels to include. Default: ``None``, meaning all
            kernels.
        state (str, optional):
            State of the kernel bundle: ``"input"``, ``"object"`` or
            ``"executable"``. Default: ``"executable"``.
        selector (Callable[[dpctl.compiler.SyclDeviceImage], bool], optional):
            Called on each device image of the application, which is
            included in the kernel bundle if the selector returns True.
            Cannot be combined with ``kernel_ids``. Default: ``None``.

    Returns:
        dpctl.compiler.SyclKernelBundle:
            The kernel bundle.

    Raises:
        SyclKernelBundleCompilationError:
            If the kernel bundle could not be created.
    """
    cdef _kernel_bundle_state st = _state_from_str(state)
    cdef list default_devices = []
    cdef SyclContext sctx = _context_and_devices(ctx, default_devices)
    cdef DPCTLSyclContextRef CRef = sctx.get_context_ref()
    cdef DPCTLDeviceVectorRef DVRef = NULL
    cdef DPCTLKernelIdVectorRef KIdVRef = NULL
    cdef DPCTLSyclInputKernelBundleRef InRef = NULL
    cdef DPCTLSyclObjectKernelBundleRef ObjRef = NULL
    cdef DPCTLSyclKernelBundleRef ExeRef = NULL
    cdef list sel_data = None
    if selector is not None:
        if kernel_ids is not None:
            raise ValueError("kernel_ids and selector cannot be combined")
        if not callable(selector):
            raise TypeError(f"selector must be callable, got {type(selector)}")
        sel_data = [selector, st, None]
    if devices is None and default_devices:
        devices = default_devices
    try:
        DVRef = _device_vector(devices)
        KIdVRef = _kernel_id_vector(kernel_ids)
        if st == _KB_STATE_INPUT:
            if sel_data is None:
                InRef = DPCTLInputKernelBundle_CreateFromContext(
                    CRef, DVRef, KIdVRef
                )
            else:
                InRef = DPCTLInputKernelBundle_CreateFromContextWithSelector(
                    CRef, DVRef, _device_image_selector, <void *>sel_data
                )
        elif st == _KB_STATE_OBJECT:
            if sel_data is None:
                ObjRef = DPCTLObjectKernelBundle_CreateFromContext(
                    CRef, DVRef, KIdVRef
                )
            else:
                ObjRef = DPCTLObjectKernelBundle_CreateFromContextWithSelector(
                    CRef, DVRef, _device_image_selector, <void *>sel_data
                )
        else:
            if sel_data is None:
                ExeRef = DPCTLKernelBundle_CreateFromContext(
                    CRef, DVRef, KIdVRef
                )
            else:
                ExeRef = DPCTLKernelBundle_CreateFromContextWithSelector(
                    CRef, DVRef, _device_image_selector, <void *>sel_data
                )
    finally:
        DPCTLDeviceVector_Delete(DVRef)
        DPCTLKernelIdVector_Delete(KIdVRef)
    if sel_data is not None and sel_data[2] is not None:
        DPCTLInputKernelBundle_Delete(InRef)
        DPCTLObjectKernelBundle_Delete(ObjRef)
        DPCTLKernelBundle_Delete(ExeRef)
        raise sel_data[2]
    if InRef is not NULL:
        return SyclInputKernelBundle._create(InRef)
    elif ObjRef is not NULL:
        return SyclObjectKernelBundle._create(ObjRef)
    elif ExeRef is not NULL:
        return SyclKernelBundle._create(ExeRef, False)
    raise SyclKernelBundleCompilationError(
        f"Could not create a kernel bundle in '{state}' state"
    )


def has_kernel_bundle(ctx, devices=None, kernel_ids=None,
                      str state="executable"):
    """has_kernel_bundle(ctx, devices=None, kernel_ids=None, state="executable")

    Returns True if :func:`.get_kernel_bundle` would succeed for the same
    arguments.

    Args:
        ctx (dpctl.SyclContext, dpctl.SyclQueue):
            The context of the kernel bundle. For a queue, its context is used
            and ``devices`` defaults to the device of the queue.
        devices (Sequence[dpctl.SyclDevice], optional):
            Devices of the kernel bundle. Default: ``None``, meaning the
            devices of the context.
        kernel_ids (Sequence[dpctl.compiler.SyclKernelId], optional):
            Ids of the kernels to include. Default: ``None``, meaning all
            kernels.
        state (str, optional):
            State of the kernel bundle: ``"input"``, ``"object"`` or
            ``"executable"``. Default: ``"executable"``.

    Returns:
        bool:
            Whether a kernel bundle can be created.
    """
    cdef _kernel_bundle_state st = _state_from_str(state)
    cdef list default_devices = []
    cdef SyclContext sctx = _context_and_devices(ctx, default_devices)
    cdef DPCTLSyclContextRef CRef = sctx.get_context_ref()
    cdef DPCTLDeviceVectorRef DVRef = NULL
    cdef DPCTLKernelIdVectorRef KIdVRef = NULL
    if devices is None and default_devices:
        devices = default_devices
    try:
        DVRef = _device_vector(devices)
        KIdVRef = _kernel_id_vector(kernel_ids)
        if st == _KB_STATE_INPUT:
            return DPCTLInputKernelBundle_CanCreateFromContext(
                CRef, DVRef, KIdVRef
            )
        elif st == _KB_STATE_OBJECT:
            return DPCTLObjectKernelBundle_CanCreateFromContext(
                CRef, DVRef, KIdVRef
            )
        return DPCTLKernelBundle_CanCreateFromContext(CRef, DVRef, KIdVRef)
    finally:
        DPCTLDeviceVector_Delete(DVRef)
        DPCTLKernelIdVector_Delete(KIdVRef)


def compile(SyclInputKernelBundle kernel_bundle not None, devices=None):
    """compile(kernel_bundle, devices=None)

    Compiles a kernel bundle in ``input`` state to ``object`` state.

    Args:
        kernel_bundle (dpctl.compiler.SyclInputKernelBundle):
            Kernel bundle in ``input`` state.
        devices (Sequence[dpctl.SyclDevice], optional):
            Devices to compile for. Default: ``None``, meaning the devices of
            the kernel bundle.

    Returns:
        dpctl.compiler.SyclObjectKernelBundle:
            The kernel bundle in ``object`` state.

    Raises:
        SyclKernelBundleCompilationError:
            If the kernel bundle could not be compiled.
    """
    cdef DPCTLDeviceVectorRef DVRef = _device_vector(devices)
    cdef DPCTLSyclObjectKernelBundleRef ObjRef = NULL
    try:
        ObjRef = DPCTLInputKernelBundle_Compile(
            _input_ref(kernel_bundle), DVRef
        )
    finally:
        DPCTLDeviceVector_Delete(DVRef)
    if ObjRef is NULL:
        raise SyclKernelBundleCompilationError(
            "Could not compile the kernel bundle"
        )
    return SyclObjectKernelBundle._create(ObjRef)


def build(SyclInputKernelBundle kernel_bundle not None, devices=None):
    """build(kernel_bundle, devices=None)

    Builds a kernel bundle in ``input`` state to ``executable`` state.

    Args:
        kernel_bundle (dpctl.compiler.SyclInputKernelBundle):
            Kernel bundle in ``input`` state.
        devices (Sequence[dpctl.SyclDevice], optional):
            Devices to build for. Default: ``None``, meaning the devices of
            the kernel bundle.

    Returns:
        dpctl.compiler.SyclKernelBundle:
            The kernel bundle in ``executable`` state.

    Raises:
        SyclKernelBundleCompilationError:
            If the kernel bundle could not be built.
    """
    cdef DPCTLDeviceVectorRef DVRef = _device_vector(devices)
    cdef DPCTLSyclKernelBundleRef ExeRef = NULL
    try:
        ExeRef = DPCTLInputKernelBundle_Build(
            _input_ref(kernel_bundle), DVRef
        )
    finally:
        DPCTLDeviceVector_Delete(DVRef)
    if ExeRef is NULL:
        raise SyclKernelBundleCompilationError(
            "Could not build the kernel bundle"
        )
    return SyclKernelBundle._create(ExeRef, False)


def link(kernel_bundles, devices=None):
    """link(kernel_bundles, devices=None)

    Links kernel bundles in ``object`` state into a kernel bundle in
    ``executable`` state.

    Args:
        kernel_bundles (dpctl.compiler.SyclObjectKernelBundle, Sequence):
            A kernel bundle, or a non-empty sequence of kernel bundles, in
            ``object`` state.
        devices (Sequence[dpctl.SyclDevice], optional):
            Devices to link for. Default: ``None``, meaning the devices of
            the kernel bundles.

    Returns:
        dpctl.compiler.SyclKernelBundle:
            The kernel bundle in ``executable`` state.

    Raises:
        SyclKernelBundleCompilationError:
            If the kernel bundles could not be linked.
    """
    cdef DPCTLSyclObjectKernelBundleRef *ObjRefs = NULL
    cdef DPCTLDeviceVectorRef DVRef = NULL
    cdef DPCTLSyclKernelBundleRef ExeRef = NULL
    cdef size_t i
    if isinstance(kernel_bundles, _SyclKernelBundleBase):
        kernel_bundles = (kernel_bundles,)
    kernel_bundles = tuple(kernel_bundles)
    if not kernel_bundles:
        raise ValueError("link expects at least one kernel bundle")
    for kb in kernel_bundles:
        if not isinstance(kb, SyclObjectKernelBundle):
            raise TypeError(
                "link expects SyclObjectKernelBundle objects, got "
                f"{type(kb)}"
            )
    ObjRefs = <DPCTLSyclObjectKernelBundleRef *>malloc(
        len(kernel_bundles) * sizeof(DPCTLSyclObjectKernelBundleRef)
    )
    if ObjRefs is NULL:
        raise MemoryError()
    try:
        for i in range(<size_t>len(kernel_bundles)):
            ObjRefs[i] = _object_ref(kernel_bundles[i])
        DVRef = _device_vector(devices)
        ExeRef = DPCTLObjectKernelBundle_Link(
            len(kernel_bundles), ObjRefs, DVRef
        )
    finally:
        free(ObjRefs)
        DPCTLDeviceVector_Delete(DVRef)
    if ExeRef is NULL:
        raise SyclKernelBundleCompilationError(
            "Could not link the kernel bundles"
        )
    return SyclKernelBundle._create(ExeRef, False)


cdef _check_executable_join(tuple kernel_bundles):
    """ Raises ValueError for joins of executable kernel bundles whose kernels
    :meth:`.SyclKernelBundle.get_sycl_kernel` could not create.
    """
    cdef SyclKernelBundle kb
    cdef bint any_sycl_source = False
    cdef bint all_sycl_source = True
    for b in kernel_bundles:
        kb = <SyclKernelBundle>b
        any_sycl_source = any_sycl_source or kb._is_sycl_source
        all_sycl_source = all_sycl_source and kb._is_sycl_source
    if any_sycl_source and not all_sycl_source:
        raise ValueError(
            "Kernel bundles created from SYCL source can not be joined with "
            "other kernel bundles"
        )


def join(kernel_bundles):
    """join(kernel_bundles)

    Joins the device images of kernel bundles in the same state.

    Kernel bundles created from SYCL source can only be joined with each
    other, as :meth:`.SyclKernelBundle.get_sycl_kernel` could not create
    their kernels from the joined kernel bundle.

    Args:
        kernel_bundles (Sequence):
            A non-empty sequence of :class:`.SyclInputKernelBundle`,
            :class:`.SyclObjectKernelBundle` or :class:`.SyclKernelBundle`
            objects of the same type.

    Returns:
        The kernel bundle with the device images of all given kernel bundles,
        of the same type as the given kernel bundles.

    Raises:
        TypeError:
            If the kernel bundles are not of the same type.
        ValueError:
            If the kernel bundles can not be joined as described above.
        SyclKernelBundleCompilationError:
            If the kernel bundles could not be joined.
    """
    cdef void **Refs = NULL
    cdef DPCTLSyclInputKernelBundleRef InRef = NULL
    cdef DPCTLSyclObjectKernelBundleRef ObjRef = NULL
    cdef DPCTLSyclKernelBundleRef ExeRef = NULL
    cdef int st
    cdef size_t i
    cdef size_t n
    kernel_bundles = tuple(kernel_bundles)
    if not kernel_bundles:
        raise ValueError("join expects at least one kernel bundle")
    if not isinstance(kernel_bundles[0], _SyclKernelBundleBase):
        raise TypeError(
            "join expects kernel bundle objects, got "
            f"{type(kernel_bundles[0])}"
        )
    kb_type = type(kernel_bundles[0])
    for b in kernel_bundles:
        if type(b) is not kb_type:
            raise TypeError(
                f"join expects {kb_type.__name__} objects, got {type(b)}"
            )
    st = _bundle_state(kernel_bundles[0])
    if st == _KB_STATE_EXECUTABLE:
        _check_executable_join(kernel_bundles)
    n = len(kernel_bundles)
    Refs = <void **>malloc(n * sizeof(void *))
    if Refs is NULL:
        raise MemoryError()
    try:
        for i in range(n):
            if st == _KB_STATE_INPUT:
                Refs[i] = <void *>_input_ref(kernel_bundles[i])
            elif st == _KB_STATE_OBJECT:
                Refs[i] = <void *>_object_ref(kernel_bundles[i])
            else:
                Refs[i] = <void *>_executable_ref(kernel_bundles[i])
        if st == _KB_STATE_INPUT:
            InRef = DPCTLInputKernelBundle_Join(
                n, <DPCTLSyclInputKernelBundleRef *>Refs
            )
        elif st == _KB_STATE_OBJECT:
            ObjRef = DPCTLObjectKernelBundle_Join(
                n, <DPCTLSyclObjectKernelBundleRef *>Refs
            )
        else:
            ExeRef = DPCTLKernelBundle_Join(
                n, <DPCTLSyclKernelBundleRef *>Refs
            )
    finally:
        free(Refs)
    if InRef is not NULL:
        return SyclInputKernelBundle._create(InRef)
    elif ObjRef is not NULL:
        return SyclObjectKernelBundle._create(ObjRef)
    elif ExeRef is not NULL:
        return SyclKernelBundle._create(
            ExeRef, (<SyclKernelBundle>kernel_bundles[0])._is_sycl_source
        )
    raise SyclKernelBundleCompilationError("Could not join the kernel bundles")
