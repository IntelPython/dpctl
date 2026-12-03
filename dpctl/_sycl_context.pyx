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

""" Implements SyclContext Cython extension type.
"""

import logging
import pickle

from cpython cimport pycapsule
from cpython.mem cimport PyMem_Free, PyMem_Malloc

from ._backend cimport (  # noqa: E211
    DPCTLContext_AreEq,
    DPCTLContext_Copy,
    DPCTLContext_Create,
    DPCTLContext_CreateFromDevices,
    DPCTLContext_Delete,
    DPCTLContext_DeviceCount,
    DPCTLContext_GetAtomicFenceOrderCapabilities,
    DPCTLContext_GetAtomicFenceScopeCapabilities,
    DPCTLContext_GetAtomicMemoryOrderCapabilities,
    DPCTLContext_GetAtomicMemoryScopeCapabilities,
    DPCTLContext_GetBackend,
    DPCTLContext_GetDevices,
    DPCTLContext_GetPlatform,
    DPCTLContext_Hash,
    DPCTLDeviceMgr_GetCachedContext,
    DPCTLDeviceVector_CreateFromArray,
    DPCTLDeviceVector_Delete,
    DPCTLDeviceVector_GetAt,
    DPCTLDeviceVector_Size,
    DPCTLDeviceVectorRef,
    DPCTLInt_Array_Delete,
    DPCTLSyclContextRef,
    DPCTLSyclDeviceRef,
    DPCTLSyclPlatformRef,
    _backend_type,
    error_handler_callback,
)
from ._sycl_device cimport SyclDevice
from ._sycl_device import SyclDeviceCreationError
from ._sycl_platform cimport SyclPlatform

from .enum_types import backend_type, memory_order, memory_scope

__all__ = [
    "SyclContext",
    "SyclContextCreationError",
]

_logger = logging.getLogger(__name__)


cdef class SyclContextCreationError(Exception):
    """
    A ``SyclContextCreationError`` exception is raised
    when :class:`.SyclContext` could not be created.
    """
    pass


cdef void _context_capsule_deleter(object o) noexcept:
    cdef DPCTLSyclContextRef CRef = NULL
    if pycapsule.PyCapsule_IsValid(o, "SyclContextRef"):
        CRef = <DPCTLSyclContextRef> pycapsule.PyCapsule_GetPointer(
            o, "SyclContextRef"
        )
        DPCTLContext_Delete(CRef)
    elif pycapsule.PyCapsule_IsValid(o, "used_SyclContextRef"):
        CRef = <DPCTLSyclContextRef> pycapsule.PyCapsule_GetPointer(
            o, "used_SyclContextRef"
        )
        DPCTLContext_Delete(CRef)


cdef void _init_helper(_SyclContext context, DPCTLSyclContextRef CRef):
    "Populate context attributes from opaque reference CRef"
    context._ctxt_ref = CRef


cdef tuple _to_enum_tuple(
    int *arr, size_t arr_len, object enum_type, str descr
):
    """
    Converts an array of DPCTL enum values into a tuple of ``enum_type``s

    The DPCTL enums reserve value 0 for an unrecognized value, so a DPCTL
    value of ``n`` corresponds to the ``n``-th member of ``enum_type``, whose
    members are numbered from 1 by ``enum.auto()``.
    """
    cdef list res = []
    cdef size_t i

    if arr is NULL:
        return ()
    try:
        for i in range(arr_len):
            try:
                res.append(enum_type(arr[i]))
            except ValueError:
                raise RuntimeError(f"Unrecognized {descr} reported")
    finally:
        DPCTLInt_Array_Delete(arr)

    return tuple(res)


cdef class _SyclContext:
    """ Data owner for SyclContext
    """

    def __dealloc__(self):
        DPCTLContext_Delete(self._ctxt_ref)


def _rebuild_context(SyclDevice dev):
    """Unpickles a :class:`dpctl.SyclContext` as the default context of
    ``dev``.
    """
    return SyclContext(dev)


cdef class SyclContext(_SyclContext):
    """
    SyclContext(arg=None)
    A Python wrapper for the ``sycl::context`` C++ class.

    There are multiple ways to create a :class:`dpctl.SyclContext` object:

    - Invoking the constructor with no arguments creates a context using
      the default selector.

    :Example:
        .. code-block:: python

            import dpctl

            # Create a SyclContext for default-selected device
            ctx = dpctl.SyclContext()
            print(ctx.get_devices())

    - Invoking the constructor with a specific filter string that creates a
      context for the device corresponding to the filter string.

    :Example:
        .. code-block:: python

            import dpctl

            # Create SyclContext for a gpu device
            ctx = dpctl.SyclContext("gpu")
            d = ctx.get_devices()[0]
            assert(d.is_gpu)

    - Invoking the constructor with a :class:`dpctl.SyclDevice` object
      creates a context for that device.

    :Example:
        .. code-block:: python

            import dpctl

            # Create a level zero gpu device
            d = dpctl.SyclDevice("level_zero:gpu")
            ctx = dpctl.SyclContext(d)
            d = ctx.get_devices()[0]
            assert(d.is_gpu)

    - Invoking the constructor with a list of :class:`dpctl.SyclDevice`
      objects creates a common context for all the devices. This
      constructor call is especially useful when creation a context for
      multiple sub-devices.

    :Example:
        .. code-block:: python

            import dpctl

            # Create a CPU device using the opencl driver
            cpu_d = dpctl.SyclDevice("opencl:cpu")
            # Partition the CPU device into sub-devices with two cores each.
            sub_devices = cpu_d.create_sub_devices(partition=2)
            # Create a context common to all the sub-devices.
            ctx = dpctl.SyclContext(sub_devices)
            assert(len(ctx.get_devices()) == len(sub_devices))

    - Invoking the constructor with a named ``PyCapsule`` with name
      **"SyclContextRef"** that carries a pointer to a ``sycl::context``
      object. The capsule will be renamed upon successful consumption
      to ensure one-time use. A new named capsule can be constructed by
      using :func:`dpctl.SyclContext._get_capsule` method.

    Args:
        arg (optional): Defaults to ``None``.
            The argument can be a selector string, a :class:`dpctl.SyclDevice`
            instance, a :obj:`list` of :class:`dpctl.SyclDevice` objects, or a
            named ``PyCapsule`` called **"SyclContextRef"**.

    Raises:
        MemoryError:
            If the constructor could not allocate necessary
            temporary memory.
        SyclContextCreationError:
            If the :class:`.SyclContext` object creation failed.
        TypeError:
            If the list of :class:`dpctl.SyclDevice` objects was empty,
            or the input capsule contained a null pointer or could not
            be renamed.

    """
    @staticmethod
    cdef SyclContext _create(DPCTLSyclContextRef ctxt):
        """
        Calls ``DPCTLContext_Delete(ctxt)``.

        Users should pass a copy if they intend to keep the argument
        ``ctxt`` alive.
        """
        cdef _SyclContext ret = <_SyclContext>_SyclContext.__new__(_SyclContext)
        _init_helper(ret, ctxt)
        return SyclContext(ret)

    cdef int _init_context_from__SyclContext(self, _SyclContext other):
        self._ctxt_ref = DPCTLContext_Copy(other._ctxt_ref)
        if (self._ctxt_ref is NULL):
            return -1
        return 0

    cdef int _init_context_from_one_device(self, SyclDevice device, int props):
        cdef DPCTLSyclDeviceRef DRef = device.get_device_ref()
        cdef DPCTLSyclContextRef CRef = NULL
        cdef error_handler_callback * eh_callback = NULL
        # look up cached contexts for root devices first
        CRef = DPCTLDeviceMgr_GetCachedContext(DRef)
        if (CRef is NULL):
            # look-up failed, create a new one
            CRef = DPCTLContext_Create(DRef, eh_callback, props)
            if (CRef is NULL):
                return -1
        _init_helper(<_SyclContext> self, CRef)
        return 0

    cdef int _init_context_from_devices(self, object devices, int props):
        cdef int num_devices = len(devices)
        cdef int i = 0
        cdef size_t num_bytes
        cdef DPCTLDeviceVectorRef DVRef = NULL
        cdef error_handler_callback * eh_callback = NULL
        cdef DPCTLSyclContextRef CRef = NULL
        cdef DPCTLSyclDeviceRef *elems

        if num_devices > 0:
            num_bytes = num_devices * sizeof(DPCTLSyclDeviceRef *)
            elems = <DPCTLSyclDeviceRef *>PyMem_Malloc(num_bytes)
            if (elems is NULL):
                return -3
            for dev in devices:
                if not isinstance(dev, SyclDevice):
                    elems[i] = NULL
                else:
                    elems[i] = (<SyclDevice>dev).get_device_ref()
                if (elems[i] is NULL):
                    PyMem_Free(elems)
                    return -4
                i = i + 1
            # CreateFromArray will make copies of devices referenced by elems
            DVRef = DPCTLDeviceVector_CreateFromArray(num_devices, elems)
            if (DVRef is NULL):
                PyMem_Free(elems)
                return -5
            PyMem_Free(elems)
        else:
            return -2
        CRef = DPCTLContext_CreateFromDevices(DVRef, eh_callback, props)
        DPCTLDeviceVector_Delete(DVRef)
        if (CRef is NULL):
            return -1
        _init_helper(<_SyclContext> self, CRef)
        return 0

    cdef int _init_context_from_capsule(self, object cap):
        """
        For named ``PyCapsule`` with name **"SyclContextRef"**, which carries
        pointer to ``sycl::context`` object, interpreted as
        ``DPCTLSyclContextRef``, creates corresponding
        :class:`dpctl.SyclContext`.
        """
        cdef DPCTLSyclContextRef CRef = NULL
        cdef DPCTLSyclContextRef CRef_copy = NULL
        cdef int ret = 0
        if pycapsule.PyCapsule_IsValid(cap, "SyclContextRef"):
            CRef = <DPCTLSyclContextRef> pycapsule.PyCapsule_GetPointer(
                cap, "SyclContextRef"
            )
            if (CRef is NULL):
                return -6
            ret = pycapsule.PyCapsule_SetName(cap, "used_SyclContextRef")
            if (ret):
                return -6
            CRef_copy = DPCTLContext_Copy(CRef)
            if (CRef_copy is NULL):
                return -7
            self._ctxt_ref = CRef_copy
            return 0
        else:
            # __cinit__ checks that capsule is valid, so one can be here only
            # if call to `_init_context_from_capsule` was made outside of
            # __cinit__ and the capsule was not checked to be valid
            return -128

    def __cinit__(self, arg=None):
        cdef int ret = 0
        if isinstance(arg, _SyclContext):
            ret = self._init_context_from__SyclContext(<_SyclContext> arg)
        elif isinstance(arg, SyclDevice):
            ret = self._init_context_from_one_device(<SyclDevice> arg, 0)
        elif pycapsule.PyCapsule_IsValid(arg, "SyclContextRef"):
            ret = self._init_context_from_capsule(arg)
        elif isinstance(arg, (list, tuple)) and all(
            [isinstance(argi, SyclDevice) for argi in arg]
        ):
            ret = self._init_context_from_devices(arg, 0)
        else:
            try:
                dev = SyclDevice(arg)
            except SyclDeviceCreationError as e:
                raise SyclContextCreationError(
                    "SyclContext failed to be created because "
                    f"SyclDevice could not be created from the argument {arg}"
                ) from e
            ret = self._init_context_from_one_device(<SyclDevice> dev, 0)
        if (ret < 0):
            if (ret == -1):
                raise SyclContextCreationError("Context failed to be created.")
            elif (ret == -2):
                raise TypeError(
                    "List of devices to create context from must be non-empty."
                )
            elif (ret == -3):
                raise MemoryError(
                    "Could not allocate necessary temporary memory."
                )
            elif (ret == -4) or (ret == -7):
                raise ValueError(
                    "Internal Error: Could not create a copy of a sycl device."
                )
            elif (ret == -5):
                raise ValueError(
                    "Internal Error: Creation of DeviceVector failed."
                )
            elif (ret == -6):
                raise TypeError(
                    f"Input capsule {arg} contains a null pointer or could not "
                    "be renamed"
                )
            raise ValueError(
                f"Unrecognized error code ({ret}) encountered."
            )

    cdef bool equals(self, SyclContext ctxt):
        """
        Returns true if the :class:`dpctl.SyclContext` argument has the
        same underlying ``DPCTLSyclContextRef`` object as this
        :class:`dpctl.SyclContext` instance.

        Returns:
            bool:
                ``True`` if the two :class:`dpctl.SyclContext` objects
                point to the same ``DPCTLSyclContextRef`` object, otherwise
                ``False``.
        """
        return DPCTLContext_AreEq(self._ctxt_ref, ctxt.get_context_ref())

    def __eq__(self, other):
        """
        Returns ``True`` if the :class:`dpctl.SyclContext` argument has the
        same underlying ``DPCTLSyclContextRef`` object as this
        :class:`dpctl.SyclContext` instance.

        Returns:
            :obj:`bool`:
                ``True`` if the two :class:`dpctl.SyclContext` objects
                point to the same ``DPCTLSyclContextRef`` object, otherwise
                ``False``.
        """
        if isinstance(other, SyclContext):
            return self.equals(<SyclContext> other)
        else:
            return False

    def __hash__(self):
        """
        Returns a hash value by hashing the underlying ``sycl::context`` object.

        Returns:
            int:
                Hash value.

        """
        return DPCTLContext_Hash(self._ctxt_ref)

    def __reduce__(self):
        """Pickles the default context of a root device by that device.

        Raises:
            pickle.PicklingError: if the context is not the default context
                of its devices.
        """
        cdef DPCTLSyclContextRef CRef = NULL
        cdef bint is_default_ctx = False
        cdef SyclDevice dev = self.get_devices()[0]
        # sub-devices have no cached context
        if dev.parent_device is None:
            CRef = DPCTLDeviceMgr_GetCachedContext(dev.get_device_ref())
            if CRef is not NULL:
                is_default_ctx = DPCTLContext_AreEq(CRef, self._ctxt_ref)
                DPCTLContext_Delete(CRef)
        if not is_default_ctx:
            raise pickle.PicklingError(
                f"Cannot pickle {self!r}: it is not the default context of "
                "its devices"
            )
        return _rebuild_context, (dev,)

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self

    cdef DPCTLSyclContextRef get_context_ref(self):
        return self._ctxt_ref

    def addressof_ref(self):
        """
        Returns the address of the ``DPCTLSyclContextRef`` pointer as a
        ``size_t``.

        Returns:
            int:
                The address of the ``DPCTLSyclContextRef`` object
                used to create this :class:`dpctl.SyclContext` cast to a
                ``size_t``.
        """
        return <size_t>self._ctxt_ref

    def get_devices(self):
        """
        Returns a tuple of :class:`dpctl.SyclDevice` objects associated with
        :class:`dpctl.SyclContext` instance.

        Returns:
            tuple[:class:`dpctl.SyclDevice`]:
                A tuple of :class:`dpctl.SyclDevice` objects
                that belong to this context.

        Raises:
            ValueError:
                If the ``DPCTLContext_GetDevices`` call returned
                ``NULL`` instead of a ``DPCTLDeviceVectorRef`` object.
        """
        cdef DPCTLDeviceVectorRef DVRef = DPCTLContext_GetDevices(
            self.get_context_ref()
        )
        cdef size_t num_devs
        cdef size_t i
        cdef DPCTLSyclDeviceRef DRef
        if (DVRef is NULL):
            raise ValueError("Internal error: NULL device vector encountered")
        num_devs = DPCTLDeviceVector_Size(DVRef)
        devices = []
        for i in range(num_devs):
            DRef = DPCTLDeviceVector_GetAt(DVRef, i)
            devices.append(SyclDevice._create(DRef))
        DPCTLDeviceVector_Delete(DVRef)
        return tuple(devices)

    @property
    def device_count(self):
        """
        The number of sycl devices associated with the
        :class:`dpctl.SyclContext` instance.

        Returns:
            int:
                Number of devices associated with the context.

        Raises:
            ValueError:
                If ``DPCTLContext_DeviceCount`` call led to a
                failure.
        """
        cdef size_t num_devs = DPCTLContext_DeviceCount(self.get_context_ref())
        if num_devs:
            return num_devs
        else:
            raise ValueError(
                "An error was encountered querying the number of devices "
                "associated with this context"
            )

    @property
    def backend(self):
        """ Returns the ``backend_type`` enum value for this context.

        Returns:
            backend_type:
                The backend for the context.
        """
        cdef _backend_type BE = DPCTLContext_GetBackend(self._ctxt_ref)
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
    def sycl_platform(self):
        """ Returns the platform associated with this context.

        Returns:
            :class:`dpctl.SyclPlatform`:
                The platform associated with this context.

        Raises:
            RuntimeError:
                If ``DPCTLContext_GetPlatform`` fails to return a platform.
        """
        cdef DPCTLSyclPlatformRef PRef = (
            DPCTLContext_GetPlatform(self.get_context_ref())
        )
        if (PRef == NULL):
            raise RuntimeError("Could not get platform for context.")
        else:
            return SyclPlatform._create(PRef)

    @property
    def atomic_memory_order_capabilities(self):
        """ Returns a tuple of :class:`dpctl.memory_order` describing atomic
        memory order capabilities of the context.

        Returns:
            tuple[:class:`dpctl.memory_order`]:
                Tuple of supported memory orders.

        Raises:
            RuntimeError:
                If an unrecognized memory order is given by runtime.
        """
        cdef int *arr = NULL
        cdef size_t arr_len = 0

        arr = DPCTLContext_GetAtomicMemoryOrderCapabilities(
            self.get_context_ref(), &arr_len
        )
        return _to_enum_tuple(arr, arr_len, memory_order, "memory order")

    @property
    def atomic_fence_order_capabilities(self):
        """ Returns a tuple of :class:`dpctl.memory_order` describing atomic
        fence order capabilities of the context.

        Returns:
            tuple[:class:`dpctl.memory_order`]:
                Tuple of supported fence orders.

        Raises:
            RuntimeError:
                If an unrecognized memory order is given by runtime.
        """
        cdef int *arr = NULL
        cdef size_t arr_len = 0

        arr = DPCTLContext_GetAtomicFenceOrderCapabilities(
            self.get_context_ref(), &arr_len
        )
        return _to_enum_tuple(arr, arr_len, memory_order, "memory order")

    @property
    def atomic_memory_scope_capabilities(self):
        """ Returns a tuple of :class:`dpctl.memory_scope` describing atomic
        memory scope capabilities of the context.

        Returns:
            tuple[:class:`dpctl.memory_scope`]:
                Tuple of supported memory scopes.

        Raises:
            RuntimeError:
                If an unrecognized memory scope is given by runtime.
        """
        cdef int *arr = NULL
        cdef size_t arr_len = 0

        arr = DPCTLContext_GetAtomicMemoryScopeCapabilities(
            self.get_context_ref(), &arr_len
        )
        return _to_enum_tuple(arr, arr_len, memory_scope, "memory scope")

    @property
    def atomic_fence_scope_capabilities(self):
        """ Returns a tuple of :class:`dpctl.memory_scope` describing atomic
        fence scope capabilities of the context.

        Returns:
            tuple[:class:`dpctl.memory_scope`]:
                Tuple of supported fence scopes.

        Raises:
            RuntimeError:
                If an unrecognized memory scope is given by runtime.
        """
        cdef int *arr = NULL
        cdef size_t arr_len = 0

        arr = DPCTLContext_GetAtomicFenceScopeCapabilities(
            self.get_context_ref(), &arr_len
        )
        return _to_enum_tuple(arr, arr_len, memory_scope, "memory scope")

    @property
    def __name__(self):
        return "SyclContext"

    def __repr__(self):
        """
        Returns the name of the class and number of devices in the context.

        :Example:
            .. code-block:: python

                import dpctl

                # Create a default SyclContext
                ctx = dpctl.SyclContext()
                print(ctx) # E.g : <dpctl.SyclContext at 0x7f154d8ab070>

                cpu_d = dpctl.SyclDevice("opencl:cpu")
                sub_devices = create_sub_devices(partition=2)
                ctx2 = dpctl.SyclContext(sub_devices)
                # prints: <dpctl.SyclContext for 4 devices at 0x7f154d8ab070>
                print(ctx2)

        Returns:
            str:
                A string representation of this :class:`.SyclContext` instance.

        """
        cdef size_t n = self.device_count
        if n == 1:
            return f"<dpctl.{self.__name__} at {hex(id(self))}>"
        else:
            return (
                f"<dpctl.{self.__name__} for {n} devices at {hex(id(self))}>"
            )

    def _get_capsule(self):
        """
        Returns a copy of the underlying ``sycl::context`` pointer as a void
        pointer inside a named ``PyCapsule`` that has the name
        **SyclContextRef**. The ownership of the pointer inside the capsule is
        passed to the caller, and pointer is deleted when the capsule goes out
        of scope.

        Returns:
            :class:`pycapsule`:
                A capsule object storing a copy of the
                ``sycl::context`` pointer belonging to thus
                :class:`dpctl.SyclContext` instance.

        Raises:
            ValueError:
                If the ``DPCTLContext_Copy`` fails to copy the
                ``sycl::context`` pointer.
        """
        cdef DPCTLSyclContextRef CRef = NULL
        CRef = DPCTLContext_Copy(self._ctxt_ref)
        if (CRef is NULL):
            raise ValueError("SyclContext copy failed.")
        return pycapsule.PyCapsule_New(
            <void *>CRef,
            "SyclContextRef",
            &_context_capsule_deleter
        )

cdef api DPCTLSyclContextRef SyclContext_GetContextRef(SyclContext ctx):
    """
    C-API function to get opaque context reference from
    :class:`dpctl.SyclContext` instance.
    """
    return ctx.get_context_ref()


cdef api SyclContext SyclContext_Make(DPCTLSyclContextRef CRef):
    """
    C-API function to create :class:`dpctl.SyclContext` instance
    from the given opaque context reference.
    """
    cdef DPCTLSyclContextRef copied_CRef = DPCTLContext_Copy(CRef)
    return SyclContext._create(copied_CRef)
