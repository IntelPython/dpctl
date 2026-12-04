.. _dpctl_compiler_pyapi:

:py:mod:`dpctl.compiler`
========================

:py:mod:`dpctl.compiler` provides a way to create a SYCL kernel
from either an OpenCL* program source code represented as a string
or a SPIR-V binary file.

It implements creation of interoperability
``sycl::kernel_bundle<sycl::bundle_state::executable>`` (a collection of kernels),
as well as creation of individual ``sycl::kernel``, suitable for submission for
execution via :py:meth:`dpctl.SyclQueue.submit`.

It also exposes the kernel bundles of the kernels compiled into the
application, in ``input``, ``object`` and ``executable`` states, along with
the SYCL functions that compile, link, build and join them.

.. py:module:: dpctl.compiler

.. currentmodule:: dpctl.compiler

.. autosummary::
    :toctree: generated
    :nosignatures:

    create_kernel_bundle_from_source
    create_kernel_bundle_from_spirv
    create_kernel_bundle_from_sycl_source
    is_sycl_source_compilation_available

.. autosummary::
    :toctree: generated
    :nosignatures:

    get_kernel_bundle
    has_kernel_bundle
    get_kernel_ids
    load_kernel_library
    is_compatible
    compile
    link
    build
    join

.. autosummary::
    :toctree: generated
    :nosignatures:

    SyclKernelBundle
    SyclInputKernelBundle
    SyclObjectKernelBundle
    SyclKernel
    SyclKernelId
    SyclDeviceImage
    SpecializationConstant

.. autosummary::
    :toctree: generated
    :nosignatures:

    SyclKernelBundleCompilationError

:py:mod:`dpctl.compiler.utils`
------------------------------

.. py:module:: dpctl.compiler.utils

.. currentmodule:: dpctl.compiler.utils

.. autofunction:: parse_spirv_specializations

.. autoclass:: SpecializationConstantInfo
    :members:
