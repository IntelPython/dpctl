.. _dpctl_memory_pyapi:


:py:mod:`dpctl.memory`
======================

Subpackage :py:mod:`dpctl.memory` exposes Unified Shared Memory (USM) operations.

Unified Shared Memory is a pointer-based memory management in SYCL guaranteeing that
the host and all devices use a `unified address space <sycl_unified_address_space_>`_.
As described in the SYCL specification:

.. _sycl_unified_address_space: https://registry.khronos.org/SYCL/specs/sycl-2020/html/sycl-2020.html#_unified_addressing

    Pointer values in the unified address space will always refer to the same location in memory.
    The unified address space encompasses the host and one or more devices. Note that this does
    not require addresses in the unified address space to be accessible on all devices, just that
    pointer values will be consistent.

Three types of USM allocations are supported:

.. list-table::
    :widths: 10 90
    :header-rows: 1

    * - USM allocation type
      - Description
    * - ``"device"``
      - Allocations in device memory accessible by the device but **not** by the host
    * - ``"shared"``
      - Allocations in device memory accessible by both the host and the device
    * - ``"host"``
      - Allocations in host memory accessible by both the host and the device


.. py:module:: dpctl.memory


.. currentmodule:: dpctl.memory

.. rubric:: Python classes representing USM allocations

.. autosummary::
    :toctree: generated
    :template: autosummary/usmmemory.rst
    :nosignatures:

    MemoryUSMDevice
    MemoryUSMShared
    MemoryUSMHost

Python objects representing USM allocations provide ``__sycl_usm_array_interface__``  :ref:`attribute <suai_attribute>`.
A Python object can be converted to one of these classes using the following function:

.. autosummary::
    :toctree: generated
    :nosignatures:

    as_usm_memory

Should the USM allocation fail, the following Python exception will be raised:

.. autosummary::
    :toctree: generated
    :nosignatures:

    USMAllocationError

.. _dpctl_memory_pool:

.. rubric:: Memory pool

USM allocations made with no alignment, or with a power of two up to 512 bytes, come from a
memory pool that carves them out of larger USM allocations and caches them for reuse once they
are freed, so that most allocations do not reach the SYCL runtime. There is a pool for each SYCL
context, device and USM type, and one for host allocations per context.

- Requests of up to 1 MiB are carved out of 2 MiB USM allocations, and those below 10 MiB out of
  20 MiB ones. Larger requests come from USM allocations rounded up to a multiple of 2 MiB, as do
  those below 10 MiB if :func:`get_max_split_size` is at most 20 MiB. Sizes are rounded up to
  512 bytes.
- A request is served from the smallest cached block that fits. The block is split if at least
  512 bytes would be left of a block up to 1 MiB, or more than 1 MiB of a larger one. Cached
  blocks of at least :func:`get_max_split_size` are neither split nor used for smaller requests.
- A USM allocation is freed by :func:`empty_cache` once none of its blocks is in use, or as it is
  released if the cached bytes exceed :func:`get_cache_limit`, once the work that may use it has
  completed. Cached memory is freed at exit, apart from memory still used by queued work, which is
  left to the SYCL runtime.

Setting ``DPCTL_USM_POOL=0`` disables caching, and the cache limit and the maximal split size can
be set with ``DPCTL_USM_POOL_CACHE_LIMIT`` and ``DPCTL_USM_POOL_MAX_SPLIT_SIZE``. See
:ref:`Environment variables <user_guides_env_variables>`.

.. rubric:: Limiting the memory held for offloaded work

A block released while offloaded work may still use it is held until that work completes. When
the host runs ahead, an allocation that misses the cache waits for the oldest such blocks rather
than allocating more once they exceed a limit relative to the memory in use and to the device
memory left. Separately, once the device's pools hold more
than 90% of its memory, the oldest cached allocations are freed before allocating more. See
:ref:`Environment variables <user_guides_env_variables>`.

.. rubric:: Allocations owned by an in-order queue

Device allocations made for an in-order queue, such as the one
:func:`dpctl.get_device_cached_in_order_queue` returns, are owned by that queue. Once released,
the queue reuses them right away, without waiting for the work on them: work submitted to an
in-order queue runs after the work submitted to it before, so a new use of the memory is ordered
after the old ones.

- Another queue gets such a block only after a barrier on the owning queue completes. That
  barrier is submitted when a request on another queue could have used the block.
  :func:`empty_cache` waits for the barriers on owning queues before freeing their blocks.
- Host and shared allocations, and allocations for out-of-order queues, are not owned, because
  the host and those queues do not follow the order of any one queue.
- A reused block is ready for work on its owning queue, but work submitted there earlier may
  still be using it. Unlike memory fresh from the SYCL runtime, it must not be used on another
  queue before that work completes, so work on another queue must be ordered after a barrier or
  an event of the owning queue:

  .. code-block:: python

      q = dpctl.SyclQueue(property="in_order")
      q2 = dpctl.SyclQueue(q.sycl_context, q.sycl_device)

      x = dpm.MemoryUSMDevice(n, queue=q)
      q.memset_async(x, 1, n)
      del x

      # may get the block of x while the memset still runs
      y = dpm.MemoryUSMDevice(n, queue=q)
      q2.memset_async(y, 0, n, [q.submit_barrier()])

  Allocating for an out-of-order queue, or with ``DPCTL_USM_POOL=0``, gives memory that is not
  owned.

Work on a queue other than the owner, or on any queue for an allocation no queue owns, is covered
by :meth:`dpctl.SyclQueue.keep_args_alive` called on that queue, or by ``record_queue(queue)`` on
the memory object, the counterpart of PyTorch's ``Tensor.record_stream``. Once released, a block
with recorded queues is not reused before a barrier submitted to each of them completes.
``dpctl::memory::record_queue`` and :c:func:`Memory_PoolRecordQueue` do the same from native
code.

.. rubric:: Memory used by offloaded work

:meth:`dpctl.SyclQueue.keep_args_alive` does not hold :mod:`dpctl.memory` objects whose
allocation comes from the pool. It records its kernel as a use of the allocation instead, and an
allocation released before its uses have completed is not reused or freed until they have, so
the object may be deleted while the work runs. ``dpctl::utils::keep_args_alive`` and
``dpctl::utils::keep_usm_alive`` behave the same. Work that is neither covered by one of these
nor waited for before the object is deleted may find its memory reused.

:meth:`dpctl.SyclQueue.keep_args_alive` treats an object that carries pooled memory the same way:
an object whose ``usm_data`` attribute is a :mod:`dpctl.memory` object, as arrays have, or one
whose ``__sycl_usm_array_interface__`` points into a block of the pool that is in use. Other
objects, and carriers of memory that does not come from the pool, are held.
``dpctl::utils::keep_args_alive`` takes a function finding the ``std::shared_ptr<void>`` an
object carries, for native extensions that know their array types.

An allocation owned by the in-order queue that these are called on needs nothing, as that queue
reuses it only for later work. ``depends`` is not consulted for it, so the work using it must be
on that queue, and work on another queue is covered by calling them on that queue. If every
argument is such an allocation, nothing is submitted and the returned event is already complete,
so with the cached in-order queue the call costs little more than checking the arguments.

.. rubric:: When an allocation fails

An allocation that fails is attempted again after releasing the objects held for offloaded work
that has completed, and after emptying the cache. If it still fails, it waits for the uses of the
blocks released to its pool while in use, and then for the work on its device that objects are
held for, on any device for host memory, a growing number at a time and trying again after each
wait. There is no time limit, so a failing allocation can wait as long as that work runs. A
device allocation larger than the global memory of the device fails without these waits. The
:class:`USMAllocationError` raised in the end gives the bytes the pool has reserved, in use,
released while in use and cached.

.. rubric:: Shared allocations

A shared allocation from the pool may have been used before, and keeps the memory advice and the
residency its previous user left it with. Advice that the program relies on should be given after
allocating.

.. autosummary::
    :toctree: generated
    :nosignatures:

    empty_cache
    get_cache_limit
    set_cache_limit
    get_max_split_size
    set_max_split_size
    get_pool_stats
    reset_peak_pool_stats

.. rubric:: IPC (Inter-Process Communication) Memory

Classes and functions for sharing USM device allocations across processes
using IPC memory handles.

.. autosummary::
    :toctree: generated
    :template: autosummary/usmmemory.rst
    :nosignatures:

    IPCMemoryHandle
    MemoryIPCDevice

.. autosummary::
    :toctree: generated
    :nosignatures:

    SyclIPCGetMemHandle
    SyclIPCOpenMemHandle
    SyclIPCCloseMemHandle

.. toctree::
    :hidden:

    sycl_usm_array_interface
