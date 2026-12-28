#                      Data Parallel Control (dpctl)
#
# Copyright 2026 Intel Corporation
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

"""Defines unit test cases for the USM memory pool."""

import os
import subprocess
import sys
import textwrap

import pytest

import dpctl
import dpctl.memory as dpm
from dpctl._sycl_queue import (
    _drain_deferred_releases,
    _start_deferred_release_watcher,
    _stop_deferred_release_watcher,
)
from dpctl.memory._memory import (
    _get_fail_fast,
    _get_pending_limit,
    _is_owned_by,
    _is_pooled,
    _set_fail_fast,
    _set_pending_limit,
)

from .helper import skip_if_usm_types_not_reported, skip_if_usm_unsupported

_MEMORY_CLASSES = [dpm.MemoryUSMDevice, dpm.MemoryUSMShared, dpm.MemoryUSMHost]

# sizes not used elsewhere, so that no other block of the same size is
# cached while a test runs
_SMALL = 3 * 1024 + 17
_LARGE = 3 * 1024 * 1024 + 17


@pytest.fixture
def queue():
    try:
        return dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("SyclQueue() failed")


@pytest.fixture
def caching():
    """Caches without a limit for the test, restoring the limit after."""
    limit = dpm.get_cache_limit()
    dpm.set_cache_limit(None)
    yield
    dpm.set_cache_limit(limit)


@pytest.mark.parametrize("cls", _MEMORY_CLASSES)
@pytest.mark.parametrize("nbytes", [_SMALL, _LARGE])
def test_freed_block_is_reused(cls, nbytes, queue, caching):
    skip_if_usm_unsupported(cls, queue)
    m = cls(nbytes, queue=queue)
    ptr = m._pointer
    del m
    m = cls(nbytes, queue=queue)
    assert m._pointer == ptr


def test_block_of_nearby_size_is_reused(queue, caching):
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    ptr = m._pointer
    del m
    m = dpm.MemoryUSMDevice(_LARGE - 4096, queue=queue)
    assert m._pointer == ptr
    assert m.nbytes == _LARGE - 4096


def _rounded(nbytes):
    return -(-nbytes // 512) * 512


def test_slightly_larger_block_reuses_allocation(queue, caching):
    MiB = 1024 * 1024
    dpm.empty_cache()
    before = dpm.get_pool_stats(queue, "device")["num_allocations"]
    m = dpm.MemoryUSMDevice(8 * MiB + 17, queue=queue)
    ptr = m._pointer
    del m
    m = dpm.MemoryUSMDevice(8 * MiB + 600 * 1024, queue=queue)
    assert m._pointer == ptr
    assert dpm.get_pool_stats(queue, "device")["num_allocations"] == before + 1


def test_larger_block_is_split(queue, caching):
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(4 * _LARGE, queue=queue)
    ptr = m._pointer
    del m
    a = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    b = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    assert a._pointer == ptr
    assert b._pointer == ptr + _rounded(_LARGE)


def test_split_blocks_merge_when_freed(queue, caching):
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(8 * 1024 * 1024, queue=queue)
    ptr = m._pointer
    del m
    a = dpm.MemoryUSMDevice(3 * 1024 * 1024, queue=queue)
    b = dpm.MemoryUSMDevice(3 * 1024 * 1024, queue=queue)
    reserved = dpm.get_pool_stats()["reserved_bytes"]
    del a, b
    c = dpm.MemoryUSMDevice(8 * 1024 * 1024, queue=queue)
    assert c._pointer == ptr
    assert dpm.get_pool_stats()["reserved_bytes"] == reserved


@pytest.mark.parametrize("cls", _MEMORY_CLASSES)
def test_small_blocks_share_allocations(cls, queue, caching):
    skip_if_usm_unsupported(cls, queue)
    reserved = dpm.get_pool_stats()["reserved_bytes"]
    live = [cls(_SMALL, queue=queue) for _ in range(100)]
    assert len({m._pointer for m in live}) == 100
    grown = dpm.get_pool_stats()["reserved_bytes"] - reserved
    assert grown <= 2 * 1024 * 1024


def test_block_is_not_shared_across_usm_kinds(queue, caching):
    skip_if_usm_unsupported(dpm.MemoryUSMShared, queue)
    skip_if_usm_types_not_reported(queue)
    m = dpm.MemoryUSMDevice(_SMALL, queue=queue)
    ptr = m._pointer
    del m
    m = dpm.MemoryUSMShared(_SMALL, queue=queue)
    assert m._pointer != ptr
    assert m.get_usm_type() == "shared"


def test_pool_stats(queue, caching):
    dpm.empty_cache()
    before = dpm.get_pool_stats()
    assert before["reserved_bytes"] == (
        before["used_bytes"] + before["pending_bytes"] + before["cached_bytes"]
    )
    m = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    during = dpm.get_pool_stats()
    assert during["used_bytes"] >= before["used_bytes"] + _LARGE
    del m
    after = dpm.get_pool_stats()
    assert after["cached_bytes"] >= before["cached_bytes"] + _LARGE
    dpm.empty_cache()
    assert dpm.get_pool_stats()["cached_bytes"] == before["cached_bytes"]


def test_pool_stats_of_one_pool(queue, caching):
    # keeps the pool from being dropped
    keep = dpm.MemoryUSMDevice(_SMALL, queue=queue)
    dpm.empty_cache()
    dpm.reset_peak_pool_stats()
    before = dpm.get_pool_stats(queue, "device")
    shared_before = dpm.get_pool_stats(queue, "shared")
    assert before["used_bytes"] > 0
    assert before["peak_used_bytes"] == before["used_bytes"]
    assert before["peak_reserved_bytes"] == before["reserved_bytes"]

    m = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    during = dpm.get_pool_stats(queue, "device")
    assert during["used_bytes"] >= before["used_bytes"] + _LARGE
    assert during["reserved_bytes"] >= before["reserved_bytes"] + _LARGE
    assert during["num_allocations"] == before["num_allocations"] + 1
    assert during["peak_used_bytes"] == during["used_bytes"]
    assert dpm.get_pool_stats(queue, "shared") == shared_before

    del m
    after = dpm.get_pool_stats(queue, "device")
    assert after["used_bytes"] == before["used_bytes"]
    assert after["cached_bytes"] >= before["cached_bytes"] + _LARGE
    assert after["free_blocks"] > before["free_blocks"]
    assert after["peak_used_bytes"] == during["used_bytes"]

    dpm.empty_cache()
    emptied = dpm.get_pool_stats(queue, "device")
    assert emptied["num_frees"] == before["num_frees"] + 1
    assert emptied["reserved_bytes"] == before["reserved_bytes"]
    assert emptied["peak_reserved_bytes"] == during["reserved_bytes"]

    dpm.reset_peak_pool_stats()
    reset = dpm.get_pool_stats(queue, "device")
    assert reset["peak_used_bytes"] == reset["used_bytes"]
    assert reset["peak_reserved_bytes"] == reset["reserved_bytes"]
    total = dpm.get_pool_stats()
    assert total["peak_used_bytes"] == total["used_bytes"]
    del keep


def test_pool_stats_validation(queue):
    with pytest.raises(TypeError):
        dpm.get_pool_stats(queue)
    with pytest.raises(TypeError):
        dpm.get_pool_stats(usm_type="device")
    with pytest.raises(TypeError):
        dpm.get_pool_stats(object(), "device")
    with pytest.raises(ValueError):
        dpm.get_pool_stats(queue, "managed")


def test_aligned_allocation_bypasses_pool(queue, caching):
    used = dpm.get_pool_stats()["used_bytes"]
    m = dpm.MemoryUSMDevice(_LARGE, alignment=4096, queue=queue)
    assert m._pointer % 4096 == 0
    assert dpm.get_pool_stats()["used_bytes"] == used


@pytest.mark.parametrize("alignment", [8, 64, 512])
@pytest.mark.parametrize("nbytes", [_SMALL, _LARGE])
def test_small_alignment_is_pooled(queue, caching, alignment, nbytes):
    m = dpm.MemoryUSMDevice(nbytes, alignment=alignment, queue=queue)
    assert _is_pooled(m)
    assert m._pointer % alignment == 0


def test_cache_limit(queue, caching):
    assert dpm.get_cache_limit() is None
    dpm.empty_cache()
    cached = dpm.get_pool_stats()["cached_bytes"]
    m = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    del m
    assert dpm.get_pool_stats()["cached_bytes"] >= cached + _LARGE

    dpm.set_cache_limit(0)
    assert dpm.get_cache_limit() == 0
    assert dpm.get_pool_stats()["cached_bytes"] == cached
    used = dpm.get_pool_stats()["used_bytes"]
    m = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    # allocated outside the pool
    assert dpm.get_pool_stats()["used_bytes"] == used
    del m
    assert dpm.get_pool_stats()["cached_bytes"] == cached

    dpm.set_cache_limit(cached + 1024)
    assert dpm.get_cache_limit() == cached + 1024
    m = dpm.MemoryUSMDevice(_LARGE, queue=queue)
    del m
    assert dpm.get_pool_stats()["cached_bytes"] == cached


@pytest.fixture
def max_split_size():
    """Restores the maximal split size after the test."""
    nbytes = dpm.get_max_split_size()
    yield
    dpm.set_max_split_size(nbytes)


def test_max_split_size(queue, caching, max_split_size):
    MiB = 1024 * 1024
    assert dpm.get_max_split_size() is None
    dpm.set_max_split_size(4 * MiB)
    assert dpm.get_max_split_size() == 4 * MiB

    dpm.empty_cache()
    # a multiple of 2 MiB, so that it is the whole of its allocation
    big = dpm.MemoryUSMDevice(16 * MiB, queue=queue)
    ptr = big._pointer
    del big
    # smaller than the limit
    m = dpm.MemoryUSMDevice(3 * MiB + 17, queue=queue)
    assert m._pointer != ptr
    del m
    # more than 1 MiB smaller than the block
    m = dpm.MemoryUSMDevice(8 * MiB + 17, queue=queue)
    assert m._pointer != ptr
    del m
    # used whole
    m = dpm.MemoryUSMDevice(15 * MiB + 600 * 1024, queue=queue)
    assert m._pointer == ptr
    del m

    # a new allocation of at least the limit is not split either
    dpm.empty_cache()
    # remainders of blocks still in use stay cached
    cached = dpm.get_pool_stats(queue, "device")["cached_bytes"]
    m = dpm.MemoryUSMDevice(8 * MiB + 17, queue=queue)
    assert dpm.get_pool_stats(queue, "device")["cached_bytes"] == cached
    del m

    dpm.set_max_split_size(None)
    assert dpm.get_max_split_size() is None
    dpm.empty_cache()
    big = dpm.MemoryUSMDevice(16 * MiB, queue=queue)
    ptr = big._pointer
    del big
    m = dpm.MemoryUSMDevice(3 * MiB + 17, queue=queue)
    assert m._pointer == ptr


def test_set_max_split_size_validation(max_split_size):
    with pytest.raises(ValueError):
        dpm.set_max_split_size(1024 * 1024)
    with pytest.raises(ValueError):
        dpm.set_max_split_size(-1)
    with pytest.raises(TypeError):
        dpm.set_max_split_size("1")


def test_set_cache_limit_validation():
    with pytest.raises(ValueError):
        dpm.set_cache_limit(-1)
    with pytest.raises(TypeError):
        dpm.set_cache_limit("1")


def _long_work(queue, m, count=8):
    """Submits work on ``m`` that outlasts the keep-alive kernel."""
    # compiles the keep-alive kernel
    queue.keep_args_alive(()).wait()
    ev = None
    for _ in range(count):
        ev = queue.memset_async(m, 0, m.nbytes, [ev] if ev else [])
    return ev


def test_released_block_waits_for_its_uses(queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=queue)
    ptr = m._pointer
    gate = queue.keep_args_alive((m,), [_long_work(queue, m)])
    del m
    assert dpm.get_pool_stats()["pending_bytes"] >= n
    m2 = dpm.MemoryUSMDevice(n, queue=queue)
    # the block may be reused once the work completes
    if gate.execution_status != dpctl.event_status_type.complete:
        assert m2._pointer != ptr
    gate.wait()
    m3 = dpm.MemoryUSMDevice(n, queue=queue)
    assert ptr in (m2._pointer, m3._pointer)
    del m2, m3
    assert dpm.get_pool_stats()["pending_bytes"] == 0


@pytest.fixture
def in_order_queue(queue):
    """The cached in-order queue sharing the context of ``queue``."""
    return dpctl.get_device_cached_in_order_queue(
        (queue.sycl_context, queue.sycl_device)
    )


def _fill(queue, m, value, count=8):
    """Submits ``count`` fills of ``m`` with ``value``."""
    ev = None
    for _ in range(count):
        ev = queue.memset_async(m, value, m.nbytes, [ev] if ev else None)
    return ev


def test_in_order_queue_owns_device_blocks(queue, in_order_queue, caching):
    m = dpm.MemoryUSMDevice(_SMALL, queue=in_order_queue)
    assert _is_owned_by(m, in_order_queue)
    assert not _is_owned_by(m, queue)
    other = dpctl.SyclQueue(
        in_order_queue.sycl_context,
        in_order_queue.sycl_device,
        property="in_order",
    )
    assert not _is_owned_by(m, other)
    assert not _is_owned_by(dpm.MemoryUSMDevice(_SMALL, queue=queue), queue)
    assert not _is_owned_by(dpm.MemoryUSMDevice(_SMALL, queue=other), queue)
    assert _is_owned_by(dpm.MemoryUSMDevice(_SMALL, queue=other), other)


@pytest.mark.parametrize("cls", [dpm.MemoryUSMShared, dpm.MemoryUSMHost])
def test_in_order_queue_does_not_own_other_blocks(cls, in_order_queue, caching):
    skip_if_usm_unsupported(cls, in_order_queue)
    m = cls(_SMALL, queue=in_order_queue)
    assert not _is_owned_by(m, in_order_queue)


def test_owned_block_is_reused_while_in_use(in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    ptr = m._pointer
    ev = _fill(in_order_queue, m, 1)
    del m
    m2 = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    assert m2._pointer == ptr
    ev.wait()


def test_owned_block_reuse_is_ordered(in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    ptr = m._pointer
    _fill(in_order_queue, m, 1)
    del m
    m2 = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    assert m2._pointer == ptr
    in_order_queue.memset_async(m2, 2, n)
    host = m2.copy_to_host()
    assert (host == 2).all()


def test_owned_block_is_fenced_for_other_queues(queue, in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    ptr = m._pointer
    _fill(in_order_queue, m, 1)
    del m
    m2 = dpm.MemoryUSMDevice(n, queue=queue)
    assert m2._pointer != ptr
    in_order_queue.wait()
    m3 = dpm.MemoryUSMDevice(n, queue=queue)
    assert m3._pointer == ptr
    assert not _is_owned_by(m3, in_order_queue)


def test_empty_cache_frees_owned_blocks(in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    _fill(in_order_queue, m, 1)
    reserved = dpm.get_pool_stats()["reserved_bytes"]
    del m
    assert dpm.get_pool_stats()["cached_bytes"] >= n
    dpm.empty_cache()
    stats = dpm.get_pool_stats()
    assert stats["reserved_bytes"] <= reserved - n
    assert stats["pending_bytes"] == 0


def test_cache_limit_fences_owned_blocks(in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    _fill(in_order_queue, m, 1)
    reserved = dpm.get_pool_stats()["reserved_bytes"]
    dpm.set_cache_limit(0)
    del m
    # not freed while the fills may still use it
    assert dpm.get_pool_stats()["pending_bytes"] >= n
    in_order_queue.wait()
    dpm.empty_cache()
    stats = dpm.get_pool_stats()
    assert stats["pending_bytes"] == 0
    assert stats["reserved_bytes"] <= reserved - n


def test_empty_cache_waits_for_blocks_fenced_earlier(in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    _fill(in_order_queue, m, 1, count=64)
    reserved = dpm.get_pool_stats()["reserved_bytes"]
    dpm.set_cache_limit(0)
    # fenced on release
    del m
    dpm.empty_cache()
    stats = dpm.get_pool_stats()
    assert stats["pending_bytes"] == 0
    assert stats["reserved_bytes"] <= reserved - n


def test_owned_block_with_other_uses_over_cache_limit(
    queue, in_order_queue, caching
):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    queue.keep_args_alive(()).wait()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    reserved = dpm.get_pool_stats()["reserved_bytes"]
    gate = queue.keep_args_alive((m,), [_fill(queue, m, 1)])
    dpm.set_cache_limit(0)
    # released while used on the other queue, then fenced on its owner once
    # that use completes, as the cache is over its limit
    del m
    gate.wait()
    dpm.empty_cache()
    in_order_queue.wait()
    dpm.empty_cache()
    stats = dpm.get_pool_stats()
    assert stats["pending_bytes"] == 0
    assert stats["reserved_bytes"] <= reserved - n


def test_owned_blocks_across_threads(in_order_queue, caching):
    import threading

    n = 256 * 1024 + 17
    errors = []

    def work(value):
        try:
            for _ in range(40):
                m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
                _fill(in_order_queue, m, value, count=2)
                if not (m.copy_to_host() == value).all():
                    errors.append(value)
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=work, args=(v,)) for v in range(1, 9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_keep_args_alive_submits_nothing_for_owned_blocks(
    in_order_queue, caching
):
    n = 48 * 1024 * 1024 + 17
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    in_order_queue.keep_args_alive(()).wait()
    ev = _fill(in_order_queue, m, 1)
    ref = sys.getrefcount(m)
    gate = in_order_queue.keep_args_alive((m,), [ev])
    # a kernel would be queued behind the fills
    assert gate.execution_status == dpctl.event_status_type.complete
    assert in_order_queue.keep_args_alive(m).execution_status == (
        dpctl.event_status_type.complete
    )
    assert sys.getrefcount(m) == ref
    ev.wait()


def test_keep_args_alive_marks_owned_blocks_with_others(
    queue, in_order_queue, caching
):
    n = 48 * 1024 * 1024 + 17
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    in_order_queue.keep_args_alive(()).wait()
    queue.keep_args_alive(()).wait()
    other = object()
    ref_other = sys.getrefcount(other)
    _stop_deferred_release_watcher()
    try:
        ev = _fill(in_order_queue, m, 1)
        complete = dpctl.event_status_type.complete
        gate = in_order_queue.keep_args_alive((m, other))
        assert sys.getrefcount(other) == ref_other + 1
        # no arguments still give a kernel after the queue's work
        empty = in_order_queue.keep_args_alive(())
        statuses = (gate.execution_status, empty.execution_status)
        # both are ordered after the fills
        if ev.execution_status != complete:
            assert complete not in statuses
        # a use on another queue is recorded, not covered
        ptr = m._pointer
        other_gate = queue.keep_args_alive((m,), [ev])
        del m
        m2 = dpm.MemoryUSMDevice(n, queue=in_order_queue)
        if other_gate.execution_status != dpctl.event_status_type.complete:
            assert m2._pointer != ptr
        gate.wait()
        empty.wait()
        other_gate.wait()
    finally:
        _start_deferred_release_watcher()
    _drain_deferred_releases()
    assert sys.getrefcount(other) == ref_other


def test_record_queue_fences_released_block(queue, caching):
    n = 48 * 1024 * 1024 + 17
    other = dpctl.SyclQueue(queue.sycl_context, queue.sycl_device)
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=queue)
    ptr = m._pointer
    other.memset_async(m, 0, n).wait()
    ev = _fill(other, m, 1)
    assert m.record_queue(other)
    del m
    m2 = dpm.MemoryUSMDevice(n, queue=queue)
    if ev.execution_status != dpctl.event_status_type.complete:
        assert m2._pointer != ptr
    other.wait()
    m3 = dpm.MemoryUSMDevice(n, queue=queue)
    assert ptr in (m2._pointer, m3._pointer)


def test_record_queue_on_owned_block(queue, in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    ptr = m._pointer
    queue.memset_async(m, 0, n).wait()
    ev = _fill(queue, m, 1)
    assert m.record_queue(queue)
    # the owner needs no record
    assert m.record_queue(in_order_queue)
    del m
    m2 = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    if ev.execution_status != dpctl.event_status_type.complete:
        assert m2._pointer != ptr
    queue.wait()
    m3 = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    reused = m2 if m2._pointer == ptr else m3
    assert reused._pointer == ptr
    assert _is_owned_by(reused, in_order_queue)


def test_record_queue_of_owner_keeps_reuse(in_order_queue, caching):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    ptr = m._pointer
    _fill(in_order_queue, m, 1)
    assert m.record_queue(in_order_queue)
    del m
    m2 = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    assert m2._pointer == ptr
    in_order_queue.wait()


def test_record_queue_outside_pool(queue):
    m = dpm.MemoryUSMDevice(_SMALL, queue=queue, alignment=4096)
    assert not _is_pooled(m)
    assert not m.record_queue(queue)
    with pytest.raises(TypeError):
        m.record_queue(None)


class _Carrier:
    """Carries a dpctl.memory object as ``usm_data``, as arrays do."""

    def __init__(self, mem):
        self.usm_data = mem


class _InterfaceOnly:
    """Exposes ``__sycl_usm_array_interface__`` for memory it does not
    hold."""

    def __init__(self, mem, offset=0):
        self._iface = {
            "data": (mem._pointer + offset, True),
            "shape": (mem.nbytes - offset,),
            "strides": None,
            "typestr": "|u1",
            "version": 1,
            "syclobj": mem.sycl_queue,
        }

    @property
    def __sycl_usm_array_interface__(self):
        return self._iface


def _assert_recorded_not_held(queue, make_arg):
    """``keep_args_alive`` on the object ``make_arg(m)`` neither holds it nor
    lets the pool reuse ``m`` before the marker completes."""
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    queue.keep_args_alive(()).wait()
    m = dpm.MemoryUSMDevice(n, queue=queue)
    ptr = m._pointer
    arg = make_arg(m)
    ref = sys.getrefcount(arg)
    _stop_deferred_release_watcher()
    try:
        gate = queue.keep_args_alive((arg,), [_fill(queue, m, 1)])
        assert sys.getrefcount(arg) == ref
        del arg, m
        m2 = dpm.MemoryUSMDevice(n, queue=queue)
        if gate.execution_status != dpctl.event_status_type.complete:
            assert m2._pointer != ptr
        gate.wait()
    finally:
        _start_deferred_release_watcher()


def test_keep_args_alive_records_usm_data(queue, caching):
    _assert_recorded_not_held(queue, _Carrier)


def test_keep_args_alive_records_interface_pointer(queue, caching):
    _assert_recorded_not_held(queue, lambda m: _InterfaceOnly(m, 4096))


def test_keep_args_alive_holds_carriers_of_other_memory(queue, caching):
    m = dpm.MemoryUSMDevice(_SMALL, queue=queue, alignment=4096)
    assert not _is_pooled(m)
    args = (_Carrier(m), _InterfaceOnly(m))
    ref = sys.getrefcount(args)
    _stop_deferred_release_watcher()
    try:
        queue.keep_args_alive(args).wait()
        assert sys.getrefcount(args) == ref + 1
    finally:
        _start_deferred_release_watcher()
    _drain_deferred_releases()
    assert sys.getrefcount(args) == ref


def test_keep_args_alive_skips_carriers_of_owned_blocks(
    in_order_queue, caching
):
    m = dpm.MemoryUSMDevice(_SMALL, queue=in_order_queue)
    ev = in_order_queue.keep_args_alive(
        (_Carrier(m), _InterfaceOnly(m, 512), m)
    )
    assert ev.execution_status == dpctl.event_status_type.complete


@pytest.fixture
def pending_limit():
    """Restores the pending limit after the test."""
    ratio, floor, headroom = _get_pending_limit()
    yield
    _set_pending_limit(
        ratio=ratio, floor=-1 if floor is None else floor, headroom=headroom
    )


def _pending_block(queue, cls=dpm.MemoryUSMDevice, count=8):
    """A pointer to a block released while work recorded on it is queued, and
    the event that work completes with."""
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    queue.keep_args_alive(()).wait()
    m = cls(n, queue=queue)
    ptr = m._pointer
    gate = queue.keep_args_alive((m,), [_fill(queue, m, 1, count=count)])
    del m
    return n, ptr, gate


def test_pending_limit_waits_for_oldest_block(queue, caching, pending_limit):
    _set_pending_limit(ratio=0, floor=0)
    n, ptr, gate = _pending_block(queue)
    m = dpm.MemoryUSMDevice(n, queue=queue)
    assert gate.execution_status == dpctl.event_status_type.complete
    assert m._pointer == ptr


def test_no_pending_limit_allocates_more(queue, caching, pending_limit):
    _set_pending_limit(ratio=-1)
    n, ptr, gate = _pending_block(queue)
    m = dpm.MemoryUSMDevice(n, queue=queue)
    if gate.execution_status != dpctl.event_status_type.complete:
        assert m._pointer != ptr
    gate.wait()


def test_pending_limit_covers_owned_allocations(
    queue, in_order_queue, caching, pending_limit
):
    _set_pending_limit(ratio=0, floor=0)
    n, ptr, gate = _pending_block(queue)
    m = dpm.MemoryUSMDevice(n, queue=in_order_queue)
    assert gate.execution_status == dpctl.event_status_type.complete
    assert m._pointer == ptr


def test_pending_limit_bounds_blocks_fenced_for_other_queues(
    in_order_queue, caching, pending_limit
):
    _set_pending_limit(ratio=0, floor=0)
    other = dpctl.SyclQueue(
        in_order_queue.sycl_context,
        in_order_queue.sycl_device,
        property="in_order",
    )
    dpm.empty_cache()
    reserved = dpm.get_pool_stats(in_order_queue, "device")["reserved_bytes"]
    dpm.reset_peak_pool_stats()
    for _ in range(20):
        # each queue's request fences the block the other just released
        for q in (in_order_queue, other):
            m = dpm.MemoryUSMDevice(_LARGE, queue=q)
            _fill(q, m, 1, count=4)
            del m
    in_order_queue.wait()
    other.wait()
    peak = dpm.get_pool_stats(in_order_queue, "device")["peak_reserved_bytes"]
    # a 20 MiB allocation for each queue
    assert peak - reserved <= 2 * 20 * 1024 * 1024


def test_pending_limit_covers_shared_memory_on_in_order_queues(
    in_order_queue, caching, pending_limit
):
    skip_if_usm_unsupported(dpm.MemoryUSMShared, in_order_queue)
    _set_pending_limit(ratio=0, floor=0)
    n, ptr, gate = _pending_block(in_order_queue, cls=dpm.MemoryUSMShared)
    m = dpm.MemoryUSMShared(n, queue=in_order_queue)
    assert gate.execution_status == dpctl.event_status_type.complete
    assert m._pointer == ptr


def test_pending_limit_headroom(queue, caching, pending_limit):
    # only the device memory term can be exceeded
    _set_pending_limit(ratio=1e18, floor=0, headroom=1e-12)
    n, ptr, gate = _pending_block(queue)
    m = dpm.MemoryUSMDevice(n, queue=queue)
    assert gate.execution_status == dpctl.event_status_type.complete
    assert m._pointer == ptr
    del m
    _set_pending_limit(headroom=-1)
    n, ptr, gate = _pending_block(queue)
    m = dpm.MemoryUSMDevice(n, queue=queue)
    if gate.execution_status != dpctl.event_status_type.complete:
        assert m._pointer != ptr
    gate.wait()


def test_pending_floor_default_depends_on_device(queue, caching, pending_limit):
    # 128 MiB for CPU devices, 512 MiB for others
    _set_pending_limit(ratio=0, floor=-1, headroom=-1)
    n = 200 * 1024 * 1024
    dpm.empty_cache()
    queue.keep_args_alive(()).wait()
    m = dpm.MemoryUSMDevice(n, queue=queue)
    ptr = m._pointer
    gate = queue.keep_args_alive((m,), [_fill(queue, m, 1)])
    del m
    m = dpm.MemoryUSMDevice(n, queue=queue)
    if queue.sycl_device.is_cpu:
        assert gate.execution_status == dpctl.event_status_type.complete
        assert m._pointer == ptr
    elif gate.execution_status != dpctl.event_status_type.complete:
        assert m._pointer != ptr
    gate.wait()


def test_pending_limit_validation(pending_limit):
    _set_pending_limit(ratio=1.5, floor=1024, headroom=0.25)
    assert _get_pending_limit() == (1.5, 1024, 0.25)
    _set_pending_limit(ratio=-1)
    assert _get_pending_limit() == (-1.0, 1024, 0.25)
    _set_pending_limit(floor=-1)
    assert _get_pending_limit()[1] is None


@pytest.fixture
def gc_threshold():
    """Restores the garbage collection threshold after the test."""
    from dpctl.memory._memory import _get_gc_threshold, _set_gc_threshold

    fraction = _get_gc_threshold()
    yield _set_gc_threshold
    _set_gc_threshold(fraction)


def test_gc_threshold_frees_oldest_cached(queue, caching, gc_threshold):
    n = 48 * 1024 * 1024 + 17
    dpm.empty_cache()
    old = dpm.MemoryUSMDevice(n, queue=queue)
    del old
    keep = dpm.MemoryUSMDevice(2 * n, queue=queue)
    del keep
    cached = dpm.get_pool_stats()["cached_bytes"]
    gc_threshold(1e-9)
    m = dpm.MemoryUSMDevice(3 * n, queue=queue)
    # both cached allocations were freed, oldest first, before allocating
    assert dpm.get_pool_stats()["cached_bytes"] <= cached - 3 * n
    assert m.nbytes == 3 * n


def test_gc_threshold_frees_oldest_across_pools(queue, caching, gc_threshold):
    skip_if_usm_unsupported(dpm.MemoryUSMShared, queue)
    n = 48 * 1024 * 1024
    dpm.empty_cache()
    old = dpm.MemoryUSMShared(n, queue=queue)
    del old
    recent = dpm.MemoryUSMDevice(n, queue=queue)
    del recent
    device = dpm.get_pool_stats(queue, "device")["reserved_bytes"]
    shared = dpm.get_pool_stats(queue, "shared")["reserved_bytes"]
    # the next allocation exceeds the threshold by half of either cached one
    gc_threshold(
        (device + shared + 1.5 * n) / queue.sycl_device.global_mem_size
    )
    m = dpm.MemoryUSMDevice(2 * n, queue=queue)
    assert dpm.get_pool_stats(queue, "shared")["reserved_bytes"] == shared - n
    assert (
        dpm.get_pool_stats(queue, "device")["reserved_bytes"] == device + 2 * n
    )
    del m


def test_gc_threshold_frees_completed_released(queue, caching, gc_threshold):
    skip_if_usm_unsupported(dpm.MemoryUSMShared, queue)
    n = 48 * 1024 * 1024
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=queue)
    gate = queue.keep_args_alive((m,), [_fill(queue, m, 1)])
    del m
    gate.wait()
    reserved = dpm.get_pool_stats(queue, "device")["reserved_bytes"]
    gc_threshold(1e-9)
    # from another pool, so that only the collection reuses the released block
    s = dpm.MemoryUSMShared(n, queue=queue)
    assert dpm.get_pool_stats(queue, "device")["reserved_bytes"] == reserved - n
    del s


def test_pooled_memory_is_not_held(queue, caching):
    # the view checks that the pointer is reported as USM-device
    skip_if_usm_types_not_reported(queue)
    m = dpm.MemoryUSMDevice(_SMALL, queue=queue)
    view = dpm.MemoryUSMDevice(m)
    assert _is_pooled(m) and _is_pooled(view)
    other = object()
    refs = [sys.getrefcount(x) for x in (m, view, other)]
    _stop_deferred_release_watcher()
    try:
        queue.keep_args_alive((m, view, other)).wait()
        queue.keep_args_alive(m).wait()
        assert [sys.getrefcount(x) for x in (m, view, other)] == [
            refs[0],
            refs[1],
            refs[2] + 1,
        ]
    finally:
        _start_deferred_release_watcher()


def test_aligned_memory_is_held(queue, caching):
    m = dpm.MemoryUSMDevice(_SMALL, alignment=4096, queue=queue)
    assert not _is_pooled(m)
    refs = sys.getrefcount(m)
    _stop_deferred_release_watcher()
    try:
        queue.keep_args_alive((m,)).wait()
        assert sys.getrefcount(m) == refs + 1
        _drain_deferred_releases()
        assert sys.getrefcount(m) == refs
    finally:
        _start_deferred_release_watcher()


class _Released:
    def __init__(self, log):
        self.log = log

    def __del__(self):
        self.log.append(True)


@pytest.fixture
def no_fail_fast():
    """Lets allocations larger than the device memory wait, so that they can
    stand for allocations that fail for want of memory."""
    flag = _get_fail_fast()
    _set_fail_fast(False)
    yield
    _set_fail_fast(flag)


def test_failed_allocation_releases_held_objects(queue, caching, no_fail_fast):
    _stop_deferred_release_watcher()
    try:
        # compiles the marker kernel, so that the work below outlasts it
        queue.keep_args_alive(()).wait()
        log = []
        n = 64 * 1024 * 1024
        m = dpm.MemoryUSMDevice(n, queue=queue)
        ev = None
        for _ in range(8):
            ev = queue.memset_async(m, 0, n, [ev] if ev else [])
        queue.keep_args_alive((m, _Released(log)), [ev])
        failed = dpm.get_pool_stats()["num_failed_allocations"]
        with pytest.raises(dpm.USMAllocationError, match="reserved"):
            dpm.MemoryUSMDevice(1 << 62, queue=queue)
        assert log
        assert dpm.get_pool_stats()["num_failed_allocations"] > failed
    finally:
        _start_deferred_release_watcher()


def test_failed_allocation_waits_for_released_blocks(
    queue, caching, no_fail_fast
):
    n = 40 * 1024 * 1024 + 17
    dpm.empty_cache()
    m = dpm.MemoryUSMDevice(n, queue=queue)
    gate = queue.keep_args_alive((m,), [_long_work(queue, m, 32)])
    del m
    assert dpm.get_pool_stats(queue, "device")["pending_bytes"] >= n
    with pytest.raises(dpm.USMAllocationError):
        dpm.MemoryUSMDevice(1 << 62, queue=queue)
    assert gate.execution_status == dpctl.event_status_type.complete
    assert dpm.get_pool_stats(queue, "device")["pending_bytes"] == 0


def _queue_on_other_device(queue):
    for d in dpctl.get_devices():
        if d != queue.sycl_device:
            try:
                return dpctl.SyclQueue(d)
            except dpctl.SyclQueueCreationError:
                pass
    pytest.skip("No second device")


def test_failed_allocation_waits_only_for_its_device(queue, no_fail_fast):
    other_q = _queue_on_other_device(queue)
    _stop_deferred_release_watcher()
    try:
        m = dpm.MemoryUSMDevice(64 * 1024 * 1024, queue=other_q)
        log = []
        other_q.keep_args_alive(
            (m, _Released(log)), [_long_work(other_q, m, 32)]
        )
        with pytest.raises(dpm.USMAllocationError):
            dpm.MemoryUSMDevice(1 << 62, queue=queue)
        # a host allocation would wait for it too, but a host allocation that
        # fails aborts the process with some SYCL runtimes
        assert not log
    finally:
        _start_deferred_release_watcher()


def test_allocation_exceeding_device_memory_fails_fast(queue, caching):
    assert _get_fail_fast()
    complete = dpctl.event_status_type.complete
    # more work each time it completes too soon to tell
    for count in (64, 512, 4096):
        n, ptr, gate = _pending_block(queue, count=count)
        with pytest.raises(dpm.USMAllocationError):
            dpm.MemoryUSMDevice(
                2 * queue.sycl_device.global_mem_size, queue=queue
            )
        pending = gate.execution_status != complete
        gate.wait()
        if pending:
            return
    pytest.skip("The work completed too soon to tell whether it was waited for")


def test_allocation_of_max_size(queue):
    # rounding it up to 2 MiB exceeds the maximal allocation size
    n = queue.sycl_device.max_mem_alloc_size
    if n > queue.sycl_device.global_mem_size:
        pytest.skip("The maximal allocation size exceeds the device memory")
    if n % (2 * 1024 * 1024) == 0:
        pytest.skip("The maximal allocation size is a multiple of 2 MiB")
    limit = dpm.get_cache_limit()
    try:
        dpm.set_cache_limit(0)
        try:
            dpm.MemoryUSMDevice(n, queue=queue)
        except dpm.USMAllocationError:
            pytest.skip("The maximal allocation size could not be allocated")
        dpm.set_cache_limit(None)
        m = dpm.MemoryUSMDevice(n, queue=queue)
        assert _is_pooled(m)
        del m
    finally:
        dpm.set_cache_limit(limit)
        dpm.empty_cache()


def _run_python(script, env=None):
    """Runs ``script`` with the pool settings in ``env`` only."""
    env = {
        **{
            k: v
            for k, v in os.environ.items()
            if not k.startswith("DPCTL_USM_POOL")
        },
        **(env or {}),
    }
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout.strip()
    if out.startswith("skip"):
        pytest.skip(out)
    return out


def test_env_var_disables_caching():
    env = {"DPCTL_USM_POOL": "0"}
    out = _run_python(
        """
        import dpctl.memory as dpm
        print(dpm.get_cache_limit())
        """,
        env=env,
    )
    assert out == "0"


@pytest.mark.parametrize(
    "env, expected",
    [({}, "3 50"), ({"DPCTL_USM_POOL_MAX_SPLIT_SIZE": str(20 << 20)}, "13 58")],
    ids=["shared", "max-split-size"],
)
def test_mid_size_blocks_share_allocations(env, expected):
    out = _run_python(
        """
        import dpctl
        import dpctl.memory as dpm
        try:
            q = dpctl.SyclQueue()
        except dpctl.SyclQueueCreationError:
            print("skip: no default queue")
            raise SystemExit(0)
        MiB = 1024 * 1024
        live = [dpm.MemoryUSMDevice(10 * MiB, queue=q)]
        live += [dpm.MemoryUSMDevice(3 * MiB, queue=q) for _ in range(12)]
        stats = dpm.get_pool_stats(q, "device")
        print(stats["num_allocations"], stats["reserved_bytes"] // MiB)
        """,
        env=env,
    )
    assert out == expected


def test_exit_with_cached_and_live_blocks():
    out = _run_python("""
        import dpctl
        import dpctl.memory as dpm
        try:
            q = dpctl.SyclQueue()
        except dpctl.SyclQueueCreationError:
            print("skip: no default queue")
            raise SystemExit(0)
        if not q.sycl_device.has_aspect_usm_shared_allocations:
            print("skip: no shared USM")
            raise SystemExit(0)
        dpm.set_cache_limit(None)
        live = [dpm.MemoryUSMDevice(1024 * i + 1, queue=q) for i in range(8)]
        for i in range(8):
            dpm.MemoryUSMShared(4096 * i + 1, queue=q)
        print(dpm.get_pool_stats()["cached_bytes"] > 0)
        """)
    assert out == "True"


def test_unused_pool_is_dropped():
    out = _run_python("""
        import dpctl
        import dpctl.memory as dpm
        from dpctl.memory._memory import _pool_count
        try:
            q = dpctl.SyclQueue()
        except dpctl.SyclQueueCreationError:
            print("skip: no default queue")
            raise SystemExit(0)
        if not q.sycl_device.has_aspect_usm_shared_allocations:
            print("skip: no shared USM")
            raise SystemExit(0)
        dpm.set_cache_limit(None)
        m = dpm.MemoryUSMShared(1024, queue=q)
        counts = [_pool_count()]
        dpm.empty_cache()
        counts.append(_pool_count())
        del m
        dpm.empty_cache()
        counts.append(_pool_count())
        print(counts)
        """)
    assert out == "[1, 1, 0]"


def test_memory_is_held_when_not_caching():
    env = {"DPCTL_USM_POOL": "0"}
    out = _run_python(
        """
        import sys
        import dpctl
        import dpctl.memory as dpm
        try:
            q = dpctl.SyclQueue()
        except dpctl.SyclQueueCreationError:
            print("skip: no default queue")
            raise SystemExit(0)
        from dpctl._sycl_queue import _stop_deferred_release_watcher
        from dpctl.memory._memory import _is_owned_by, _is_pooled
        m = dpm.MemoryUSMDevice(1024, queue=q)
        assert not _is_pooled(m)
        refs = sys.getrefcount(m)
        _stop_deferred_release_watcher()
        q.keep_args_alive((m,)).wait()
        print(sys.getrefcount(m) - refs)
        """,
        env=env,
    )
    assert out == "1"


@pytest.mark.parametrize(
    "env, expected",
    [
        (
            {
                "DPCTL_USM_POOL_CACHE_LIMIT": "1048576",
                "DPCTL_USM_POOL_MAX_SPLIT_SIZE": "8388608",
            },
            "1048576 8388608 []",
        ),
        (
            {
                "DPCTL_USM_POOL": "0",
                "DPCTL_USM_POOL_CACHE_LIMIT": "1048576",
            },
            "0 None []",
        ),
        (
            {
                "DPCTL_USM_POOL_CACHE_LIMIT": "-1",
                "DPCTL_USM_POOL_MAX_SPLIT_SIZE": "1MiB",
            },
            "None None ['DPCTL_USM_POOL_MAX_SPLIT_SIZE', "
            "'DPCTL_USM_POOL_CACHE_LIMIT']",
        ),
        (
            {"DPCTL_USM_POOL_CACHE_LIMIT": str(1 << 64)},
            "None None ['DPCTL_USM_POOL_CACHE_LIMIT']",
        ),
    ],
    ids=["valid", "pool-disabled", "invalid", "overflow"],
)
def test_pool_environment_variables(env, expected):
    out = _run_python(
        """
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import dpctl.memory as dpm
        names = [str(w.message).split("=")[0].split()[-1] for w in caught
                 if issubclass(w.category, RuntimeWarning)
                 and "DPCTL_USM_POOL" in str(w.message)]
        print(dpm.get_cache_limit(), dpm.get_max_split_size(), names)
        """,
        env=env,
    )
    assert out == expected


@pytest.mark.parametrize(
    "env, expected",
    [
        (
            {
                "DPCTL_USM_POOL_PENDING_RATIO": "0.5",
                "DPCTL_USM_POOL_PENDING_FLOOR": "1048576",
                "DPCTL_USM_POOL_PENDING_HEADROOM": "0.25",
            },
            "(0.5, 1048576, 0.25) []",
        ),
        (
            {
                "DPCTL_USM_POOL_PENDING_RATIO": "half",
                "DPCTL_USM_POOL_PENDING_FLOOR": "lots",
                "DPCTL_USM_POOL_PENDING_HEADROOM": "most",
            },
            "(2.0, None, 0.5) ['DPCTL_USM_POOL_PENDING_RATIO', "
            "'DPCTL_USM_POOL_PENDING_FLOOR', "
            "'DPCTL_USM_POOL_PENDING_HEADROOM']",
        ),
    ],
    ids=["valid", "invalid"],
)
def test_pending_limit_environment_variables(env, expected):
    out = _run_python(
        """
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import dpctl.memory as dpm
        names = [str(w.message).split("=")[0].split()[-1] for w in caught
                 if issubclass(w.category, RuntimeWarning)
                 and "DPCTL_USM_POOL" in str(w.message)]
        print(dpm._memory._get_pending_limit(), names)
        """,
        env=env,
    )
    assert out == expected


@pytest.mark.parametrize(
    "value, expected",
    [("0.75", "0.75 []"), ("most", "0.9 ['DPCTL_USM_POOL_GC_THRESHOLD']")],
)
def test_gc_threshold_environment_variable(value, expected):
    env = {"DPCTL_USM_POOL_GC_THRESHOLD": value}
    out = _run_python(
        """
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            import dpctl.memory as dpm
        names = [str(w.message).split("=")[0].split()[-1] for w in caught
                 if issubclass(w.category, RuntimeWarning)
                 and "DPCTL_USM_POOL" in str(w.message)]
        print(dpm._memory._get_gc_threshold(), names)
        """,
        env=env,
    )
    assert out == expected
