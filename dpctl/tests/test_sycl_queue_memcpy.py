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

"""Defines unit test cases for the SyclQueue.memcpy."""

import weakref

import numpy as np
import pytest

import dpctl
import dpctl.memory

from .helper import skip_if_usm_unsupported


def _create_memory(q):
    nbytes = 1024
    skip_if_usm_unsupported(dpctl.memory.MemoryUSMShared, q)
    mobj = dpctl.memory.MemoryUSMShared(nbytes, queue=q)
    return mobj


def test_memcpy_copy_usm_to_usm():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    mobj1 = _create_memory(q)
    mobj2 = _create_memory(q)

    mv1 = memoryview(mobj1)
    mv2 = memoryview(mobj2)

    mv1[:3] = b"123"

    q.memcpy(mobj2, mobj1, 3)

    assert mv2[:3] == b"123"


def test_memcpy_copy_host_to_usm():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    usm_obj = _create_memory(q)

    canary = bytearray(b"123456789")
    host_obj = memoryview(canary)

    q.memcpy(usm_obj, host_obj, len(canary))

    mv2 = memoryview(usm_obj)

    assert mv2[: len(canary)] == canary


def test_memcpy_copy_usm_to_host():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    usm_obj = _create_memory(q)
    mv2 = memoryview(usm_obj)

    n = 9
    for id in range(n):
        mv2[id] = ord("a") + id

    host_obj = bytearray(b" " * n)

    q.memcpy(host_obj, usm_obj, n)

    assert host_obj == b"abcdefghi"


def test_memcpy_copy_host_to_host():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")

    src_buf = b"abcdefghijklmnopqrstuvwxyz"
    dst_buf = bytearray(len(src_buf))

    q.memcpy(dst_buf, src_buf, len(src_buf))

    assert dst_buf == src_buf


def test_2D_memcpy_copy_host_to_usm():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    usm_obj = _create_memory(q)

    n = 12
    canary = bytearray([i for i in range(n)])
    host_obj = np.frombuffer(canary, dtype=np.uint8).reshape(3, 4)

    q.memcpy(usm_obj, host_obj, len(canary))

    mv2 = memoryview(usm_obj)

    assert mv2[: len(canary)] == canary


def test_2D_memcpy_copy_usm_to_host():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    usm_obj = _create_memory(q)
    mv2 = memoryview(usm_obj)

    n = 12
    shape = (3, 4)
    for id in range(n):
        mv2[id] = id

    host_obj = np.ones(shape, dtype=np.uint8)

    q.memcpy(host_obj, usm_obj, n)

    assert np.array_equal(host_obj, np.arange(n, dtype=np.uint8).reshape(shape))


def test_memcpy_async():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")

    src_buf = b"abcdefghijklmnopqrstuvwxyz"
    n = len(src_buf)
    dst_buf = bytearray(n)
    dst_buf2 = bytearray(n)

    e = q.memcpy_async(dst_buf, src_buf, n)
    e2 = q.memcpy_async(dst_buf2, src_buf, n, [e])

    e.wait()
    e2.wait()
    assert dst_buf == src_buf
    assert dst_buf2 == src_buf


def test_memcpy_type_error():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    mobj = _create_memory(q)

    with pytest.raises(TypeError) as cm:
        q.memcpy(None, mobj, 3)
    assert "_Memory" in str(cm.value)

    with pytest.raises(TypeError) as cm:
        q.memcpy(mobj, None, 3)
    assert "_Memory" in str(cm.value)


def test_memcpy_count_exceeds_size():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    mobj = _create_memory(q)
    n = mobj.nbytes

    for dst, src in [
        (mobj, bytearray(4)),
        (bytearray(4), mobj),
        (bytearray(n + 1), mobj),
    ]:
        with pytest.raises(ValueError):
            q.memcpy(dst, src, n + 1)
        with pytest.raises(ValueError):
            q.memcpy_async(dst, src, n + 1)


def test_memcpy_releases_buffers_on_error():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    src = bytearray(4)
    dst = bytearray(4)

    # read-only destination
    with pytest.raises(BufferError):
        q.memcpy(bytes(4), src, 4)
    with pytest.raises(BufferError):
        q.memcpy_async(bytes(4), src, 4)
    # count too large
    with pytest.raises(ValueError):
        q.memcpy(dst, src, 8)
    with pytest.raises(ValueError):
        q.memcpy_async(dst, src, 8)
    # resizing fails while a buffer is exported
    src.extend(b"\0")
    dst.extend(b"\0")


@pytest.mark.parametrize("method", ["memcpy_async", "copy_async"])
def test_async_copy_keeps_host_buffers_alive(method):
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default constructor for SyclQueue failed")
    skip_if_usm_unsupported(dpctl.memory.MemoryUSMDevice, q)
    n = 32 * 1024 * 1024
    mobj = dpctl.memory.MemoryUSMDevice(n, queue=q)
    copy_async = getattr(q, method)
    complete = dpctl.event_status_type.complete

    src = np.ones(n, dtype=np.uint8)
    src_ref = weakref.ref(src)
    e = copy_async(mobj, src, n)
    del src
    # the source may only be freed once the copy has completed
    assert src_ref() is not None or e.execution_status == complete
    e.wait()

    dst = bytearray(n)
    e = copy_async(dst, mobj, n)
    try:
        dst.extend(b"\0")
    except BufferError:
        pass
    else:
        # the destination may only be resized once the copy has completed
        assert e.execution_status == complete
    e.wait()
