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
#
# distutils: language = c++
# cython: language_level=3
# cython: linetrace=True
# cython: freethreading_compatible = True

import logging
import threading
from ._sycl_context cimport SyclContext
from ._sycl_device cimport SyclDevice

__all__ = [
    "_global_device_queue_cache",
    "get_device_cached_in_order_queue",
    "get_device_cached_queue",
]

_logger = logging.getLogger(__name__)


cdef class _DeviceDefaultQueueCache:
    cdef dict __device_queue_map__
    cdef dict __device_in_order_queue_map__
    cdef object _cache_lock

    def __cinit__(self):
        self.__device_queue_map__ = {}
        self.__device_in_order_queue_map__ = {}
        self._cache_lock = threading.Lock()

    def get_or_create(self, key, in_order=False):
        """Return cached SyclQueue for given key, creating it if needed.

        The in-order queues are cached separately from the default ones.
        """
        props = "in_order" if in_order else "default"
        if (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(key[0], SyclContext)
            and isinstance(key[1], SyclDevice)
        ):
            ctx_dev = key
            q = None
        elif isinstance(key, SyclDevice):
            q = SyclQueue(key, property=props)
            ctx_dev = q.sycl_context, key
        elif isinstance(key, str):
            q = SyclQueue(key, property=props)
            ctx_dev = q.sycl_context, q.sycl_device
        else:
            raise TypeError
        queue_map = (
            self.__device_in_order_queue_map__
            if in_order
            else self.__device_queue_map__
        )
        with self._cache_lock:
            if ctx_dev in queue_map:
                return queue_map[ctx_dev]
            if q is None:
                q = SyclQueue(*ctx_dev, property=props)
            queue_map[ctx_dev] = q
            return q

    def _update_map(self, dev_queue_map, dev_in_order_queue_map):
        self.__device_queue_map__.update(dev_queue_map)
        self.__device_in_order_queue_map__.update(dev_in_order_queue_map)

    def __copy__(self):
        cdef _DeviceDefaultQueueCache _copy = _DeviceDefaultQueueCache.__new__(
            _DeviceDefaultQueueCache
        )
        # lock must be held to avoid race conditions on map state
        with self._cache_lock:
            _copy._update_map(
                self.__device_queue_map__.copy(),
                self.__device_in_order_queue_map__.copy(),
            )
        return _copy


# all threads share the same cached default
_global_device_queue_cache = _DeviceDefaultQueueCache()


cpdef object get_device_cached_queue(object key):
    """
    Returns a cached queue associated with given device.

    Args:
        key : Either a 2-tuple consisting of a :class:`dpctl.SyclContext` and
            a :class:`dpctl.SyclDevice`, or a :class:`dpctl.SyclDevice`
            instance, or a filter string identifying a device.

    Returns:
        :class:`dpctl.SyclQueue`: A cached SYCL queue associated with the
        input device.

    Raises:
        TypeError: If the input key is not one of the accepted types.

    """
    return _global_device_queue_cache.get_or_create(key)


cpdef object get_device_cached_in_order_queue(object key):
    """
    Returns a cached in-order queue associated with given device.

    The queue is distinct from the one returned by
    :func:`get_device_cached_queue` for the same key, and is the same queue
    on every call with an equivalent key.

    Args:
        key : Either a 2-tuple consisting of a :class:`dpctl.SyclContext` and
            a :class:`dpctl.SyclDevice`, or a :class:`dpctl.SyclDevice`
            instance, or a filter string identifying a device.

    Returns:
        :class:`dpctl.SyclQueue`: A cached in-order SYCL queue associated
        with the input device.

    Raises:
        TypeError: If the input key is not one of the accepted types.

    """
    return _global_device_queue_cache.get_or_create(key, in_order=True)
