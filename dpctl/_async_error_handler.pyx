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

# distutils: language = c++
# cython: language_level=3
# cython: linetrace=True
# cython: freethreading_compatible = True

""" Implements the asynchronous error handler of dpctl queues and contexts.
Errors reported during a ``wait_and_throw`` or ``throw_asynchronous`` call
are raised by that call as :class:`dpctl.SyclAsyncError`; others are logged
as warnings of the ``dpctl._async_error_handler`` logger.
"""

import logging
import threading

from ._backend cimport (  # noqa: E211
    DPCTLAsyncErrorHandlerSpec,
    error_handler_callback,
)

__all__ = [
    "SyclAsyncError",
    "_get_async_error_logger",
]

_logger = logging.getLogger(__name__)

# errors collected by this thread's innermost _raise_async_errors block
_collected = threading.local()


cdef extern from *:
    """
    #include "Python.h"

    static int dpctl_interpreter_is_usable(void)
    {
        if (!Py_IsInitialized()) {
            return 0;
        }
    #if PY_VERSION_HEX < 0x030D0000
        return (_Py_IsFinalizing()) ? 0 : 1;
    #else
        return (Py_IsFinalizing()) ? 0 : 1;
    #endif
    }
    """
    int dpctl_interpreter_is_usable() nogil


class SyclAsyncError(Exception):
    """
    Raised by ``wait_and_throw`` and ``throw_asynchronous`` for the SYCL
    asynchronous errors passed to the asynchronous error handler during the
    call.

    Attributes:
        errors (List[Tuple[int, str]]):
            ``(error_code, message)`` for each error. ``error_code`` is -1
            for errors that are not a ``sycl::exception``.
    """

    def __init__(self, errors):
        super().__init__(list(errors))

    @property
    def errors(self):
        return self.args[0]

    def __str__(self):
        return "; ".join(msg for _, msg in self.errors)


cdef class _raise_async_errors:
    """
    Context manager collecting the asynchronous errors reported on this
    thread inside the block, and raising them as :class:`SyclAsyncError` on
    exit. If the block raised, the errors are logged instead.
    """
    cdef object prev

    def __enter__(self):
        self.prev = getattr(_collected, "errors", None)
        _collected.errors = []
        return self

    def __exit__(self, exc_type, exc, tb):
        errors = _collected.errors
        _collected.errors = self.prev
        if not errors:
            return False
        if exc_type is None:
            raise SyclAsyncError(errors)
        for err_code, msg in errors:
            _logger.warning(
                "Asynchronous SYCL error (code %d): %s", err_code, msg
            )
        return False


def _get_async_error_logger():
    """_get_async_error_logger()

    Returns:
        logging.Logger:
            Logger that SYCL asynchronous errors are reported to.
    """
    return _logger


cdef void _async_error_handler(
    int err_code, const char *err_msg, void *user_data
) noexcept nogil:
    # the error is already in the dpctl error log, so it is fine to drop it
    # once the interpreter is finalizing
    if not dpctl_interpreter_is_usable():
        return
    with gil:
        try:
            msg = (<bytes>err_msg).decode("utf-8", "replace")
            errors = getattr(_collected, "errors", None)
            if errors is not None:
                errors.append((err_code, msg))
            else:
                _logger.warning(
                    "Asynchronous SYCL error (code %d): %s", err_code, msg
                )
        except Exception:
            pass


cdef DPCTLAsyncErrorHandlerSpec _spec
_spec.callback = <error_handler_callback *>&_async_error_handler
_spec.user_data = NULL
_spec.release = NULL


cdef const DPCTLAsyncErrorHandlerSpec *get_async_error_handler() noexcept nogil:
    return &_spec


def _report_async_error(int err_code, str err_msg):
    """
    Passes an error to the asynchronous error handler, as SYCL would.
    For testing.
    """
    cdef bytes b = err_msg.encode("utf-8")
    cdef const char *c_msg = b
    with nogil:
        _async_error_handler(err_code, c_msg, NULL)
