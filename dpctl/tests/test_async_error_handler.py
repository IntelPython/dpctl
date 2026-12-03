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

"""Tests for the asynchronous error handler of dpctl queues and contexts."""

import logging
import pickle
import threading

import pytest

import dpctl
from dpctl._async_error_handler import (
    _get_async_error_logger,
    _raise_async_errors,
    _report_async_error,
)


def test_async_error_logger():
    logger = _get_async_error_logger()
    assert isinstance(logger, logging.Logger)
    assert logger is logging.getLogger("dpctl._async_error_handler")


def test_wait_and_throw_without_errors():
    try:
        q = dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Default queue could not be created")
    ev = q.submit_barrier()
    assert ev.wait_and_throw() is None
    assert q.wait_and_throw() is None
    assert q.throw_asynchronous() is None
    assert dpctl.SyclEvent().wait_and_throw() is None


def test_collected_errors_are_raised():
    with pytest.raises(dpctl.SyclAsyncError) as ei:
        with _raise_async_errors():
            _report_async_error(5, "first")
            _report_async_error(-1, "second")
    assert ei.value.errors == [(5, "first"), (-1, "second")]
    assert str(ei.value) == "first; second"


def test_errors_outside_collection_are_logged(caplog):
    with caplog.at_level(logging.WARNING, logger="dpctl._async_error_handler"):
        _report_async_error(3, "logged")
    assert "logged" in caplog.text


def test_nested_collection():
    with pytest.raises(dpctl.SyclAsyncError) as outer:
        with _raise_async_errors():
            _report_async_error(1, "outer")
            with pytest.raises(dpctl.SyclAsyncError) as inner:
                with _raise_async_errors():
                    _report_async_error(2, "inner")
    assert inner.value.errors == [(2, "inner")]
    assert outer.value.errors == [(1, "outer")]


def test_errors_are_logged_when_block_raises(caplog):
    with caplog.at_level(logging.WARNING, logger="dpctl._async_error_handler"):
        with pytest.raises(KeyError):
            with _raise_async_errors():
                _report_async_error(4, "pending")
                raise KeyError
    assert "pending" in caplog.text


def test_collection_is_per_thread(caplog):
    def report():
        _report_async_error(6, "other thread")

    with caplog.at_level(logging.WARNING, logger="dpctl._async_error_handler"):
        with _raise_async_errors():
            t = threading.Thread(target=report)
            t.start()
            t.join()
    assert "other thread" in caplog.text


def test_async_error_pickles():
    err = dpctl.SyclAsyncError([(7, "msg")])
    err2 = pickle.loads(pickle.dumps(err))
    assert type(err2) is dpctl.SyclAsyncError
    assert err2.errors == [(7, "msg")]
