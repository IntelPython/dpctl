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

# coding: utf-8

import numpy as np
import pytest
import use_kernel_bundle as ukb

import dpctl
import dpctl.compiler as dpc
import dpctl.memory as dpm


def _get_queue_or_skip():
    try:
        return dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")


def _input_bundle(q):
    return dpc.get_kernel_bundle(
        q, kernel_ids=[ukb.scale_kernel_id()], state="input"
    )


def _run_scale(q, exe):
    x = np.arange(16, dtype="i4")
    mem = dpm.MemoryUSMDevice(x.nbytes, queue=q)
    mem.copy_from_host(x.view("u1"))
    ukb.scale(q, exe, mem).wait()
    res = np.empty_like(x)
    mem.copy_to_host(res.view("u1"))
    return x, res


def test_kernel_id():
    kid = ukb.scale_kernel_id()
    assert isinstance(kid, dpc.SyclKernelId)
    assert kid in dpc.get_kernel_ids()
    assert kid == ukb.scale_kernel_id()


def test_default_scale_factor():
    q = _get_queue_or_skip()
    kb = _input_bundle(q)
    assert kb.contains_specialization_constants
    assert ukb.get_scale_factor(kb) == 1
    x, res = _run_scale(q, dpc.build(kb))
    assert np.array_equal(res, x)


def test_set_scale_factor_and_build():
    q = _get_queue_or_skip()
    kb = ukb.set_scale_factor(_input_bundle(q), 3)
    assert kb.state == "input"
    assert ukb.get_scale_factor(kb) == 3
    x, res = _run_scale(q, dpc.build(kb))
    assert np.array_equal(res, 3 * x)


def test_compile_in_extension_and_link():
    q = _get_queue_or_skip()
    kid = ukb.scale_kernel_id()
    kb = ukb.set_scale_factor(_input_bundle(q), 5)
    obj = ukb.compile_bundle(kb)
    assert isinstance(obj, dpc.SyclObjectKernelBundle)
    assert obj.state == "object"
    assert ukb.object_bundle_has_kernel(obj, kid)
    assert ukb.object_bundle_has_kernel(dpc.compile(kb), kid)
    x, res = _run_scale(q, dpc.link(obj))
    assert np.array_equal(res, 5 * x)


def test_bundle_without_constant():
    q = _get_queue_or_skip()
    kb = dpc.get_kernel_bundle(q, kernel_ids=[], state="input")
    with pytest.raises(ValueError):
        ukb.set_scale_factor(kb, 2)


def test_wrong_state_raises():
    q = _get_queue_or_skip()
    kb = _input_bundle(q)
    exe = dpc.build(kb)
    mem = dpm.MemoryUSMDevice(64, queue=q)
    with pytest.raises(TypeError):
        ukb.set_scale_factor(exe, 2)
    with pytest.raises(TypeError):
        ukb.scale(q, kb, mem)
    with pytest.raises(TypeError):
        ukb.object_bundle_has_kernel(kb, ukb.scale_kernel_id())
    with pytest.raises(TypeError):
        ukb.object_bundle_has_kernel(dpc.compile(kb), "kernel")


def test_casters_allow_overloads():
    q = _get_queue_or_skip()
    kb = _input_bundle(q)
    assert ukb.get_state(kb) == "input"
    assert ukb.get_state(dpc.compile(kb)) == "object"
    assert ukb.get_state(dpc.build(kb)) == "executable"
    with pytest.raises(TypeError):
        ukb.get_state(ukb.scale_kernel_id())


def test_objects_without_ref_raise():
    q = _get_queue_or_skip()
    obj = dpc.compile(_input_bundle(q))
    mem = dpm.MemoryUSMDevice(64, queue=q)
    kid = dpc.SyclKernelId.__new__(dpc.SyclKernelId)
    with pytest.raises(ValueError):
        ukb.compile_bundle(dpc.SyclInputKernelBundle())
    with pytest.raises(ValueError):
        ukb.object_bundle_has_kernel(
            dpc.SyclObjectKernelBundle(), ukb.scale_kernel_id()
        )
    with pytest.raises(ValueError):
        ukb.object_bundle_has_kernel(obj, kid)
    with pytest.raises(ValueError):
        ukb.scale(q, dpc.SyclKernelBundle(), mem)
