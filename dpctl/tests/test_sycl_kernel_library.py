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

"""Defines unit test cases for dpctl.compiler.load_kernel_library"""

import ctypes
import os
import pathlib
import shutil
import subprocess
import sys

import numpy as np
import pytest

import dpctl
import dpctl.compiler as dpc
import dpctl.memory as dpm

pytestmark = pytest.mark.unsupported_on_acpp

_SCALE_KERNEL_NAME = "__sycl_kernel_dpctl_py_test_scale"

_LIBRARY_SOURCE = """
#include <sycl/sycl.hpp>

namespace syclexp = sycl::ext::oneapi::experimental;

extern "C" SYCL_EXT_ONEAPI_FUNCTION_PROPERTY((syclexp::nd_range_kernel<1>))
void dpctl_py_test_scale(int *a, int factor)
{
    auto i = sycl::ext::oneapi::this_work_item::get_nd_item<1>()
                 .get_global_id(0);
    a[i] *= factor;
}
"""


def _build_kernel_library(d, name, source, options=()):
    """Builds a SYCL shared library ``name`` in directory ``d``, or skips."""
    src = d / "kernels.cpp"
    src.write_text(source)
    if sys.platform.startswith("linux"):
        cxx = shutil.which("icpx")
        lib = d / f"lib{name}.so"
        cmd = [cxx, "-fsycl", "-fPIC", "-shared", str(src), *options]
        cmd += ["-o", str(lib)]
    elif sys.platform == "win32":
        cxx = shutil.which("icx")
        lib = d / f"{name}.dll"
        cmd = [cxx, "-fsycl", "/LD", str(src), *options, f"/Fe{lib}"]
    else:
        pytest.skip("Building the test kernel library is not set up here")
    if cxx is None:
        pytest.skip("No compiler is available to build the test kernel library")
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=d)
    if res.returncode != 0:
        pytest.skip(f"Could not build the test kernel library: {res.stderr}")
    return lib


@pytest.fixture(scope="module")
def kernel_library(tmp_path_factory):
    # a non-ASCII directory name
    d = tmp_path_factory.mktemp("kernel_library") / "\u044f\u0434\u0440\u0430"
    d.mkdir()
    return _build_kernel_library(d, "dpctl_test_kernels", _LIBRARY_SOURCE)


def _get_queue_or_skip():
    try:
        return dpctl.SyclQueue()
    except dpctl.SyclQueueCreationError:
        pytest.skip("Could not create default queue")


def test_load_kernel_library(kernel_library):
    kids = dpc.load_kernel_library(kernel_library)
    assert isinstance(kids, tuple)
    assert all(isinstance(kid, dpc.SyclKernelId) for kid in kids)
    assert _SCALE_KERNEL_NAME in [kid.name for kid in kids]
    assert set(kids) <= set(dpc.get_kernel_ids())
    assert set(dpc.load_kernel_library(str(kernel_library))) == set(kids)


def test_load_kernel_library_path_forms(kernel_library, monkeypatch):
    kids = set(dpc.load_kernel_library(kernel_library))
    assert set(dpc.load_kernel_library(kernel_library.as_posix())) == kids
    monkeypatch.chdir(kernel_library.parent.parent)
    rel = os.path.join(kernel_library.parent.name, kernel_library.name)
    assert set(dpc.load_kernel_library(rel)) == kids


def test_kernel_library_dependency_kernel_ids(tmp_path_factory):
    if not sys.platform.startswith("linux"):
        pytest.skip("Linking the test kernel libraries is only set up on Linux")
    d = tmp_path_factory.mktemp("dependent_kernel_libraries")
    dep_src = _LIBRARY_SOURCE.replace(
        "dpctl_py_test_scale", "dpctl_py_test_dep"
    )
    main_src = _LIBRARY_SOURCE.replace(
        "dpctl_py_test_scale", "dpctl_py_test_main"
    )
    (d / "dep").mkdir()
    (d / "main").mkdir()
    dep = _build_kernel_library(d / "dep", "dpctl_test_dep", dep_src)
    main = _build_kernel_library(
        d / "main",
        "dpctl_test_main",
        main_src,
        [f"-L{dep.parent}", "-ldpctl_test_dep", f"-Wl,-rpath,{dep.parent}"],
    )
    names = {k.name for k in dpc.load_kernel_library(main)}
    assert names == {
        "__sycl_kernel_dpctl_py_test_main",
        "__sycl_kernel_dpctl_py_test_dep",
    }
    assert dpc.load_kernel_library(dep) == ()


def test_submit_kernel_from_library(kernel_library):
    q = _get_queue_or_skip()
    kids = dpc.load_kernel_library(kernel_library)
    kid = next(kid for kid in kids if kid.name == _SCALE_KERNEL_NAME)
    assert dpc.is_compatible([kid], q.sycl_device)
    kb = dpc.get_kernel_bundle(q, kernel_ids=kids)
    assert kb.has_kernel(kid, q.sycl_device)
    krn = kb.get_kernel(kid)
    x = np.arange(16, dtype="i4")
    mem = dpm.MemoryUSMDevice(x.nbytes, queue=q)
    mem.copy_from_host(x.view("u1"))
    q.submit(krn, [mem, ctypes.c_int(3)], [x.size], [4]).wait()
    res = np.empty_like(x)
    mem.copy_to_host(res.view("u1"))
    assert np.array_equal(res, 3 * x)


def test_load_kernel_library_invalid(tmp_path):
    with pytest.raises(OSError):
        dpc.load_kernel_library(tmp_path / "libdpctl_nothing.so")
    with pytest.raises(OSError):
        dpc.load_kernel_library(pathlib.Path("/nonexistent/libdpctl.so"))
    with pytest.raises(TypeError):
        dpc.load_kernel_library(None)


_CPU_ONLY_SOURCE = _LIBRARY_SOURCE.replace(
    "dpctl_py_test_scale", "dpctl_py_test_cpu_only_scale"
)


@pytest.fixture(scope="module")
def cpu_only_kernel_library(tmp_path_factory):
    return _build_kernel_library(
        tmp_path_factory.mktemp("cpu_only_kernel_library"),
        "dpctl_test_cpu_only_kernels",
        _CPU_ONLY_SOURCE,
        ["-fsycl-targets=spir64_x86_64"],
    )


def test_kernel_library_for_one_target(cpu_only_kernel_library):
    cpus = dpctl.get_devices(device_type="cpu")
    others = [d for d in dpctl.get_devices() if not d.is_cpu]
    if not cpus or not others:
        pytest.skip("Needs a CPU device and a non-CPU device")
    kids = dpc.load_kernel_library(cpu_only_kernel_library)
    assert "__sycl_kernel_dpctl_py_test_cpu_only_scale" in [
        k.name for k in kids
    ]
    q_cpu = dpctl.SyclQueue(cpus[0])
    assert dpc.is_compatible(kids, cpus[0])
    assert not dpc.get_kernel_bundle(q_cpu, kernel_ids=kids).is_empty
    q_other = dpctl.SyclQueue(others[0])
    assert not dpc.is_compatible(kids, others[0])
    assert not dpc.has_kernel_bundle(q_other, kernel_ids=kids)
    with pytest.raises(dpc.SyclKernelBundleCompilationError):
        dpc.get_kernel_bundle(q_other, kernel_ids=kids)
