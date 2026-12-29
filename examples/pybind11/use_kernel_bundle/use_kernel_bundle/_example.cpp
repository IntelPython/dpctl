//==- _example.cpp - Example of Pybind11 extension working with  =---------===//
//  dpctl.compiler.SyclKernelBundle objects.
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements Pybind11-generated extension that sets a SYCL
/// specialization constant on a kernel bundle obtained in Python, and submits
/// its kernel using the kernel bundle built in Python.
///
//===----------------------------------------------------------------------===//

#include "dpctl4pybind11.hpp"
#include <cstdint>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <sycl/sycl.hpp>
#include <vector>

namespace py = pybind11;

class ScaleKernel;

constexpr sycl::specialization_id<std::int32_t> scale_factor(1);

using input_bundle_t = sycl::kernel_bundle<sycl::bundle_state::input>;
using object_bundle_t = sycl::kernel_bundle<sycl::bundle_state::object>;
using exe_bundle_t = sycl::kernel_bundle<sycl::bundle_state::executable>;

sycl::kernel_id scale_kernel_id() { return sycl::get_kernel_id<ScaleKernel>(); }

input_bundle_t set_scale_factor(input_bundle_t kb, std::int32_t factor)
{
    if (!kb.has_specialization_constant<scale_factor>()) {
        throw py::value_error(
            "Kernel bundle does not contain the scale_factor constant");
    }
    kb.set_specialization_constant<scale_factor>(factor);
    return kb;
}

std::int32_t get_scale_factor(const input_bundle_t &kb)
{
    return kb.get_specialization_constant<scale_factor>();
}

object_bundle_t compile_bundle(const input_bundle_t &kb)
{
    return sycl::compile(kb);
}

bool object_bundle_has_kernel(const object_bundle_t &kb,
                              const sycl::kernel_id &kid)
{
    return kb.has_kernel(kid);
}

sycl::event scale(sycl::queue &q,
                  const exe_bundle_t &kb,
                  dpctl::memory::usm_memory x,
                  const std::vector<sycl::event> &depends = {})
{
    const std::size_t nbytes = x.get_nbytes();
    if (nbytes % sizeof(std::int32_t) != 0) {
        throw py::value_error("Memory must be interpretable as int32 "
                              "(nbytes must be a multiple of 4).");
    }
    if (!dpctl::utils::queues_are_compatible(q, {x.get_queue()})) {
        throw std::runtime_error(
            "Execution queue is not compatible with allocation queue");
    }

    auto *data = reinterpret_cast<std::int32_t *>(x.get_pointer());
    const std::size_t n = nbytes / sizeof(std::int32_t);

    return q.submit([&](sycl::handler &cgh) {
        cgh.depends_on(depends);
        cgh.use_kernel_bundle(kb);
        cgh.parallel_for<ScaleKernel>(
            sycl::range<1>(n), [=](sycl::item<1> it, sycl::kernel_handler kh) {
                data[it] *= kh.get_specialization_constant<scale_factor>();
            });
    });
}

PYBIND11_MODULE(_use_kernel_bundle, m, py::mod_gil_not_used())
{
    m.def("scale_kernel_id", &scale_kernel_id,
          "Returns the kernel id of the scaling kernel");
    m.def("set_scale_factor", &set_scale_factor,
          "Sets the scale factor of a kernel bundle in input state",
          py::arg("kernel_bundle"), py::arg("factor"));
    m.def("get_scale_factor", &get_scale_factor,
          "Returns the scale factor of a kernel bundle in input state",
          py::arg("kernel_bundle"));
    m.def("compile_bundle", &compile_bundle,
          "Compiles a kernel bundle in input state to object state",
          py::arg("kernel_bundle"));
    m.def("object_bundle_has_kernel", &object_bundle_has_kernel,
          "Checks a kernel bundle in object state for a kernel",
          py::arg("kernel_bundle"), py::arg("kernel_id"));
    m.def("scale", &scale,
          "Multiplies int32 elements of USM memory in place by the scale "
          "factor of the kernel bundle in executable state",
          py::arg("queue"), py::arg("kernel_bundle"), py::arg("memory"),
          py::arg("depends") = py::list());
    // the type casters reject other types, so pybind11 tries the next overload
    m.def(
        "get_state", [](const input_bundle_t &) { return "input"; },
        "Returns the state of a kernel bundle", py::arg("kernel_bundle"));
    m.def(
        "get_state", [](const object_bundle_t &) { return "object"; },
        py::arg("kernel_bundle"));
    m.def(
        "get_state", [](const exe_bundle_t &) { return "executable"; },
        py::arg("kernel_bundle"));
}
