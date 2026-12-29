//==- pybind11_example.cpp - Example of Pybind11 extension working with  -===//
//  dpctl Python objects.
//
//                      Data Parallel Control (dpctl)
//
// Copyright 2021 Intel Corporation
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
/// This file implements Pybind11-generated extension exposing functions that
/// take dpctl Python objects, such as dpctl.SyclQueue, dpctl.SyclDevice as
/// arguments.
///
//===----------------------------------------------------------------------===//

#include "dpctl4pybind11.hpp"
#include <cstdint>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <string>
#include <sycl/sycl.hpp>
#include <variant>

namespace py = pybind11;

uint64_t get_device_global_mem_size(sycl::device &d)
{
    return d.get_info<sycl::info::device::global_mem_size>();
}

uint64_t get_device_local_mem_size(sycl::device &d)
{
    return d.get_info<sycl::info::device::local_mem_size>();
}

py::array_t<int64_t>
offloaded_array_mod(sycl::queue q,
                    py::array_t<int64_t, py::array::c_style> array,
                    int64_t mod)
{
    py::buffer_info arg_pybuf = array.request();
    if (arg_pybuf.ndim != 1) {
        throw std::runtime_error("Expecting a vector");
    }
    if (mod <= 0) {
        throw std::runtime_error("Modulus must be non-negative");
    }

    size_t n = arg_pybuf.size;

    auto res = py::array_t<int64_t>(n);
    py::buffer_info res_pybuf = res.request();

    int64_t *a = static_cast<int64_t *>(arg_pybuf.ptr);
    int64_t *r = static_cast<int64_t *>(res_pybuf.ptr);

    {
        const sycl::property_list props = {
            sycl::property::buffer::use_host_ptr()};
        sycl::buffer<int64_t, 1> a_buf(a, sycl::range<1>(n), props);
        sycl::buffer<int64_t, 1> r_buf(r, sycl::range<1>(n), props);

        q.submit([&](sycl::handler &cgh) {
             sycl::accessor a_acc(a_buf, cgh, sycl::read_only);
             sycl::accessor r_acc(r_buf, cgh, sycl::write_only, sycl::no_init);

             cgh.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
                 r_acc[idx] = a_acc[idx] % mod;
             });
         }).wait_and_throw();
    }

    return res;
}

#ifdef DPCTL_HAS_BFLOAT16
using bfloat16_t = sycl::ext::oneapi::bfloat16;

bfloat16_t bfloat16_round_trip(bfloat16_t value) { return value; }

py::array_t<float>
offloaded_bfloat16_scale(sycl::queue q,
                         py::array_t<float, py::array::c_style> array,
                         bfloat16_t factor)
{
    py::buffer_info arg_pybuf = array.request();
    if (arg_pybuf.ndim != 1) {
        throw std::runtime_error("Expecting a vector");
    }

    size_t n = arg_pybuf.size;

    auto res = py::array_t<float>(n);
    py::buffer_info res_pybuf = res.request();

    float *a = static_cast<float *>(arg_pybuf.ptr);
    float *r = static_cast<float *>(res_pybuf.ptr);

    {
        const sycl::property_list props = {
            sycl::property::buffer::use_host_ptr()};
        sycl::buffer<float, 1> a_buf(a, sycl::range<1>(n), props);
        sycl::buffer<float, 1> r_buf(r, sycl::range<1>(n), props);

        q.submit([&](sycl::handler &cgh) {
             sycl::accessor a_acc(a_buf, cgh, sycl::read_only);
             sycl::accessor r_acc(r_buf, cgh, sycl::write_only, sycl::no_init);

             cgh.parallel_for(sycl::range<1>(n), [=](sycl::id<1> idx) {
                 // the product is not rounded to a bfloat16 on the device,
                 // since float to bfloat16 conversion gives wrong results on
                 // some Intel GPUs
                 r_acc[idx] = a_acc[idx] * static_cast<float>(factor);
             });
         }).wait_and_throw();
    }

    return res;
}
#else
py::object bfloat16_round_trip(py::object)
{
    throw std::runtime_error("The DPC++ compiler this extension was built with "
                             "does not provide the bfloat16 extension");
}

py::object offloaded_bfloat16_scale(sycl::queue, py::object, py::object)
{
    throw std::runtime_error("The DPC++ compiler this extension was built with "
                             "does not provide the bfloat16 extension");
}
#endif

std::vector<std::size_t> get_sub_group_sizes(const sycl::device &d)
{
    return d.get_info<sycl::info::device::sub_group_sizes>();
}

std::uint32_t get_partition_max_sub_devices(const sycl::device &d)
{
    return d.get_info<sycl::info::device::partition_max_sub_devices>();
}

sycl::platform get_device_platform(const sycl::device &d)
{
    return d.get_platform();
}

std::vector<sycl::device> get_platform_devices(const sycl::platform &p)
{
    return p.get_devices();
}

std::string
get_name(const std::variant<sycl::device, sycl::platform> &device_or_platform)
{
    if (auto *d = std::get_if<sycl::device>(&device_or_platform)) {
        return d->get_info<sycl::info::device::name>();
    }
    return std::get<sycl::platform>(device_or_platform)
        .get_info<sycl::info::platform::name>();
}

PYBIND11_MODULE(_use_queue_device, m, py::mod_gil_not_used())
{
    m.def(
        "get_max_compute_units",
        [=](sycl::queue q) -> size_t {
            sycl::device d = q.get_device();
            return d.get_info<sycl::info::device::max_compute_units>();
        },
        "Computes max_compute_units property of the device underlying given "
        "dpctl.SyclQueue");
    m.def("get_device_global_mem_size", &get_device_global_mem_size,
          "Computes amount of global memory of the given dpctl.SyclDevice");
    m.def("get_device_local_mem_size", &get_device_local_mem_size,
          "Computes amount of local memory of the given dpctl.SyclDevice");
    m.def("offloaded_array_mod", &offloaded_array_mod,
          "Compute offloaded modular reduction of integer-valued NumPy array");
    m.def("get_sub_group_sizes", &get_sub_group_sizes,
          "Gets info::device::sub_group_sizes property of given device");
    m.def("get_partition_max_sub_devices", &get_partition_max_sub_devices,
          "Gets info::device::partition_max_sub_devices for given "
          "dpctl.SyclDevice");
#ifdef DPCTL_HAS_BFLOAT16
    m.attr("has_bfloat16") = true;
#else
    m.attr("has_bfloat16") = false;
#endif
    m.def("bfloat16_round_trip", &bfloat16_round_trip,
          "Converts a Python float, or an ml_dtypes.bfloat16 scalar, to a "
          "sycl::ext::oneapi::bfloat16 and back");
    m.def("offloaded_bfloat16_scale", &offloaded_bfloat16_scale,
          "Compute offloaded scaling of a NumPy array of float32 by a "
          "bfloat16 factor");
    m.def("get_device_platform", &get_device_platform,
          "Gets the platform of given dpctl.SyclDevice");
    m.def("get_platform_devices", &get_platform_devices,
          "Gets the devices of given dpctl.SyclPlatform");
    m.def("get_name", &get_name,
          "Gets the name of given dpctl.SyclDevice or dpctl.SyclPlatform");
    // the type casters reject other types, so pybind11 tries the next overload
    m.def(
        "get_type_name", [](const sycl::queue &) { return "queue"; },
        "Gets the name of the SYCL type given object is bound to");
    m.def("get_type_name", [](const sycl::device &) { return "device"; });
    m.def("get_type_name", [](const sycl::platform &) { return "platform"; });
    m.def("get_type_name", [](const sycl::context &) { return "context"; });
    m.def("get_type_name", [](const sycl::event &) { return "event"; });
    m.def("get_type_name", [](const std::string &) { return "str"; });
}
