//===-- dpctl_async_error_handler.h - An async error handler     -*-C++-*- ===//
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
/// A functor to use for passing an error handler callback function to sycl
/// context and queue constructors.
//===----------------------------------------------------------------------===//

#include "dpctl_error_handlers.h"
#include "dpctl_service.h"
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#ifdef _WIN32
#include <cstdlib>
#include <stddef.h>
#endif
#ifdef ENABLE_GLOG
#include <glog/logging.h>
#endif

DPCTL_AsyncErrorHandler::DPCTL_AsyncErrorHandler(
    const DPCTLAsyncErrorHandlerSpec *spec)
{
    if (!spec)
        return;
    callback_ = spec->callback;
    if (spec->release)
        user_data_ = std::shared_ptr<void>(spec->user_data, spec->release);
    else
        user_data_ = std::shared_ptr<void>(spec->user_data, [](void *) {});
}

void DPCTL_AsyncErrorHandler::operator()(
    const sycl::exception_list &exceptions) const
{
    for (std::exception_ptr const &eptr : exceptions) {
        report(eptr);
    }
}

void DPCTL_AsyncErrorHandler::report(const std::exception_ptr &eptr) const
{
    int err_code = -1;
    std::string what;
    try {
        std::rethrow_exception(eptr);
    } catch (sycl::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        err_code = static_cast<int>(e.code().value());
        what = e.what();
    } catch (std::exception const &e) {
        error_handler(e, __FILE__, __func__, __LINE__);
        what = e.what();
    } catch (...) {
        what = "Unknown asynchronous error";
        error_handler(what, __FILE__, __func__, __LINE__, error_level::error);
    }
    if (callback_)
        callback_(err_code, what.c_str(), user_data_.get());
}

namespace
{
int requested_verbosity_level(void)
{
    char *verbose = nullptr;

#ifdef _WIN32
    size_t len = 0;
    _dupenv_s(&verbose, &len, "DPCTL_VERBOSITY");
#else
    verbose = std::getenv("DPCTL_VERBOSITY");
#endif

    int requested_level = 0;

    if (verbose) {
        if (!std::strncmp(verbose, "none", 4))
            requested_level = error_level::none;
        else if (!std::strncmp(verbose, "error", 5))
            requested_level = error_level::error;
        else if (!std::strncmp(verbose, "warning", 7))
            requested_level = error_level::warning;
    }

#ifdef _WIN32
    if (verbose)
        free(verbose);
#endif

    return requested_level;
}

void output_message(std::string ss_str, error_level error_type)
{
#ifdef ENABLE_GLOG
    switch (error_type) {
    case error_level::error:
        LOG(ERROR) << "[ERR] " << ss_str;
        break;
    case error_level::warning:
        LOG(WARNING) << "[WARN] " << ss_str;
        break;
    default:
        LOG(FATAL) << "[FATAL] " << ss_str;
    }
#else
    switch (error_type) {
    case error_level::error:
        std::cerr << "[ERR] " << ss_str;
        break;
    case error_level::warning:
        std::cerr << "[WARN] " << ss_str;
        break;
    default:
        std::cerr << "[FATAL] " << ss_str;
    }
#endif
}

} // namespace

void error_handler(const std::exception &e,
                   const char *file_name,
                   const char *func_name,
                   int line_num,
                   error_level error_type)
{
    int requested_level = requested_verbosity_level();
    int error_level = static_cast<int>(error_type);

    bool to_output = requested_level >= error_level;

    if (to_output) {
        std::stringstream ss;
        ss << e.what() << " in " << func_name << " at " << file_name << ":"
           << line_num << std::endl;

        output_message(ss.str(), error_type);
    }
}

void error_handler(const std::string &what,
                   const char *file_name,
                   const char *func_name,
                   int line_num,
                   error_level error_type)
{
    int requested_level = requested_verbosity_level();
    int error_level = static_cast<int>(error_type);

    bool to_output = requested_level >= error_level;

    if (to_output) {
        std::stringstream ss;
        ss << what << " in " << func_name << " at " << file_name << ":"
           << line_num << std::endl;

        output_message(ss.str(), error_type);
    }
}
