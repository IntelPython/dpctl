//===--- test_service.cpp - Test cases for service functions  ===//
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
/// This file has unit test cases for functions defined in
/// dpctl_service.h.
///
//===----------------------------------------------------------------------===//

#include "Config/dpctl_config.h"
#include "dpctl_service.h"
#include "dpctl_utils.h"
#include <gtest/gtest.h>
#include <string>

#define ASSTR(a) TOSTR(a)
#define TOSTR(a) #a

TEST(TestServicesFns, ChkDPCPPVersion)
{
#ifdef __ADAPTIVECPP__
    GTEST_SKIP() << "AdaptiveCpp builds do not record a DPC++ version";
#endif
    auto c_ver = DPCTLService_GetDPCPPVersion();
    std::string ver = std::string(c_ver);
    DPCTLCString_Delete(c_ver);
    ASSERT_TRUE(ver.length() > 0);

    // version returned by DPCTLService_GetDPCPPVersion
    // should occur as a substring in the version obtained
    // from compiler
    std::string ver_from_cmplr(ASSTR(__VERSION__));
    bool found = ver_from_cmplr.find(ver) != std::string::npos;
#ifdef __clang_version__
    // open source DPC++ reports its clang version, which __VERSION__ omits
    std::string clang_ver(ASSTR(__clang_version__));
    found = found || clang_ver.find(ver) != std::string::npos;
#endif
    ASSERT_TRUE(found);
}

TEST(TestServicesFns, ChkDpctlVersion)
{
    // usable in preprocessor conditionals
#if !defined(DPCTL_VERSION_MAJOR) || !defined(DPCTL_VERSION_MINOR) ||          \
    !defined(DPCTL_VERSION_PATCH)
    FAIL() << "dpctl version macros are not defined";
#elif DPCTL_VERSION_MAJOR < 0 || DPCTL_VERSION_MINOR < 0 ||                    \
    DPCTL_VERSION_PATCH < 0
    FAIL() << "dpctl version macros are negative";
#endif
}

TEST(TestServicesFns, ChkSyclProvider)
{
    auto c_prov = DPCTLService_GetSyclProvider();
    std::string prov = std::string(c_prov);
    DPCTLCString_Delete(c_prov);

    ASSERT_TRUE(prov == "Intel" || prov == "AdaptiveCpp");
}
