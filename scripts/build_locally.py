#                      Data Parallel Control (dpctl)
#
# Copyright 2022 Intel Corporation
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

import argparse
import os
import sys

from _build_helper import (
    build_and_install,
    clean_build_dir,
    err,
    log_cmake_args,
    make_cmake_args,
    resolve_compilers,
)


def parse_args():
    p = argparse.ArgumentParser(description="Local dpctl build driver")

    p.add_argument(
        "--c-compiler",
        type=str,
        default=None,
        help="Path or name of C compiler",
    )
    p.add_argument(
        "--cxx-compiler",
        type=str,
        default=None,
        help="Path or name of C++ compiler",
    )
    p.add_argument(
        "--compiler-root",
        type=str,
        default=None,
        help="Path to compiler installation root",
    )

    p.add_argument(
        "--sycl-provider",
        type=str,
        choices=["Intel", "AdaptiveCpp"],
        default="Intel",
        help="SYCL implementation to build with (defaults to Intel).",
    )

    p.add_argument(
        "--oneapi",
        dest="oneapi",
        action="store_true",
        help="Use default oneAPI compiler layout",
    )
    p.add_argument(
        "--debug",
        dest="build_type",
        const="Debug",
        action="store_const",
        default="Release",
        help="Set build type to Debug (defaults to Release)",
    )

    p.add_argument(
        "--generator", type=str, default="Ninja", help="CMake generator"
    )
    p.add_argument(
        "--cmake-executable",
        type=str,
        default=None,
        help="Path to CMake executable used by build",
    )

    p.add_argument(
        "--glog",
        dest="glog",
        action="store_true",
        help="Enable DPCTL Google logger support",
    )
    p.add_argument(
        "--verbose",
        dest="verbose",
        action="store_true",
        help="Enable verbose makefile output",
    )

    p.add_argument(
        "--no-level-zero",
        dest="no_level_zero",
        action="store_true",
        default=False,
        help="Disable Level Zero backend",
    )

    p.add_argument(
        "--cmake-opts",
        type=str,
        default="",
        help="Additional options to pass directly to CMake",
    )

    p.add_argument(
        "--target-cuda",
        nargs="?",
        const="ON",
        default=None,
        help="Enable CUDA build. Architecture is optional to specify.",
    )
    p.add_argument(
        "--target-hip",
        required=False,
        type=str,
        help="Enable HIP backend. Architecture required to be specified.",
    )
    p.add_argument(
        "--target-native-cpu",
        action="store_true",
        help="Enable the DPC++ native_cpu device.",
    )

    p.add_argument(
        "--clean",
        action="store_true",
        help="Remove build dir before rebuild",
    )
    p.add_argument(
        "--skip-editable",
        action="store_true",
        help="Use a regular pip install instead of an editable install",
    )

    return p.parse_args()


def main():
    if sys.platform not in ["cygwin", "win32", "linux"]:
        err(f"{sys.platform} not supported", "build_locally")
    args = parse_args()
    setup_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    c_compiler, cxx_compiler = resolve_compilers(
        args.oneapi,
        args.c_compiler,
        args.cxx_compiler,
        args.compiler_root,
        sycl_provider=args.sycl_provider,
    )

    # clean build dir if --clean set
    if args.clean:
        clean_build_dir(setup_dir)

    # Level Zero state (on unless explicitly disabled), the backend is only
    # implemented for DPC++
    if args.sycl_provider == "AdaptiveCpp":
        level_zero_enabled = False
    else:
        level_zero_enabled = False if args.no_level_zero else True

    cmake_args = make_cmake_args(
        c_compiler=c_compiler,
        cxx_compiler=cxx_compiler,
        level_zero=level_zero_enabled,
        glog=args.glog,
        verbose=args.verbose,
        sycl_provider=args.sycl_provider,
        other_opts=args.cmake_opts,
    )

    # handle architecture conflicts
    if args.target_hip is not None and not args.target_hip.strip():
        err("--target-hip requires an explicit architecture", "build_locally")

    # CUDA/HIP targets
    if args.target_cuda:
        cmake_args += [f"-DDPCTL_TARGET_CUDA={args.target_cuda}"]
    if args.target_hip:
        cmake_args += [f"-DDPCTL_TARGET_HIP={args.target_hip}"]
    if args.target_native_cpu:
        if args.sycl_provider == "AdaptiveCpp":
            err(
                "--target-native-cpu requires the Intel SYCL provider",
                "build_locally",
            )
        cmake_args += ["-DDPCTL_TARGET_NATIVE_CPU=ON"]

    log_cmake_args(cmake_args, "build_locally")

    print("[build_locally] Building and installing dpctl...")

    env = os.environ.copy()

    build_and_install(
        setup_dir,
        env,
        cmake_args,
        cmake_executable=args.cmake_executable,
        generator=args.generator,
        build_type=args.build_type,
        editable=not args.skip_editable,
    )

    print("[build_locally] Build complete")


if __name__ == "__main__":
    main()
