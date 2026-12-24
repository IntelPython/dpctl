#                      Data Parallel Control (dpctl)
#
# Copyright 2025 Intel Corporation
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

import os
import shlex
import shutil
import stat
import subprocess
import sys


def resolve_compilers(
    oneapi: bool,
    c_compiler: str,
    cxx_compiler: str,
    compiler_root: str,
    sycl_provider: str = "Intel",
):
    is_linux = "linux" in sys.platform

    if sycl_provider == "AdaptiveCpp":
        if oneapi:
            raise RuntimeError(
                "--oneapi is specific to DPC++ and can not be used with the "
                "AdaptiveCpp SYCL provider"
            )
        default_c_compiler, default_cxx_compiler = "clang", "acpp"
    else:
        default_c_compiler = "icx"
        default_cxx_compiler = "icpx" if is_linux else "icx"

    if oneapi or (
        c_compiler is None and cxx_compiler is None and compiler_root is None
    ):
        return default_c_compiler, default_cxx_compiler

    if (
        (c_compiler is None or not os.path.isabs(c_compiler))
        and (cxx_compiler is None or not os.path.isabs(cxx_compiler))
        and (not compiler_root or not os.path.exists(compiler_root))
    ):
        raise RuntimeError(
            "--compiler-root option must be set when using non-default DPC++ "
            "layout unless absolute paths are provided for both compilers"
        )

    # default values
    if c_compiler is None:
        c_compiler = default_c_compiler
    if cxx_compiler is None:
        cxx_compiler = default_cxx_compiler

    for name, opt_name in (
        (c_compiler, "--c-compiler"),
        (cxx_compiler, "--cxx-compiler"),
    ):
        if os.path.isabs(name):
            path = name
        elif compiler_root:
            path = os.path.join(compiler_root, name)
        else:
            # a default name with no compiler root is looked up in PATH
            path = shutil.which(name)
        if not path or not os.path.exists(path):
            raise RuntimeError(f"{opt_name} value {name} not found")
    return c_compiler, cxx_compiler


def run(
    cmd: list[str], env: dict[str, str] | None = None, cwd: str | None = None
):
    print("+", " ".join(cmd))
    subprocess.check_call(
        cmd, env=env or os.environ.copy(), cwd=cwd or os.getcwd()
    )


def capture_cmd_output(cmd: list[str], cwd: str | None = None):
    print("+", " ".join(cmd))
    return (
        subprocess.check_output(cmd, cwd=cwd or os.getcwd())
        .decode("utf-8")
        .strip("\n")
    )


def err(msg: str, script: str):
    raise RuntimeError(f"[{script}] error: {msg}")


def log_cmake_args(cmake_args: list[str], script: str):
    print(f"[{script}] Using CMake args:\n{' '.join(cmake_args)}")


def make_cmake_args(
    c_compiler: str | None = None,
    cxx_compiler: str | None = None,
    level_zero: bool = True,
    glog: bool = False,
    verbose: bool = False,
    sycl_provider: str = "Intel",
    other_opts: str | None = None,
):
    args = [
        f"-DCMAKE_C_COMPILER:PATH={c_compiler}" if c_compiler else "",
        f"-DCMAKE_CXX_COMPILER:PATH={cxx_compiler}" if cxx_compiler else "",
        "-DDPCTL_ENABLE_L0_KERNEL_BUNDLE_CREATION="
        f"{'ON' if level_zero else 'OFF'}",
        f"-DDPCTL_ENABLE_GLOG:BOOL={'ON' if glog else 'OFF'}",
        f"-DDPCTL_SYCL_PROVIDER={sycl_provider}",
    ]

    if verbose:
        args.append("-DCMAKE_VERBOSE_MAKEFILE:BOOL=ON")
    if other_opts:
        args.extend(other_opts.split())

    return args


def build_and_install(
    setup_dir: str,
    env: dict[str, str],
    cmake_args: list[str],
    build_dir: str | None = None,
    cmake_executable: str | None = None,
    generator: str | None = None,
    build_type: str | None = None,
    editable: bool = True,
):
    cmd = [sys.executable, "-m", "pip", "install", "--no-build-isolation", "-v"]
    if editable:
        cmd.append("-e")
    cmd.append(".")
    if build_dir:
        cmd.append(f"--config-settings=build-dir={build_dir}")
    if build_type:
        cmd.append(f"--config-settings=cmake.build-type={build_type}")
    cmake_args = [arg for arg in cmake_args if arg]
    if cmake_args:
        # cmake.args is split on ";", which breaks CMake lists
        env["CMAKE_ARGS"] = " ".join(
            filter(None, [env.get("CMAKE_ARGS", ""), shlex.join(cmake_args)])
        )
    if cmake_executable:
        env["CMAKE_EXECUTABLE"] = cmake_executable
    if generator:
        env["CMAKE_GENERATOR"] = generator
        if not generator.startswith("Visual Studio"):
            # set by the VS activation, but not supported by other generators
            env.pop("CMAKE_GENERATOR_PLATFORM", None)
            env.pop("CMAKE_GENERATOR_TOOLSET", None)
    run(cmd, env=env, cwd=setup_dir)


def _remove_readonly(func, path, exc):
    # git makes its object files read-only, which rmtree cannot remove on
    # Windows (e.g. the Level Zero clone of GetLevelZeroHeaders.cmake)
    if (
        os.name != "nt"
        or func not in (os.unlink, os.rmdir)
        or os.access(path, os.W_OK)
    ):
        raise exc
    os.chmod(path, stat.S_IWRITE)
    func(path)


def clean_build_dir(setup_dir: str, build_dir: str = "build"):
    if (
        not isinstance(setup_dir, str)
        or not setup_dir
        or not os.path.isdir(setup_dir)
    ):
        raise RuntimeError(f"Invalid setup directory provided: '{setup_dir}'")
    target = os.path.join(setup_dir, build_dir)
    if os.path.exists(target):
        print(f"Cleaning build directory: {target}")
        try:
            if sys.version_info >= (3, 12):
                shutil.rmtree(target, onexc=_remove_readonly)
            else:
                shutil.rmtree(
                    target,
                    onerror=lambda f, p, ei: _remove_readonly(f, p, ei[1]),
                )
        except Exception as e:
            print(f"Failed to remove build directory: '{target}'")
            raise e
