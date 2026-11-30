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

"""
Installs Intel's icx and the Level Zero headers for dpctl's wheel builds.

cibuildwheel runs this before the builds, as pyproject.toml says. On Windows it
fetches micromamba, checked against its published sha256, and creates COMPILER
with conda-forge's dpcpp_win-64, the compiler the conda recipe builds with. On
Linux, in the manylinux container, icx comes from Intel's yum repository and is
linked at COMPILER. LEVEL_ZERO gets the Level Zero loader's source at a pinned
tag, for its headers. It then prints the compiler's version under "Installed
SDK versions:", where ci/build.py reads it for [tool.gh-ci.pin-compatible].

Usage:
  python ci/install_icx.py COMPILER LEVEL_ZERO
"""

# The manylinux container runs this with its Python 3.9
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

LINUX = sys.platform.startswith("linux")
# The compiler: Intel's yum package version on Linux, conda-forge's on Windows
LINUX_COMPILER = "2026.2"
WINDOWS_COMPILER = "dpcpp_win-64=2026.2.0"
LEVEL_ZERO = ("https://github.com/oneapi-src/level-zero", "v1.34.0")
MICROMAMBA = (
    "https://github.com/mamba-org/micromamba-releases/releases/download/"
    "2.10.0-0/micromamba-win-64"
)
MICROMAMBA_SHA256 = (
    "f8b4284bd4eb1134122eaf93b3ea6c7be567e596de5829e1a6f478e34e41974a"
)
INTEL_KEY = (
    "https://yum.repos.intel.com/intel-gpg-keys/"
    "GPG-PUB-KEY-INTEL-SW-PRODUCTS.PUB"
)
ONEAPI_REPO = f"""\
[oneAPI]
name=Intel oneAPI
baseurl=https://yum.repos.intel.com/oneapi
enabled=1
gpgcheck=1
repo_gpgcheck=1
gpgkey={INTEL_KEY}
"""
LINUX_PACKAGE = f"intel-oneapi-compiler-dpcpp-cpp-{LINUX_COMPILER}"


class InstallError(Exception):
    """Raised when a download or an install does not give what it should."""


def run(*command: str) -> None:
    """Runs command, echoed first."""
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def query(*command: str) -> str:
    """Runs command and returns its output."""
    return subprocess.run(
        command, check=True, stdout=subprocess.PIPE, text=True
    ).stdout.strip()


def install_linux(compiler: Path) -> str:
    """Installs icx from Intel's yum repository, links it, gives its version."""
    run("rpm", "--import", INTEL_KEY)
    Path("/etc/yum.repos.d/oneAPI.repo").write_text(
        ONEAPI_REPO, encoding="utf-8"
    )
    run("dnf", "install", "-y", LINUX_PACKAGE)
    compiler.symlink_to(Path("/opt/intel/oneapi/compiler", LINUX_COMPILER))
    return query("rpm", "-q", "--qf", "%{VERSION}", LINUX_PACKAGE)


def install_windows(compiler: Path) -> str:
    """Creates compiler with conda-forge's icx, and gives its version."""
    with tempfile.TemporaryDirectory() as scratch:
        micromamba = Path(scratch) / "micromamba.exe"
        with urllib.request.urlopen(MICROMAMBA, timeout=300) as response:
            micromamba.write_bytes(response.read())
        digest = hashlib.sha256(micromamba.read_bytes()).hexdigest()
        if digest != MICROMAMBA_SHA256:
            raise InstallError(
                f"micromamba has sha256 {digest}, not {MICROMAMBA_SHA256}"
            )
        root = str(Path(scratch) / "root")
        command = ["create", "-y", "-r", root, "-p", str(compiler)]
        channels = ["--override-channels", "-c", "conda-forge"]
        run(str(micromamba), *command, *channels, WINDOWS_COMPILER)
    name = WINDOWS_COMPILER.split("=")[0]
    for record in (compiler / "conda-meta").glob(f"{name}-*.json"):
        return json.loads(record.read_text(encoding="utf-8"))["version"]
    raise InstallError(f"micromamba installed no {name}")


def main() -> int:
    """Installs the compiler and the headers, and prints the version."""
    if len(sys.argv) != 3:
        print(__doc__.strip().splitlines()[-1].strip(), file=sys.stderr)
        return 2
    compiler, level_zero = Path(sys.argv[1]), Path(sys.argv[2])
    try:
        version = (install_linux if LINUX else install_windows)(compiler)
        url, tag = LEVEL_ZERO
        clone = ("git", "clone", "--depth", "1", "--branch", tag)
        run(*clone, url, str(level_zero))
    except (InstallError, OSError, subprocess.CalledProcessError) as error:
        print(f"install_icx: {error}", file=sys.stderr)
        return 1
    if not version:
        print("install_icx: no compiler version", file=sys.stderr)
        return 1
    print("Installed SDK versions:")
    print(f"- dpcpp=={version}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
