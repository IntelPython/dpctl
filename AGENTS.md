# AGENTS.md

dpctl is a Python/Cython wrapper over a subset of SYCL, built on a C API
library (`libsyclinterface`). It is compiled with Intel oneAPI DPC++ (`icx`/`icpx`),
or on Linux with AdaptiveCpp (see Commands).

## Environment

- Activate the compiler before building or testing: `source /opt/intel/oneapi/setvars.sh`
  (or use a conda env with `dpcpp_linux-64`). The environment does not persist
  between shell invocations; source it in the same command:
  `source /opt/intel/oneapi/setvars.sh && python -m pytest dpctl/tests/...`.
- Check visible devices: `sycl-ls`. Tests skip on missing devices/aspects; a CPU
  OpenCL device is enough for most of the suite.
- Python build and test deps: `pip install numpy cython cython-cmake scikit-build-core setuptools-scm cmake ninja pybind11 pytest`
  (NumPy is needed at run time, not to build). Optional: `ml_dtypes` (>=0.6 for
  `complex32`); tests that need it skip without it.
- A source build uses the compiler's SYCL runtime; the `dpcpp_rt` extra
  (`pip install ".[dpcpp_rt]"`) installs the DPC++ runtime from PyPI. Keep the
  runtime out of `dependencies` in `pyproject.toml`.

## Commands

- Build + editable install: `python scripts/build_locally.py --verbose`
  - runs `pip install --no-build-isolation -e .` (scikit-build-core); the CMake
    build dir is `build/<wheel tag>`, e.g. `build/cp314-cp314-linux_x86_64`
  - the editable install puts compiled modules and `dpctl/include/` in
    site-packages and imports `.py` files from the source tree; rerun the
    script after changing `.pyx`, `.pxd` or C++ sources
  - without the script: `CC=icx CXX=icpx pip install --no-build-isolation -e .`,
    CMake options as `--config-settings=cmake.define.<VAR>=<value>`
  - defaults to `icx`/`icpx` on `PATH`; for other compilers pass absolute
    `--c-compiler`/`--cxx-compiler` paths (`--compiler-root` only checks that
    the names exist there; CMake still looks them up on `PATH`)
  - `--debug`, `--clean` (removes `build/`), `--target-cuda[=sm_XX]`,
    `--target-hip=<arch>`, `--cmake-opts="-D..."`, `--skip-editable` (regular install)
  - the first configure clones the Level Zero headers and downloads pybind11;
    offline, pass `--no-level-zero` (or
    `--cmake-opts="-DDPCTL_LEVEL_ZERO_INCLUDE_DIR=<dir>"`) and install `pybind11`
  - `--sycl-provider=AdaptiveCpp` (Linux) builds with AdaptiveCpp: compilers
    default to `clang`/`acpp`, Level Zero is off, `--oneapi` is rejected. Needs
    the `clang` of the LLVM AdaptiveCpp was built with; packages in
    `docs/doc_sources/contributor_guides/building.rst`, CI in
    `.github/workflows/adaptivecpp-build.yml`. Select the device with
    `ACPP_VISIBILITY_MASK=omp` or `=ocl`; `dpctl._diagnostics.sycl_provider()`
    reports the provider. Extension examples take
    `--config-settings=cmake.define.DPCTL_SYCL_PROVIDER=AdaptiveCpp`, except
    `pybind11/onemkl_gemv`, `pybind11/use_dpctl_sycl_kernel` and `pybind11/use_kernel_bundle`.
- Examples: `pip install --no-build-isolation -e .` in the example directory,
  against the installed (or editable) dpctl; see `examples/README.md`
- Python tests: `python -m pytest dpctl/tests`
  - one file: `python -m pytest dpctl/tests/test_sycl_queue.py`
  - one test: `python -m pytest dpctl/tests/test_sycl_queue_memset.py::test_memset_partial_count`
  - without a C compiler/Cython: add `-k "not test_cython_api and not test_c_headers"`
- C API tests (Linux; GoogleTest must be findable by CMake, e.g. via `GTEST_ROOT`):
  `(cd libsyclinterface && bash dbg_build.sh)`
  - or from the local build: `python scripts/build_locally.py --cmake-opts="-DDPCTL_BUILD_CAPI_TESTS=ON"`,
    `cmake --build build/<wheel tag> --target dpctl_c_api_tests`, then run
    `./dpctl_c_api_tests` in `build/<wheel tag>/libsyclinterface/tests`
  - or against an installed dpctl, with the compiler it was built with:
    `cmake -S libsyclinterface/tests -B <dir> -G Ninja -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DDpctl_DIR=$(python -m dpctl --cmakedir)`,
    then `cmake --build <dir> --target dpctl_c_api_tests` (as `intel-ci.yml` does)
- Coverage (Linux; C + Python, builds in `build/coverage` with `-DDPCTL_BUILD_CAPI_TESTS=ON`
  and installs it editable, then runs the full pytest suite unless `--skip-pytest`):
  `python scripts/gen_coverage.py`, then `python scripts/build_locally.py` for a normal build
  - also needs `lcov`, GoogleTest (`--gtest-config`), `llvm-cov`/`llvm-profdata`
    (found next to the compiler, or `--bin-llvm`), and `pytest-cov`
- Docs (Linux only; needs Doxygen and the `docs` extras from `pyproject.toml`):
  `python scripts/gen_docs.py`, plus `--doxyrest-root=<path>` for the C API reference;
  HTML in `build/docs/docs/docs`
- Lint/format one file (no build needed): `pre-commit run --files <path>`
- Lint/format everything: `pre-commit run --all-files`
  (black, isort, flake8, cython-lint, clang-format, codespell, bandit, shellcheck,
  gitleaks, actionlint). Config: `pyproject.toml`, `.flake8`, `.clang-format`.
- Package CI locally (conda-build or cibuildwheel, then the test suite against
  the installed package): `ci/build.py` and `ci/hooks.py`, see `ci/README.md`

## Structure

- `libsyclinterface/` — C API over SYCL (C++ implementation)
  - `include/syclinterface/*.h` — public C headers, `DPCTL<Type>_<Op>` functions
  - `source/*.cpp` — implementations
  - `helper/` — error handlers and enum/string conversion utils
  - `tests/*.cpp` — GoogleTest suite; `*.spv` are prebuilt kernel fixtures,
    `test_kernel_library.cpp` builds a shared library of SYCL kernels for them
- `dpctl/` — Python package
  - `_backend.pxd` — Cython `extern` declarations of the C API
  - `_sycl_*.pyx`, `_sycl_*.pxd` — `SyclDevice`, `SyclQueue`, `SyclContext`, `SyclEvent`, ...
  - `_dtype_utils.py` — data type argument handling shared by `copy`, `fill`,
    `LocalAccessor`, kernel arguments, ...
  - `memory/` — USM memory objects (`MemoryUSMDevice`, ...), IPC memory
  - `compiler/` — kernel bundles: from OpenCL, SPIR-V or SYCL source, and of
    kernels compiled into the application or a loaded library, in `input`,
    `object` and `executable` states (`get_kernel_bundle`, `compile`, `link`, `build`)
  - `utils/` — order manager, device queries, Intel device info
  - `apis/include/` — Python C-API headers for extensions (`dpctl_capi.h`;
    `dpctl4pybind11.hpp` has pybind11 type casters for the SYCL classes)
  - `tests/` — pytest suite; `tests/helper/` has `get_queue_or_skip` and friends
- `examples/` — python, cython, pybind11, c extension examples (each with README)
- `docs/doc_sources/` — Sphinx sources
- `conda-recipe/` — conda recipe (conda-forge only); its own tests only import dpctl
- `ci/` — scripts `.github/workflows/intel-ci.yml` runs to build and test the
  conda packages and wheels (`ci/README.md`)
- `scripts/` — build, coverage, docs drivers; `_version_provider.py` computes
  the version from git tags (setuptools-scm)
- `benchmarks/` — asv benchmarks
- `cmake/` — CMake config for downstream projects (`dpctl-config.cmake`),
  installed to `dpctl/cmake` (`python -m dpctl --cmakedir`), where
  scikit-build-core finds it without hints

## Adding a SYCL feature (typical PR shape)

1. Declare in `libsyclinterface/include/syclinterface/dpctl_sycl_<x>_interface.h`
   with a Doxygen comment and ownership attributes. For an existing SYCL type,
   extend its files in steps 1-4 rather than creating new ones.
2. Implement in `libsyclinterface/source/dpctl_sycl_<x>_interface.cpp`.
3. Add GoogleTest cases in `libsyclinterface/tests/test_sycl_<x>_interface.cpp`.
4. Declare in `dpctl/_backend.pxd`; wrap in `dpctl/_sycl_<x>.pyx` (and `.pxd` if
   the method is `cdef` or `cpdef`).
5. Add pytest coverage in `dpctl/tests/`.
6. Export new public names (e.g. enums) in `dpctl/__init__.py` and list them in
   `docs/doc_sources/api_reference/dpctl/*.rst`.
7. For user-visible changes, add a `CHANGELOG.md` entry (see Git).

Reference PRs to copy from:
- New queue operation: gh-2361 (`DPCTLQueue_MemsetWithEvents` →
  `SyclQueue.memset`/`memset_async`, `dpctl/tests/test_sycl_queue_memset.py`).
- New device info query: gh-2324 (`dpctl_sycl_device_interface.h` →
  `dpctl/_sycl_device.pyx`; add a `check_<name>(device)` to `list_of_checks` in
  `dpctl/tests/_device_attributes_checks.py`). New enums go through
  `dpctl_sycl_enum_types.h`, `libsyclinterface/helper/`, and `dpctl/enum_types.py`.
- Exposing a class to C and pybind11 extensions: gh-2442 (`cdef public api class`
  in `dpctl/_sycl_platform.pxd`, `cdef api` `SyclPlatform_GetPlatformRef`/`SyclPlatform_Make`,
  `import_dpctl()` in `dpctl_capi.h`, the caster in `dpctl4pybind11.hpp`,
  `docs/doc_sources/api_reference/dpctl_capi.rst`, a `__pyx_capi__` test in
  `dpctl/tests/test_sycl_platform.py`, and `examples/pybind11/use_dpctl_sycl_queue`).

## Conventions

### C API
- Opaque refs (`DPCTLSyclQueueRef`, ...) via `wrap<T>`/`unwrap<T>`
  (`dpctl_sycl_type_casters.hpp`).
- Annotate ownership: `__dpctl_give` (caller must delete), `__dpctl_take`
  (callee consumes), `__dpctl_keep` (borrowed). See `Support/MemOwnershipAttrs.h`.
- Never let a C++ exception cross the C boundary: catch, call
  `error_handler(e, __FILE__, __func__, __LINE__)`, return `nullptr`/error value.
- Null-check every incoming ref and report via `error_handler`.
- Errors are silent unless `DPCTL_VERBOSITY` is set; use `warning` when debugging
  a `nullptr` return (`error` hides the null-ref messages).
- Guard DPC++-only APIs and extensions with `#ifndef __ADAPTIVECPP__`; the C
  function still exists in an AdaptiveCpp build and returns `nullptr`/`false`/a default.

### Cython / Python
- Release the GIL (`with nogil:`) around calls that may block on the device.
- Python-visible errors: raise specific exceptions (`TypeError`, `ValueError`,
  `SyclQueueCreationError`, ...) when the C API returns `NULL`.
- Data type arguments go through `dpctl/_dtype_utils.py`: accept anything
  `numpy.dtype` accepts whose values are plain bytes, not a fixed list of type strings.
- Keep Python objects and USM used by asynchronous work alive with
  `SyclQueue.keep_args_alive` (`dpctl::utils::keep_args_alive` in pybind11),
  called on the queue running the work; do not add a `host_task` for lifetimes.
- Free-threaded CPython (3.14t, 3.15t) is supported; do not rely on the GIL for
  thread safety of shared state. New `.pyx` files need
  `# cython: freethreading_compatible = True`, like the existing ones.
- Python >= 3.11: write `X | None` and `super()`, not `Optional`/`Union` or
  `super(Cls, self)`.
- Line length 80 (black, isort, cython-lint, clang-format).

### Tests
- Create queues with `get_queue_or_skip()` (`dpctl/tests/helper`) or
  `try: dpctl.SyclQueue()` / `except dpctl.SyclQueueCreationError: pytest.skip(...)`;
  skip on missing aspects, never assume a GPU, fp64, or USM shared/host support
  (`skip_if_usm_unsupported(mem_cls, syclobj)`; `get_sub_device_or_skip()` for sub-devices).
- Tests that build OpenCL or SPIR-V kernel bundles take their queue from
  `get_spirv_queue_or_skip()`; CUDA and HIP devices reject them.
- Mark tests of features AdaptiveCpp lacks with `@pytest.mark.unsupported_on_acpp`
  (skipped by `conftest.py`); `is_adaptivecpp()` is in `dpctl/tests/helper`.
- Test both sync and `*_async` variants when adding queue operations.

### Files
- New files need the Apache-2.0 license header from `CONTRIBUTING.md` with the
  current year; all C/C++ files (not only headers) also need the `\file` Doxygen block.
- Comments and docstrings: short, describe what the code does.

## Git

- Branch off `master`; pre-commit blocks commits directly to `master` and
  `maintenance/*`.
- One concern per PR; fill in `.github/pull_request_template.md`.
- Update `CHANGELOG.md` under `## [dev]` (Keep a Changelog sections: Added, Changed,
  Deprecated, Removed, Fixed, Maintenance) for user-visible changes, e.g.
  `* Added ... [gh-NNNN](https://github.com/IntelPython/dpctl/pull/NNNN)`; the
  number is only known once the PR is opened.

## Boundaries

- Generated, do not edit: `build/`, `dpctl/**/*.cxx` (Cython output, copied
  into the tree by `gen_coverage.py`), and the installed `dpctl/include/`.
- `dpctl/_version.py` is generated from the git tag into the install only; do
  not add one to the tree.
- Edit C headers in `libsyclinterface/include/` and Python C-API headers in
  `dpctl/apis/include/`, not their installed copies under `dpctl/include/`.
  `Config/dpctl_config.h` is generated from `dpctl_config.h.in`; edit the `.in`.
- Compiled modules survive branch switches; rebuild (`--clean` if in doubt)
  before trusting test results after checking out another branch.
- Changing an existing C API signature or enum value is a breaking change:
  call it out in the PR and in a `**NOTE**: This release contains breaking changes:`
  list at the top of the `[dev]` section (as under 0.23.0). Inserting an
  enumerator before a sentinel such as `DPCTL_UNSUPPORTED_KERNEL_ARG` changes
  its value and counts.
- `.github/workflows/` actions are pinned to commit SHAs (checked by zizmor);
  keep that when adding steps.
- Don't change `conda-recipe/`, `ci/`, `[tool.cibuildwheel]`, release versions,
  or `docs/doc_versions.txt` unless asked; call such changes out in the PR.
- Supported Python versions are listed in `conda-recipe/conda_build_config.yaml`,
  the `pyproject.toml` classifiers and `requires-python`, and the workflow
  matrices in `.github/workflows/`; change them together.
