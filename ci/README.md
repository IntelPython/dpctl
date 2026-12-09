# How Intel CI tests dpctl

`.github/workflows/intel-ci.yml` builds dpctl's conda packages and wheels in GitHub Actions and tests each one. It needs this directory, the recipe, and `pyproject.toml`.

| File | Role |
|---|---|
| `../conda-recipe/` | The conda recipe, built against conda-forge only. `conda_build_config.yaml` lists the Python versions. The recipe skips macOS in `meta.yaml`, and its own tests are `pip check`, the import and `python -m dpctl -f`, so they need no device; the test suite runs in `test.py`. |
| `../pyproject.toml` | What the wheels are built from. Its Python classifiers list the wheels' Python versions, and its Operating System classifiers their platforms. `[tool.cibuildwheel]` holds the wheel build settings, and `[tool.gh-ci.pin-compatible]` the run-time requirements the wheels need on top of `[project]`'s, which the conda packages get from the recipe. |
| `../.github/workflows/intel-ci.yml` | One job reads both matrices. One job per platform and Python version builds and uploads `dpctl <Platform> Python <version>`, and one builds `dpctl <Platform> Wheels Python <version>`. Then one job per package tests it, and once the builds are done, one job per platform and the newest regular and free-threaded Python builds and runs `../examples/` against the conda package, and two jobs per platform build the C API tests in `../libsyclinterface/tests/` against the newest regular Python's conda package and wheel, with the compiler version each was built with, and run them, the Linux wheel's only when Intel's apt repository has that icx. On a push to `master` or a tag, two more jobs upload the tested packages to the `dev` label of `dppy` on anaconda.org and remove its old ones. |
| `matrix.py` | Reads the platforms and Python versions from the recipe, or with `--system wheel` from `pyproject.toml`. A pull request gets the oldest and the newest regular versions and the newest free-threaded one; `--newest` and `--platform` narrow that down for the examples jobs. |
| `build.py` | Builds one Python version: with conda-build, which runs the recipe's own tests, or with `--system wheel` with cibuildwheel, in a manylinux container on Linux. |
| `hooks.py` | The workflow's test jobs: installs one package into a clean environment with the requirements in `config.yml`, and runs `test.py`. A conda package's environment comes from conda-forge; a wheel's has only Python from conda-forge and everything else from PyPI. Of the runner's environment the tests see only what `KEEP` lists, which has `GH_CI_DEVICE` and `ONEAPI_DEVICE_SELECTOR`. |
| `install_icx.py` | Installs Intel's icx, which the conda recipe builds with too, and the Level Zero headers for the wheel builds, which `[tool.cibuildwheel]`'s `before-all` in `../pyproject.toml` runs: icx from conda-forge on Windows and from Intel's yum repository on Linux, the headers from a pinned tag of their GitHub repository. It holds the compiler version and that tag for both platforms, and prints the compiler version for `build.py`. |
| `package_spec.py` | Prints the specs the examples jobs install the built conda package with: its exact build, and the Python of its ABI. |
| `config.yml` | Names the workflow that builds the packages, its artifact names, and what the tests and benchmarks need. A test requirement written `{spec: SPEC, skip: [VERSION, ...]}` is not installed on those Python versions, for a package that has no build for them yet. |
| `test.py` | Runs the installed package's test suite with pytest. |
| `benchmark.py` | Runs the asv suite in `../benchmarks/` against the installed package. |

The scripts need the Python standard library and the tools each one's docstring names. `build.py` also handles the CRLF `METADATA` that setuptools writes on Windows.

Nothing in `intel-ci.yml` reads `workflow`, `artifacts` or `benchmark` from `config.yml`, runs `benchmark.py`, or keeps the JUnit reports `test.py` writes; they are there to run the same build, tests and benchmarks outside this workflow. The scripts also handle rattler-build recipes, macOS and a `conda-recipe-cf/` directory, which dpctl doesn't use.

## Devices

dpctl's tests need a SYCL device, and GitHub's runners have none but a CPU. `test.py` prints the devices with `python -m dpctl -f` and fails if there is none, so a run that skipped every device test cannot pass.

- **In Actions** the device is the OpenCL CPU runtime of `intel-opencl-rt`, which `config.yml` installs from conda-forge for a conda package and from PyPI for a wheel. `test.py` points the OpenCL loader at it with `OCL_ICD_FILENAMES`, and on Windows also registers it under `HKLM\SOFTWARE\Khronos\OpenCL\Vendors`, as the loader in `System32` reads only that, which needs the administrator rights a GitHub runner gives.
- **With `GH_CI_DEVICE=gpu`** `test.py` leaves the loader alone, apart from letting a Linux environment's loader see the system's ICDs too, and fails unless a GPU device is present.

Two tests compile an extension when they run, `test_c_headers` and `test_cython_api`. `test.py` deselects them, and says so, when setuptools finds no C and C++ compiler. A conda package's environment gets `c-compiler` and `cxx-compiler` from `config.yml`; a wheel's environment uses the machine's.

## Wheels

The wheels link the SYCL runtime that `intel-sycl-rt` and `intel-cmplr-lib-rt` ship, and find it through their RPATH, or the DLL search path on Windows, so `auditwheel` and `delvewheel` leave those libraries out. `[tool.gh-ci.pin-compatible]` adds the two as requirements to each wheel, as the wheels on PyPI have: each at least the icx version the build installed and below its next major, like conda's `pin_compatible`. `install_icx.py` prints that version for `build.py`. On Linux the wheels link as conda-forge does, with `--as-needed` and `--disable-new-dtags`, so their RPATH takes precedence over `LD_LIBRARY_PATH`.

## Uploads

A push to `master` or a tag, in `IntelPython/dpctl` only and after every test passed, uploads the conda packages and the wheels the workflow built to `dppy` on anaconda.org with the label `dev`, with the repository secret `ANACONDA_TOKEN`, and then removes the old dev packages. No other event or branch gets the secret.

**A pull request.** Actions builds the oldest and the newest regular Python versions and the newest free-threaded one on Linux and Windows, as a conda package and as a wheel, and tests each package.

**A push to `master` or a tag.** Actions builds and tests every declared version.

To support another Python, add it to `conda-recipe/conda_build_config.yaml` for the conda packages and as a classifier in `pyproject.toml` for the wheels; nothing else lists versions. Try it locally from a conda base environment with conda-build, or with cibuildwheel for wheels:

```bash
python ci/matrix.py                           # every platform and Python version
python ci/matrix.py --event pull_request      # what a pull request builds
python ci/build.py --python VERSION --output /tmp/out     # VERSION: one matrix.py lists
python ci/hooks.py --python VERSION --artifacts /tmp/out --work /tmp/hooks
python ci/build.py --system wheel --python VERSION --output /tmp/wheels
python ci/hooks.py --kind wheel --python VERSION --artifacts /tmp/wheels --work /tmp/wheel-hooks
```
