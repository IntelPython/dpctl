# Review instructions for dpctl

dpctl is a thin Python/Cython/C layer over SYCL: device, queue, context, event and USM memory classes, kernel
bundles (`dpctl.compiler`), and the `libsyclinterface` C-API. dpnp, numba-dpex and other extensions compile against
its Cython `.pxd` files, its `dpctl4pybind11.hpp` header and its C-API. `dpctl.tensor` was removed in gh-2245 and is
now in dpnp, so array and NumPy-compatibility rules do not apply here. "Breaking" means that something built against an
earlier dpctl stops working or behaves differently: object layout, vtable order, enumerator values, C-API signatures or
ownership, or a public Python name that changes without a deprecation.

## Severity in this repository
- **Critical**: a crash, use-after-free or double free (for example a NULL `*Ref` dereferenced in a C-API function or
  type caster, or an IPC/USM handle closed twice); a kernel argument passed with the wrong size, so the kernel silently
  reads a wrong value; an exception escaping a C/C++ function or a background thread, which calls `std::terminate`; a
  Python object released while the device work that uses it is still running; a GIL deadlock or a GIL taken during
  interpreter finalization.
- **High**: a binary-compatibility break that the PR does not state (a `cdef` method or field added before existing
  ones in a `.pxd`, a C struct that grows, an enumerator inserted before existing values); a public Python name
  removed, renamed or turned from a property into a method without a deprecation; a new C-API function that leaks
  (missing `Delete`/release on an error path) or has no `__dpctl_give`/`__dpctl_keep` annotation; a test that passes
  without the fix it claims to cover; a build or packaging change that breaks the conda package or the wheels.
- **Medium**: missing NULL-argument or error-path coverage in the gtests; a test that needs a USM kind, aspect or
  backend and does not skip when the device lacks it; a new public name missing from `__all__`, `__init__.py`,
  `.pxd` or the API reference `.rst`; pyproject/recipe pins that drift apart; a workflow permission or secret wider
  than its step needs.
- **Low (nit)**: a new public name or user-visible behaviour change with no changelog fragment in `changelog.d/`;
  changelog wording or placement, docstring `Raises:` sections, comment verbosity. At most 3 low findings per review.

## Always check
1. Flag a `.pxd` change to an existing `cdef class`. A new `cdef`/`cpdef` **method** declared anywhere but after
   the last existing one shifts vtable slots, so extensions built against the earlier dpctl (dpnp) call the wrong
   method; appending it at the end is the accepted fix. A new **field** grows the object at any position, and
   such extensions then warn on import ("size changed") or fail with `-W error`. Suggest a subclass or a separate
   class that leaves the existing layout unchanged.
2. Flag an edit to `libsyclinterface/include/syclinterface/dpctl_sycl_enum_types.h` that changes the value of an
   existing enumerator (typically an implicitly numbered member inserted before others; an insertion that leaves
   every existing value unchanged is safe). The PR must then add a `changelog.d/<PR>.breaking.md` fragment about the
   breaking change, as gh-2335 did.
3. Flag a C-API function (`DPCTL*`) that dereferences a `*Ref` or pointer argument without a NULL check, or that lets
   a C++ exception cross the `extern "C"` boundary. The house pattern is a `try`/`catch` that calls `error_handler(...)`
   and returns `nullptr`, `-1` or a sentinel value.
4. Flag a new C-API function that returns an owned object, array or string with no `__dpctl_give` annotation, no
   doc line naming the `*_Delete` that frees it, or a caller in Cython or the gtests that never frees it.
5. Flag error paths that skip cleanup: `depEvents`/`DPCTLEventVectorRef` not freed when a later check raises, a
   buffer view not released, an OpenCL program not released, `Py_DECREF` missing on a failure branch.
6. Flag an async operation (`*_async`, `submit_async`, `memset_async`, `copy_async`) whose returned event does not
   keep its Python arguments alive. They must go through `keep_args_alive` or the order manager, or the docstring must
   say that the caller keeps them alive. This includes exception paths: if an exception occurs after work was
   submitted but before the gate or marker event exists, the arguments are kept alive (leaked or waited on), not
   released.
7. Flag scalar or dtype handling that changes the number of bytes passed to a kernel or a C call (Python `float` as
   8 bytes for a `float` parameter, `int` values from 2**63 up to 2**64-1, `int` vs `uint8_t` for memset). Name the
   input and the device that give the wrong value.
8. Flag a bug-fix test that would also pass on `master`. Ask for the case that fails without the fix: other-queue
   dependency, out-of-order queue, cleanup not yet run.
9. Flag a test that allocates `MemoryUSMDevice`/`MemoryUSMHost`/`MemoryUSMShared`, needs fp64, a backend (Level
   Zero, OpenCL) or an extension, and does not skip when it is missing. CI runs the tests with DPC++ on the OpenCL
   CPU device, and with AdaptiveCpp on the OpenMP and OpenCL CPU devices. Use the helpers in
   `dpctl/tests/helper/_helper.py` (`skip_if_usm_unsupported`, `get_queue_or_skip`).
10. Flag new public Python names (classes, functions, properties, constants) not exported or documented: `__all__`,
    the package `__init__.py`, the matching `.pxd` for `cimport`, and the `.rst`
    under `docs/doc_sources/api_reference/`. New Cython C-API functions go in `dpctl_capi.rst`.
11. Flag free-threading hazards in Cython/C++: shared caches or maps (`_update_map`, queue/device caches) changed
    outside their lock; a GIL released or reacquired without a comment explaining why; a background thread that takes
    the GIL without checking whether the interpreter is finalizing.
12. Flag a removal or behaviour change of a public API with no deprecation cycle (a `DeprecationWarning`,
    `.. deprecated::` with the next release version, and a changelog entry).
13. Flag timing-dependent assertions in tests of asynchronous work: an assertion that only holds while a kernel is
    still running must be guarded by the event status, or the test must skip when the work finishes too early.
    The same applies to a setting the assertion depends on (a pool or cache option, `DPCTL_*` variables): the test
    sets or clears it. Runtime configuration CI provides (`OCL_ICD_FILENAMES`, `LD_LIBRARY_PATH`) is inherited, not
    touched.

## Do not report
- Formatting and lint that pre-commit enforces: black, isort, flake8 (80 columns), clang-format, cython-lint,
  codespell, bandit, shellcheck, actionlint, gitleaks, pretty-format-toml, end-of-file/trailing-whitespace; and
  unpinned actions or missing workflow `permissions:`, which the zizmor workflow scans on every PR.
- Copyright years: a single creation year per file is correct (gh-2319 removed ranges). Do not ask for a range or
  for this year's date on an existing file, whatever CONTRIBUTING.md says.
- An Intel vs AdaptiveCpp difference without the exact call and file:line that fails to compile or returns a
  different value on one build; `adaptivecpp-build.yml` builds and tests every PR.
- A missing changelog fragment on a `[MAINT]`, CI-only, test-only or docs-only PR; those PRs normally have none.
- dpnp-side follow-ups and code removed with `dpctl.tensor`/`dpctl.program`.
- Binary SPIR-V test inputs (`*.spv`).

## Evidence bar
- Cite file:line for every behavioural claim. For a crash or wrong-value claim, give the call, the device or backend
  (Level Zero, OpenCL CPU, CUDA, AdaptiveCpp) and what happens.
- For a SYCL behaviour claim, name the SYCL 2020 spec rule or the DPC++ extension it relies on. Experimental
  extension behaviour (`ext_oneapi_get_last_event`) is not guaranteed.
- For an ABI claim, name the `.pxd`/header element that moved and the consumer that breaks.
