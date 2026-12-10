import pytest

import dpctl


@pytest.fixture(scope="session")
def dpctl_c_extension(tmp_path_factory):
    import os
    import os.path
    import shutil
    import subprocess
    import sys
    import sysconfig
    import warnings

    curr_dir = os.path.dirname(__file__)
    dr = tmp_path_factory.mktemp("_c_ext")
    for fn in ["_c_ext.c", "setup_c_ext.py"]:
        shutil.copy(
            src=os.path.join(curr_dir, fn),
            dst=dr,
            follow_symlinks=False,
        )
    res = subprocess.run(
        [sys.executable, "setup_c_ext.py", "build_ext", "--inplace"],
        cwd=dr,
        env=os.environ,
    )
    if res.returncode == 0:
        import glob
        from importlib.util import module_from_spec, spec_from_file_location

        sfx = sysconfig.get_config_vars()["EXT_SUFFIX"]
        pth = glob.glob(os.path.join(dr, "_c_ext*" + sfx))
        if not pth:
            pytest.fail("C extension was not built")
        spec = spec_from_file_location("_c_ext", pth[0])
        # fails if the module re-enables the GIL on a free-threaded build
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            builder_module = module_from_spec(spec)
            spec.loader.exec_module(builder_module)
        return builder_module
    else:
        pytest.fail("C extension could not be built")


def test_c_headers(dpctl_c_extension):
    try:
        q = dpctl.SyclQueue()
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip()

    assert dpctl_c_extension.is_sycl_queue(q)
    assert dpctl_c_extension.check_queue_ref(q)


def test_c_memory_pool(dpctl_c_extension):
    import dpctl.memory as dpm

    try:
        q = dpctl.SyclQueue()
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip()

    limit = dpm.get_cache_limit()
    dpm.set_cache_limit(None)
    try:
        dpm.empty_cache()
        first, second = dpctl_c_extension.pool_roundtrip(q, 3 * 1024 + 17)
    finally:
        dpm.set_cache_limit(limit)
    assert first == second


def test_c_memory_pool_record_use(dpctl_c_extension):
    import dpctl.memory as dpm

    try:
        q = dpctl.SyclQueue()
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip()

    limit = dpm.get_cache_limit()
    dpm.set_cache_limit(None)
    try:
        ev = dpctl.SyclEvent()
        res = dpctl_c_extension.pool_record_use(q, ev, 3 * 1024 + 17)
        ev.wait()
    finally:
        dpm.set_cache_limit(limit)
    assert res == (1, 1, 1)


def test_c_memory_pool_is_owned_by(dpctl_c_extension):
    import dpctl.memory as dpm

    try:
        q = dpctl.SyclQueue()
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip()
    in_order = dpctl.get_device_cached_in_order_queue(
        (q.sycl_context, q.sycl_device)
    )

    n = 3 * 1024 + 17
    limit = dpm.get_cache_limit()
    dpm.set_cache_limit(None)
    try:
        owned = dpctl_c_extension.pool_is_owned_by(in_order, in_order, n)
        other = dpctl_c_extension.pool_is_owned_by(in_order, q, n)
        unowned = dpctl_c_extension.pool_is_owned_by(q, q, n)
    finally:
        dpm.set_cache_limit(limit)
    assert owned == (1, 1)
    assert other == (0, 1)
    assert unowned == (0, 1)


def test_c_memory_pool_does_not_wait_over_pending_limit_with_gil(
    dpctl_c_extension,
):
    import dpctl.memory as dpm
    from dpctl.memory._memory import _get_pending_limit, _set_pending_limit

    try:
        q = dpctl.SyclQueue()
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip()

    limit = dpm.get_cache_limit()
    ratio, floor, headroom = _get_pending_limit()
    dpm.set_cache_limit(None)
    _set_pending_limit(ratio=0, floor=0)
    complete = dpctl.event_status_type.complete
    observed = False
    try:
        n = 48 * 1024 * 1024 + 17
        q.keep_args_alive(()).wait()
        # more work each time it completes too soon to tell
        for count in (64, 512, 4096):
            dpm.empty_cache()
            m = dpm.MemoryUSMDevice(n, queue=q)
            ev = None
            for _ in range(count):
                ev = q.memset_async(m, 0, n, [ev] if ev else [])
            gate = q.keep_args_alive((m,), [ev])
            del m
            # the extension holds the GIL while it allocates
            dpctl_c_extension.pool_roundtrip(q, n)
            # waiting would have needed the work to complete
            observed = gate.execution_status != complete
            gate.wait()
            if observed:
                break
    finally:
        dpm.set_cache_limit(limit)
        _set_pending_limit(
            ratio=ratio,
            floor=-1 if floor is None else floor,
            headroom=headroom,
        )
    if not observed:
        pytest.skip("The work completed too soon to tell whether it waited")


def test_c_memory_pool_does_not_wait_with_gil(dpctl_c_extension):
    import dpctl.memory as dpm
    from dpctl.memory._memory import _get_fail_fast, _set_fail_fast

    try:
        q = dpctl.SyclQueue()
    except (dpctl.SyclDeviceCreationError, dpctl.SyclQueueCreationError):
        pytest.skip()

    limit = dpm.get_cache_limit()
    fail_fast = _get_fail_fast()
    dpm.set_cache_limit(None)
    # so that the failing allocation reaches the waiting path
    _set_fail_fast(False)
    complete = dpctl.event_status_type.complete
    observed = False
    try:
        n = 40 * 1024 * 1024 + 17
        # compiles the keep-alive kernel
        q.keep_args_alive(()).wait()
        # more work each time it completes too soon to tell
        for count in (32, 256, 2048):
            dpm.empty_cache()
            m = dpm.MemoryUSMDevice(n, queue=q)
            ev = None
            for _ in range(count):
                ev = q.memset_async(m, 0, n, [ev] if ev else [])
            gate = q.keep_args_alive((m,), [ev])
            del m
            # the extension holds the GIL while it allocates
            with pytest.raises(MemoryError):
                dpctl_c_extension.pool_roundtrip(q, 1 << 62)
            pending = dpm.get_pool_stats(q, "device")["pending_bytes"]
            # the block stays pending while the work runs
            observed = gate.execution_status != complete
            gate.wait()
            if observed:
                break
    finally:
        dpm.set_cache_limit(limit)
        _set_fail_fast(fail_fast)
    if not observed:
        pytest.skip("The work completed too soon to tell whether it waited")
    assert pending >= n
