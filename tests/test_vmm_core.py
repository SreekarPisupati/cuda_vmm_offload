import platform
import pytest

from p4_vmm.vmm_bindings import VmmLibrary


def test_vmm_alloc_sleep_wake_preserves_va_and_reclaims_physical():
    vmm = VmmLibrary()
    vmm.init(0)
    assert vmm.is_supported(0)
    gran = vmm.granularity()
    assert gran >= 2 * 1024 * 1024  # typically 2 MB

    # Unaligned 3 MB request must align cleanly up to 2 * gran (4 MB)
    req_bytes = 3 * 1024 * 1024
    expected_aligned = ((req_bytes + gran - 1) // gran) * gran

    ptr = vmm.alloc_raw(req_bytes)
    assert ptr != 0

    try:
        s_active = vmm.stats()
        assert s_active.active_block_count == 1
        assert s_active.sleeping_block_count == 0
        assert s_active.imported_block_count == 0
        assert s_active.total_va_reserved_bytes == expected_aligned
        assert s_active.total_physical_mapped_bytes == expected_aligned

        # Sleep: VA remains reserved, physical mapped drops to 0
        vmm.sleep_all()
        s_sleep = vmm.stats()
        assert s_sleep.active_block_count == 0
        assert s_sleep.sleeping_block_count == 1
        assert s_sleep.total_va_reserved_bytes == expected_aligned
        assert s_sleep.total_physical_mapped_bytes == 0

        # Idempotent double-sleep must not crash or leak
        vmm.sleep_all()
        assert vmm.stats().sleeping_block_count == 1

        # Wake: VA preserved, physical mapped restored
        vmm.wake_all()
        s_wake = vmm.stats()
        assert s_wake.active_block_count == 1
        assert s_wake.sleeping_block_count == 0
        assert s_wake.total_va_reserved_bytes == expected_aligned
        assert s_wake.total_physical_mapped_bytes == expected_aligned

        # Idempotent double-wake
        vmm.wake_all()
        assert vmm.stats().active_block_count == 1
    finally:
        vmm.free_raw(ptr)

    s_after = vmm.stats()
    assert s_after.active_block_count == 0
    assert s_after.sleeping_block_count == 0
    assert s_after.total_va_reserved_bytes == 0
    assert s_after.total_physical_mapped_bytes == 0


def test_ipc_export_raises_on_windows():
    if platform.system() != "Windows":
        pytest.skip("Windows-specific guard check")
    vmm = VmmLibrary()
    vmm.init(0)
    ptr = vmm.alloc_raw(2 * 1024 * 1024)
    try:
        with pytest.raises(NotImplementedError):
            vmm.ipc_export_fd(ptr)
    finally:
        vmm.free_raw(ptr)


def test_multi_block_sleep_wake_and_free_idempotence():
    vmm = VmmLibrary()
    vmm.init(0)
    gran = vmm.granularity()
    ptrs = [vmm.alloc_raw(gran), vmm.alloc_raw(2 * gran)]
    try:
        s = vmm.stats()
        assert s.active_block_count == 2
        assert s.total_va_reserved_bytes == 3 * gran
        assert s.total_physical_mapped_bytes == 3 * gran

        vmm.sleep_all()
        s = vmm.stats()
        assert s.sleeping_block_count == 2
        assert s.total_physical_mapped_bytes == 0
        assert s.total_va_reserved_bytes == 3 * gran

        vmm.wake_all()
        s = vmm.stats()
        assert s.active_block_count == 2
        assert s.sleeping_block_count == 0
        assert s.total_physical_mapped_bytes == 3 * gran
    finally:
        for p in ptrs:
            vmm.free_raw(p)

    s = vmm.stats()
    assert s.active_block_count == 0
    assert s.total_va_reserved_bytes == 0


def test_free_unknown_pointer_raises_and_keeps_stats_consistent():
    vmm = VmmLibrary()
    vmm.init(0)
    with pytest.raises(RuntimeError, match="not found"):
        vmm.free_raw(0xDEADBEEF)
    assert vmm.stats().active_block_count == 0
    # free_raw(NULL) is a no-op in the C ABI; wrapper should not be called with 0,
    # but double-free of a real pointer must raise cleanly.
    ptr = vmm.alloc_raw(vmm.granularity())
    vmm.free_raw(ptr)
    with pytest.raises(RuntimeError, match="not found"):
        vmm.free_raw(ptr)


def test_sleep_then_free_does_not_double_unmap():
    vmm = VmmLibrary()
    vmm.init(0)
    ptr = vmm.alloc_raw(vmm.granularity())
    vmm.sleep_all()
    detail = vmm.stats().last_sleep_ms
    assert detail >= 0.0
    vmm.free_raw(ptr)
    s = vmm.stats()
    assert s.sleeping_block_count == 0
    assert s.active_block_count == 0
    assert s.total_va_reserved_bytes == 0
