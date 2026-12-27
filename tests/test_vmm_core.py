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
