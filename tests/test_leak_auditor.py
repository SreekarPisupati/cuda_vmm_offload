import pytest

from p4_vmm.leak_auditor import run_sleep_wake_audit


def test_20_cycle_sleep_wake_reclaims_over_95_pct_with_zero_leak():
    summary = run_sleep_wake_audit(cycles=20, slab_mb=256, num_tensors=4, verify_compute=True)
    assert summary.va_preserved is True
    assert summary.min_reclaim_pct >= 95.0, f"Reclaim dropped to {summary.min_reclaim_pct}%"
    assert all(r.vmm_phys_mapped_sleep_mb == 0.0 for r in summary.records)
    assert all(r.vmm_phys_mapped_wake_mb >= 256.0 for r in summary.records)
    # PyTorch memory_allocated() stays non-zero during sleep (the ghost-memory gap)
    assert all(r.pytorch_allocated_mb >= 250.0 for r in summary.records)
    # Zero VMM physical mapped bytes and minimal driver residual after cleanup
    assert summary.vmm_residual_mapped_mb == 0.0
    assert summary.cycle_sleep_drift_mb <= 4.0, f"Sleep drift: {summary.cycle_sleep_drift_mb} MB"
    # Windows WDDM cuMemGetInfo includes ~10-12 MB lazy CUDA context/DWM variance
    assert summary.residual_leak_mb <= 16.0, f"Residual leak: {summary.residual_leak_mb} MB"
