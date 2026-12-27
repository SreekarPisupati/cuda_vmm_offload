"""20-cycle VMM sleep/wake ghost-memory and physical VRAM leak auditor."""

from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from p4_vmm.vmm_bindings import VmmLibrary, make_pytorch_vmm_mempool


@dataclass(frozen=True)
class CycleRecord:
    cycle: int
    pytorch_allocated_mb: float
    pytorch_reserved_mb: float
    vmm_va_reserved_mb: float
    vmm_phys_mapped_sleep_mb: float
    vmm_phys_mapped_wake_mb: float
    driver_used_active_mb: float
    driver_used_sleep_mb: float
    reclaimed_mb: float
    reclaim_pct: float
    sleep_ms: float
    wake_ms: float


@dataclass(frozen=True)
class AuditSummary:
    cycles: int
    slab_mb: float
    granularity_mb: float
    min_reclaim_pct: float
    mean_reclaim_pct: float
    mean_sleep_ms: float
    mean_wake_ms: float
    max_wake_ms: float
    cycle_sleep_drift_mb: float
    residual_leak_mb: float
    vmm_residual_mapped_mb: float
    va_preserved: bool
    records: list[CycleRecord]


def run_sleep_wake_audit(
    cycles: int = 20,
    slab_mb: int = 256,
    num_tensors: int = 4,
    verify_compute: bool = True,
) -> AuditSummary:
    """Run N sleep/wake cycles under CUDAPluggableAllocator + MemPool and audit physical VRAM."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for leak_auditor")

    max_vram_mb = int(os.environ.get("MAX_VRAM_MB", "4800"))
    if slab_mb > max_vram_mb * 0.6:
        raise ValueError(f"slab_mb={slab_mb} exceeds safe tier budget ({max_vram_mb} MB)")

    vmm = VmmLibrary()
    vmm.init(0)
    allocator, pool = make_pytorch_vmm_mempool(vmm.lib_path)

    torch.cuda.synchronize()
    baseline_stats = vmm.stats()
    baseline_used_bytes = baseline_stats.cuda_total_bytes - baseline_stats.cuda_free_bytes

    per_tensor_bytes = (slab_mb * 1024 * 1024) // num_tensors
    elems_per_tensor = per_tensor_bytes // 2  # bf16 = 2 bytes

    tensors: list[torch.Tensor] = []
    with torch.cuda.use_mem_pool(pool):
        for _ in range(num_tensors):
            t = torch.empty(elems_per_tensor, dtype=torch.bfloat16, device="cuda")
            t.fill_(1.0)
            tensors.append(t)
        del t

    initial_ptrs = [t.data_ptr() for t in tensors]
    torch.cuda.synchronize()

    records: list[CycleRecord] = []
    va_preserved = True
    mb = 1024.0 * 1024.0

    for c in range(1, cycles + 1):
        torch.cuda.synchronize()
        active_stats = vmm.stats()
        driver_used_active = active_stats.cuda_total_bytes - active_stats.cuda_free_bytes
        pt_alloc = torch.cuda.memory_allocated()
        pt_res = torch.cuda.memory_reserved()

        # Sleep: unmap + release physical pages, keep VA alive
        vmm.sleep_all()
        torch.cuda.synchronize()
        sleep_stats = vmm.stats()
        driver_used_sleep = sleep_stats.cuda_total_bytes - sleep_stats.cuda_free_bytes

        # Physical delta relative to active mapped bytes
        delta_from_active = max(0, driver_used_active - driver_used_sleep)
        mapped_mb = active_stats.total_physical_mapped_bytes
        reclaim_pct = (delta_from_active / mapped_mb * 100.0) if mapped_mb > 0 else 0.0

        # Wake: re-create physical handles and re-map onto existing VA
        vmm.wake_all()
        torch.cuda.synchronize()
        wake_stats = vmm.stats()

        if [t.data_ptr() for t in tensors] != initial_ptrs:
            va_preserved = False

        if verify_compute:
            tensors[0].fill_(2.0)
            torch.cuda.synchronize()
            expected = float(elems_per_tensor * 2.0)
            actual = float(tensors[0].sum(dtype=torch.float32).item())
            if abs(actual - expected) > 1e-2 * expected:
                raise AssertionError(f"Cycle {c}: post-wake compute mismatch {actual} vs {expected}")

        records.append(
            CycleRecord(
                cycle=c,
                pytorch_allocated_mb=round(pt_alloc / mb, 2),
                pytorch_reserved_mb=round(pt_res / mb, 2),
                vmm_va_reserved_mb=round(sleep_stats.total_va_reserved_bytes / mb, 2),
                vmm_phys_mapped_sleep_mb=round(sleep_stats.total_physical_mapped_bytes / mb, 2),
                vmm_phys_mapped_wake_mb=round(wake_stats.total_physical_mapped_bytes / mb, 2),
                driver_used_active_mb=round(driver_used_active / mb, 2),
                driver_used_sleep_mb=round(driver_used_sleep / mb, 2),
                reclaimed_mb=round(delta_from_active / mb, 2),
                reclaim_pct=round(reclaim_pct, 2),
                sleep_ms=round(sleep_stats.last_sleep_ms, 3),
                wake_ms=round(wake_stats.last_wake_ms, 3),
            )
        )

    # Free tensors, pool, and allocator caches, then verify 0 residual leak
    tensors.clear()
    del pool
    del allocator
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    end_stats = vmm.stats()
    end_used_bytes = end_stats.cuda_total_bytes - end_stats.cuda_free_bytes
    residual_leak_mb = round(max(0, end_used_bytes - baseline_used_bytes) / mb, 2)
    vmm_residual_mapped_mb = round(end_stats.total_physical_mapped_bytes / mb, 2)

    sleep_used = [r.driver_used_sleep_mb for r in records]
    cycle_sleep_drift_mb = round(max(sleep_used) - min(sleep_used), 2) if sleep_used else 0.0

    min_reclaim = min(r.reclaim_pct for r in records)
    mean_reclaim = sum(r.reclaim_pct for r in records) / len(records)
    mean_sleep = sum(r.sleep_ms for r in records) / len(records)
    mean_wake = sum(r.wake_ms for r in records) / len(records)
    max_wake = max(r.wake_ms for r in records)

    return AuditSummary(
        cycles=cycles,
        slab_mb=float(slab_mb),
        granularity_mb=round(baseline_stats.granularity_bytes / mb, 2),
        min_reclaim_pct=round(min_reclaim, 2),
        mean_reclaim_pct=round(mean_reclaim, 2),
        mean_sleep_ms=round(mean_sleep, 3),
        mean_wake_ms=round(mean_wake, 3),
        max_wake_ms=round(max_wake, 3),
        cycle_sleep_drift_mb=cycle_sleep_drift_mb,
        residual_leak_mb=residual_leak_mb,
        vmm_residual_mapped_mb=vmm_residual_mapped_mb,
        va_preserved=va_preserved,
        records=records,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 20-cycle VMM sleep/wake leak audit.")
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--slab-mb", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    summary = run_sleep_wake_audit(cycles=args.cycles, slab_mb=args.slab_mb)
    payload = asdict(summary)
    text = json.dumps(payload, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(
        f"cycles={summary.cycles} slab_mb={summary.slab_mb} "
        f"min_reclaim_pct={summary.min_reclaim_pct}% "
        f"mean_sleep_ms={summary.mean_sleep_ms}ms mean_wake_ms={summary.mean_wake_ms}ms "
        f"residual_leak_mb={summary.residual_leak_mb}MB va_preserved={summary.va_preserved}"
    )


if __name__ == "__main__":
    main()
