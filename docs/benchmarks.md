# Project 4 Benchmarks & Verification (`local-4050` + AIKosh Remote Bundle)

## 1. `local-4050` Measured Results (NVIDIA GeForce RTX 4050 Laptop GPU, SM 8.9, CUDA 12.9)

### A. 20-Cycle CUDA VMM Sleep/Wake Ghost-Memory & Leak Audit (`256 MB` BF16 Slab, `CUDAPluggableAllocator` + `MemPool`)
- **Physical VRAM reclaimed on sleep:** `100.0%` (`min = 100.0%`, `mean = 100.0%` across all 20 cycles; target `>95%`)
- **Virtual address preservation (`tensor.data_ptr()`):** `True` across all 20 cycles (zero VA reallocation, zero disk reload)
- **Ghost-memory gap (`torch.cuda.memory_allocated()` vs. VMM physical mapped):** PyTorch reports `256.0 MB` allocated during sleep while VMM physical mapped bytes drop to `0.0 MB` (matching PyTorch RFC #174227 / vLLM `cumem.py`)
- **Sleep / Wake latency:** `mean_sleep_ms = 1.809 ms`, `mean_wake_ms = 0.335 ms`
- **Leak audit:** `vmm_residual_mapped_mb = 0.0 MB` after cleanup; `cycle_sleep_drift_mb = 2.0 MB` (1 VMM granularity from cycle 1->2 reduction buffer, `0.00 MB` drift across cycles 2..20); `compute-sanitizer --tool memcheck --leak-check full` reported `0 bytes leaked in 0 allocations`, `0 errors`.

### B. Double-Buffered Pinned-DMA & PCIe Roofline (`64 MB` / `128 MB` Slabs)
- **H2D / D2H Bandwidth (`64 MB`):**
  - Pageable `cudaMemcpy`: `8.312 GB/s`
  - `cudaHostRegister` pinned: `12.727 GB/s` (**+53.1%**, **80.81%** of `15.75 GB/s` PCIe 4.0 x8 roofline)
  - `cudaMallocHost` pinned: `12.904 GB/s` (**81.93%** of roofline)
  - Pinned D2H: `13.180 GB/s`
- **Double-Buffered 2-Stream Overlap (`128 MB` = `8 x 16 MB` chunks, `256` FMA iters):**
  - `serial_pageable_ms`: `19.686 ms`
  - `serial_pinned_ms`: `13.820 ms`
  - `overlap_2stream_ms`: `10.890 ms` (**1.81x** over serial pageable, **1.27x** over serial pinned; hides `compute_only_ms = 2.639 ms` behind `h2d_only_ms = 10.424 ms`)
- **Batch-Adaptive D2H Router-Sync Bypass (`L = 28` layers):**
  - `B = 1`: `0.688 ms -> 0.536 ms` (`1.283x`)
  - `B = 4`: `0.789 ms -> 0.602 ms` (`1.311x`)
  - `B = 8`: `0.695 ms -> 0.576 ms` (`1.206x`)
  - `B = 16`: `0.715 ms -> 0.726 ms` (`0.984x`, crossover where compute overtakes per-layer D2H sync)
- **Offload-vs.-Recompute Crossover:**
  - Formula: `AI_crossover = Peak_FLOPS / BW_bytes_per_s = 8.9e12 / 12.727e9 = 699.3 FLOPs/byte`
  - Any tensor/activation reuse with arithmetic intensity `> 699.3 FLOPs/byte` is faster to stream via pinned 2-stream DMA than to recompute.

### C. Cross-Process POSIX FD IPC Round Trip (WSL2 Ubuntu 24.04, same RTX 4050, `-arch=sm_89`)
Source logs: `artifacts/ipc_roundtrip_wsl.log`, `artifacts/ipc_roundtrip_wsl.json`.

- **Path:** parent `vmm_alloc_raw(8 MB)` -> pattern written via `cuMemcpyHtoD_v2` -> `vmm_ipc_export_fd` -> `SCM_RIGHTS` over a Unix socket -> child `vmm_ipc_import_fd` -> all 8,388,608 bytes verified via `cuMemcpyDtoH_v2`.
- **Imported-block guards:** child `vmm_sleep_all()` skipped the imported block (`sleeping = 0`, `imported = 1`, data unchanged); `vmm_wake_all()` left it intact; re-export returned `Cannot re-export an imported VMM block`; `vmm_free_raw` returned both processes to `active = 0`, `imported = 0`, `VA = 0`.
- **Tests:** `PYTHONPATH=src python3 -m pytest tests/test_ipc_linux.py tests/test_vmm_core.py -q` -> `5 passed, 1 skipped` (Windows-only guard skipped on Linux).

### D. Nsight Profiling Artifacts
- **Nsight Systems (`artifacts/nsys_summary.txt`; `.nsys-rep` / `.sqlite` are local outputs of `scripts/run_profiles.ps1` and gitignored):** Captured `fma_compute_kernel` (32 launches, `328.6 us` avg), `1543.5 MB` H2D across 47 transfers, and `352.3 MB` D2H across 118 transfers.
- **Nsight Compute (`ncu`):** Local non-admin runs returned `ERR_NVGPUCTRPERM` on both Windows (Nsight Compute 2025.2.1) and WSL2 Ubuntu (`ncu` 2022.4.1): GPU Performance Counters require host admin/Developer permission in NVIDIA Control Panel on Windows or Linux root/perf permissions. Re-tried 2027-01-01; no counters collected.

---

## 2. Remote Linux / AIKosh (`aikosh-5g` / `aikosh-20g`)

### A. Measured on `aikosh-5g` (NVIDIA A100-SXM4-40GB MIG 1g.5gb, `-arch=sm_80`)
Source logs: `artifacts/aikosh_5g/p4_memcheck.log`, `artifacts/aikosh_5g/p4_pytest.log`.

- **H2D / D2H Bandwidth (`64 MB`):** pageable `12.379 GB/s`, `cudaHostRegister` `23.093 GB/s`, `cudaMallocHost` `26.206 GB/s`, pinned D2H `22.684 GB/s`.
- **2-Stream Overlap (`128 MB`, 256 FMA iters):** serial pageable `98.541 ms`, serial pinned `83.701 ms`, overlap `81.697 ms` (`compute_only = 72.825 ms` dominates `h2d_only = 6.831 ms` on this MIG slice).
- **D2H Bypass (`L = 28`):** `B=1` `1.036x`, `B=4` `1.079x`, `B=8` `1.320x`, `B=16` `1.191x`.
- **Sanitizer:** `compute-sanitizer --tool memcheck --leak-check full`: `0 bytes leaked in 0 allocations`, `0 errors`.
- **Tests:** `4 passed, 1 skipped` (Windows-only IPC guard test skipped). This log predates the three added VMM error-path tests.

### B. Verification Bundle

Copy-pasteable command bundle for Linux A100 MIG (`5 GB` / `20 GB`) with explicit VRAM guards, `compute-sanitizer`, `nsys`, `ncu`, and `POSIX_FILE_DESCRIPTOR` (`SCM_RIGHTS`) builds:

```bash
export GPU_TIER=aikosh-5g
export MAX_VRAM_MB=4200
timeout 300s bash -c '
  make clean && make ARCH=-arch=sm_80 && \
  PYTHONPATH=src pytest -q && \
  compute-sanitizer --tool memcheck --leak-check full ./build/dma_profiler 64 && \
  nsys profile --force-overwrite=true --trace=cuda,osrt --stats=true -o artifacts/aikosh_dma ./build/dma_profiler 256 && \
  ncu --kernel-name fma_compute_kernel --launch-count 1 --section SpeedOfLight ./build/dma_profiler 256
'
```
