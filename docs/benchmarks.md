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

### C. Nsight Profiling Artifacts
- **Nsight Systems (`artifacts/dma_overlap.nsys-rep`, `artifacts/nsys_summary.txt`):** Captured `fma_compute_kernel` (32 launches, `328.6 us` avg), `1543.5 MB` H2D across 47 transfers, and `352.3 MB` D2H across 118 transfers.
- **Nsight Compute (`ncu`):** Local non-admin run returned `ERR_NVGPUCTRPERM` (GPU Performance Counters require admin/Developer permission in NVIDIA Control Panel on Windows or Linux root/perf permissions).

---

## 2. Remote Linux / AIKosh (`aikosh-5g` / `aikosh-20g`) Verification Bundle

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
