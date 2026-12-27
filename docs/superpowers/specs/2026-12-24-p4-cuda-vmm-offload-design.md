# Project 4: CUDA VMM Zero-Copy Sleep/Wake & Pinned-DMA Offload Profiler — Design Spec

**Date:** 2026-12-24  
**Target Repo:** `c:\dev\p4-cuda-vmm-offload`  
**Tiers:** `local-4050` (Windows 11, RTX 4050 6 GB, SM 8.9, `< 4800 MB`), `aikosh-5g` (`< 4200 MB`), `aikosh-20g` (`< 18000 MB`), optional `spot-h100-b200`

## 1. Intent & Why
Colocated LLM training/inference and MoE/KV host-offloading fail in two concrete ways:
1. **Sleep/wake HBM retention (vLLM #48311, #59055; Dynamo GMS #19171; PyTorch RFC #174227):** Frameworks hold virtual/caching-allocator reservations across phase switches. Calling `empty_cache()` or relying on `torch.cuda.memory_allocated()` masks unreleased physical VRAM pages (`cuMemGetInfo`), causing OOMs when another worker wakes up.
2. **Offload PCIe serialization & D2H sync stalls (SGLang #44656; llama.cpp #25859/#26448):** Unpinned pageable host buffers bounce through a staging buffer, single-stream H2D+compute serializes PCIe DMA with SM execution, and per-layer router D2H synchronization stalls small/medium batches.

This project builds a native C++/CUDA Driver API VMM core, a `CUDAPluggableAllocator` + 20-cycle ghost-memory leak auditor, a double-buffered pinned-DMA & batch-adaptive D2H bypass profiler, and Nsight (`nsys`/`ncu`) roofline + offload-vs.-recompute crossover evidence.

## 2. Approaches Considered
- **Approach A (Selected): Native C++/CUDA Driver API Core (`vmm_core.dll` / `libvmm_core.so`) + Standalone C++ Profiler Binaries + Python `CUDAPluggableAllocator` & Audit Harness.**
  - *Why:* Zero PyTorch runtime noise in `nsys`/`ncu` kernel/DMA timelines, direct `CUDAPluggableAllocator` testing (`vmm_malloc`/`vmm_free`), and clean OS split (`#ifdef __linux__` `POSIX_FILE_DESCRIPTOR` + `SCM_RIGHTS` IPC for AIKosh, Windows single-process VMM + DMA profiling on `local-4050`).
- **Approach B (Rejected): PyTorch `pybind11` C++ Extension Only.**
  - *Why not:* `nsys`/`ncu` traces are polluted by PyTorch dispatcher overhead, and decoupling a standalone Linux `SCM_RIGHTS` daemon on AIKosh is harder.
- **Approach C (Rejected): `cuda-python` + Minimal C++ Stub.**
  - *Why not:* `CUDAPluggableAllocator` requires compiled C/C++ function pointers anyway, and Python Driver API calls add jitter to re-attach latency and 2-stream overlap timings.

## 3. Architecture & Components
1. **CUDA VMM Core (`csrc/vmm_core.cu`, `csrc/vmm_core.h`):**
   - Driver API lifecycle: `cuInit`, `cuDevicePrimaryCtxRetain`, `cuMemGetAllocationGranularity` (`CU_MEM_ALLOC_GRANULARITY_MINIMUM`), `cuMemAddressReserve` (VA kept alive across sleep/wake), `cuMemCreate`, `cuMemMap`, `cuMemSetAccess`, `cuMemUnmap`, `cuMemRelease`.
   - Alignment invariant: every allocation size is rounded up to `granularity` (typically 2 MB on WDDM/Linux) so VA ranges never misalign or leak physical handles.
   - `CUDAPluggableAllocator` C ABI exports: `vmm_malloc(size_t, int, cudaStream_t)`, `vmm_free(void*, size_t, int, cudaStream_t)`, plus explicit `vmm_sleep_all()` / `vmm_wake_all()` and `vmm_get_stats()` (VA reserved, physical mapped bytes, `cuMemGetInfo` free/total, sleep/wake latency in ms).
   - Linux-only IPC (`csrc/vmm_ipc_linux.cpp`): `#ifdef __linux__` `cuMemExportToShareableHandle` (`CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR`) + `SCM_RIGHTS` Unix domain socket server/client for `aikosh-5g`/`aikosh-20g`. Windows builds compile a clean stub returning `VMM_ERR_UNSUPPORTED_OS` for cross-process FD export.
2. **Ghost-Memory & Leak Auditor (`src/p4_vmm/leak_auditor.py`):**
   - Drives a 20-cycle sleep/wake loop comparing `torch.cuda.memory_allocated()`, `torch.cuda.memory_reserved()`, VMM physical mapped bytes, and `cuMemGetInfo()` physical free/used delta.
   - Verifies `>95%` physical VRAM reclamation on sleep, zero upward drift across 20 cycles, and fast zero-copy VA-preserving wake re-attach.
   - Tests both `CUDAPluggableAllocator` + `torch.cuda.MemPool` and baseline PyTorch caching allocator to quantify ghost-memory retention.
3. **Double-Buffered Pinned-DMA & D2H Bypass Profiler (`csrc/dma_profiler.cu`, `src/p4_vmm/crossover.py`):**
   - Four H2D+Compute modes over chunked BF16/FP16 expert/KV slabs (bounded `<= 512 MB` total on `local-4050`, well under `4800 MB`):
     1. Pageable `cudaMemcpy` + compute (serial).
     2. `cudaHostRegister` pinned `cudaMemcpy` + compute (serial).
     3. Double-buffered 2-stream (`copy_stream`, `compute_stream`) async `cudaMemcpyAsync` + `cudaEventRecord` / `cudaStreamWaitEvent` overlap.
     4. Batch-adaptive D2H router-sync simulation: per-layer `cudaMemcpyAsync` D2H + `cudaStreamSynchronize` vs. device-side masked/bypassed routing (`B in {1, 4, 8, 16}`).
   - Roofline & Crossover: measures H2D/D2H GB/s vs. theoretical PCIe Gen4 x8/x16 roofline, and computes the exact crossover point where host offload (`T_h2d(bytes)`) beats recomputation (`T_recompute(flops)`).

## 4. Non-Goals & Anti-Goals
- **Non-Goal:** Modifying vLLM or PyTorch C++ source trees directly.
- **Anti-Goal:** Hardcoding Linux-only `<sys/socket.h>` / `POSIX_FILE_DESCRIPTOR` without `#ifdef __linux__` guards, or exceeding `4800 MB` VRAM on `local-4050`.
