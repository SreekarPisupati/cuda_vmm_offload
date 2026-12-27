# Project 4: CUDA VMM Zero-Copy Sleep/Wake & Pinned-DMA Offload Profiler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and profile a CUDA Driver API VMM sleep/wake allocator, 20-cycle ghost-memory leak auditor, and double-buffered pinned-DMA + D2H-bypass offload profiler with `nsys`/`ncu` roofline and crossover evidence.

**Architecture:** Native C++17 / CUDA 12.9 Driver API shared library (`vmm_core.dll` / `libvmm_core.so`) + standalone C++ profiler binary (`dma_profiler.exe` / `dma_profiler`), paired with a Python `ctypes` + PyTorch `CUDAPluggableAllocator` / `MemPool` test and audit harness (`src/p4_vmm/`), plus `#ifdef __linux__` `SCM_RIGHTS` IPC for AIKosh.

**Tech Stack:** C++17, CUDA 12.9 Driver & Runtime API (`nvcc`, `cl.exe`, `cuda.lib`), Python 3.12 (`p1-moe-consistency\.venv` / project `.venv`), PyTorch `2.11.0+cu128`, `pytest`, `Nsight Systems 2025.1.3`, `Nsight Compute 2025.2.1`.

**Spec:** `docs/superpowers/specs/2026-12-24-p4-cuda-vmm-offload-design.md`

## GPU Tier Gate Pre-Code Contract
- **Target tier:** `local-4050` (primary local build & profile), `aikosh-5g` / `aikosh-20g` (remote Linux IPC & 20 GB crossover bundle).
- **Tensor shapes & dtypes:** `BF16` / `FP16` / `FP32` expert/KV slabs (`16 MB`–`256 MB` per slab; `1024x4096`–`4096x4096` GEMM-like compute tiles).
- **Batch bounds:** `B in {1, 4, 8, 16}` (`B <= 16` enforced on `local-4050` and `aikosh-5g`).
- **Peak VRAM estimate:** `< 1500 MB` during VMM 20-cycle audit and `< 1200 MB` during DMA profiler (well below `4800 MB` on `local-4050` and `4200 MB` on `aikosh-5g`).
- **Exact numerical tolerance:** Exact byte-pattern / checksum match (`0` bit errors) across VMM wake and DMA transfers; `> 95%` physical VRAM reclamation on sleep; `<= 2 MB` (1 granularity) residual drift across 20 cycles.

## Global Constraints
- Windows (`local-4050`) must compile and run natively with `nvcc` + MSVC `cl.exe`; Linux-only `POSIX_FILE_DESCRIPTOR` / `SCM_RIGHTS` code must be guarded by `#ifdef __linux__`.
- All builds and tests must run cleanly via `python .agents/skills/gpu-tier-gate/scripts/verify_tier.py --tier auto` (exit code `0`).

## Review Focus
1. Unaligned VMM allocation sizes (e.g., `1 MB` or `3 MB` when granularity is `2 MB`) must round up cleanly without `cuMemMap` `CUDA_ERROR_INVALID_VALUE`.
2. Double-sleep or double-wake calls must be idempotent (no double `cuMemRelease` crash or handle leak).
3. `cudaHostRegister` on unaligned or already-pinned host pointers must handle/clean up cleanly without leaking pinned pages.
4. `compute-sanitizer` / `nvcc` on Windows must not fail due to missing `vcvars64.bat` environment in build scripts.
5. Crossover model must handle zero-overlap or small-slab edge cases without division-by-zero.

---

### Task 1: Project Scaffolding & Native Build System
**Files:**
- Create: `c:\dev\p4-cuda-vmm-offload\pyproject.toml`
- Create: `c:\dev\p4-cuda-vmm-offload\build.ps1`
- Create: `c:\dev\p4-cuda-vmm-offload\Makefile` (for Linux `aikosh-5g`/`20g`)
- Create: `c:\dev\p4-cuda-vmm-offload\src\p4_vmm\__init__.py`

### Task 2: CUDA Driver API VMM Core & `CUDAPluggableAllocator`
**Files:**
- Create: `c:\dev\p4-cuda-vmm-offload\csrc\vmm_core.h`
- Create: `c:\dev\p4-cuda-vmm-offload\csrc\vmm_core.cu`
- Create: `c:\dev\p4-cuda-vmm-offload\csrc\vmm_ipc_linux.cpp`
- Create: `c:\dev\p4-cuda-vmm-offload\src\p4_vmm\vmm_bindings.py`
- Test: `c:\dev\p4-cuda-vmm-offload\tests\test_vmm_core.py`

### Task 3: Ghost-Memory & 20-Cycle Sleep/Wake Leak Auditor
**Files:**
- Create: `c:\dev\p4-cuda-vmm-offload\src\p4_vmm\leak_auditor.py`
- Test: `c:\dev\p4-cuda-vmm-offload\tests\test_leak_auditor.py`

### Task 4: Double-Buffered Pinned-DMA & D2H Bypass Profiler
**Files:**
- Create: `c:\dev\p4-cuda-vmm-offload\csrc\dma_profiler.cu`
- Create: `c:\dev\p4-cuda-vmm-offload\src\p4_vmm\crossover.py`
- Test: `c:\dev\p4-cuda-vmm-offload\tests\test_dma_profiler.py`

### Task 5: Nsight (`nsys` / `ncu`), `compute-sanitizer`, & AIKosh Remote Bundle
**Files:**
- Create: `c:\dev\p4-cuda-vmm-offload\scripts\run_profiles.ps1`
- Create: `c:\dev\p4-cuda-vmm-offload\docs\benchmarks.md`
- Verify: `python c:\dev\.agents\skills\gpu-tier-gate\scripts\verify_tier.py --tier auto` exits `0`.
