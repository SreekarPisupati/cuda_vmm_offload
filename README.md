# CUDA VMM Zero-Copy Sleep/Wake & Pinned-DMA Offload Profiler

Out-of-process GPU memory manager and host-offload profiler for colocated RL trainer / rollout
handoffs. Two questions it answers: can a worker give back its physical HBM on sleep while
keeping its virtual addresses, and when is host offload faster than keeping weights resident?

## Contents

- `csrc/vmm_core.cu`, `csrc/vmm_core.h` — CUDA Virtual Memory Management core
  (`cuMemCreate`, `cuMemAddressReserve`, `cuMemMap`, `cuMemSetAccess`) with sleep / wake reclamation.
- `csrc/vmm_ipc_linux.cpp` — shareable VMM handles across processes (`POSIX_FILE_DESCRIPTOR` / `SCM_RIGHTS`).
- `csrc/dma_profiler.cu` — pageable vs. `cudaHostRegister` vs. `cudaMallocHost` transfers,
  double-buffered stream/event overlap, batch-adaptive router D2H sync bypass.
- `src/p4_vmm/` — Python bindings, leak auditor, crossover model.
- `tests/` — pytest suite (CUDA VMM alloc/sleep/wake, 20-cycle leak audit, DMA profiler, crossover model).
- `docs/benchmarks.md` — full measured results for `local-4050` and the AIKosh command bundle.
- `docs/superpowers/` — design spec and implementation plan.
- `artifacts/` — `nsys` / `compute-sanitizer` / `ncu` logs, JSON sweeps, figures.

## Measured results (RTX 4050 Laptop, 6 GB, SM 8.9, CUDA 12.9)

- **Sleep/wake reclamation:** `100%` of physical VRAM released on sleep across 20 cycles
  (target `>95%`), `tensor.data_ptr()` preserved on every cycle, residual mapped `0.0 MB`,
  `0 bytes leaked` under `compute-sanitizer --tool memcheck --leak-check full`.
  Sleep `1.809 ms`, wake `0.335 ms`.
- **Pinned vs. pageable H2D (`64 MB`):** pageable `8.312 GB/s` -> `cudaHostRegister` `12.727 GB/s`
  (+53.1%, 80.8% of the `15.75 GB/s` PCIe 4.0 x8 roofline), `cudaMallocHost` `12.904 GB/s`.
- **2-stream overlap (`128 MB`, 256 FMA iters):** `19.686 ms` serial pageable -> `10.890 ms`
  overlapped (`1.81x`), hiding `2.639 ms` compute behind `10.424 ms` H2D.
- **Router D2H sync bypass (`L = 28` layers):** `1.283x` at `B = 1`, `1.311x` at `B = 4`,
  `1.206x` at `B = 8`; crossover at `B = 16` (`0.984x`).
- **Offload-vs.-recompute crossover:** `8.9e12 / 12.727e9 = 699.3 FLOPs/byte` against the
  measured `12.727 GB/s` pinned link.
- **A100 MIG 1g.5gb (`aikosh-5g`):** `cudaMallocHost` H2D `26.206 GB/s`, pinned D2H `22.684 GB/s`;
  `pytest`: 4 passed, 1 skipped (Windows-only IPC test); `0 errors`, `0 leaks` under memcheck.

All benchmarks: `docs/benchmarks.md`. Raw logs and figures: `artifacts/`.

## Reproduce

```powershell
./build.ps1                 # builds dma_profiler.exe and the VMM library
pytest -q
./scripts/run_profiles.ps1  # compute-sanitizer memcheck + nsys + ncu
```

```bash
# Linux / A100 MIG tier
make ARCH=-arch=sm_80 && PYTHONPATH=src pytest -q
compute-sanitizer --tool memcheck --leak-check full ./build/dma_profiler 64
```
