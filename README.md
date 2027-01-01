# P4: CUDA VMM Sleep/Wake & Pinned-DMA Offload Profiler

I built this to answer two concrete questions I kept running into in colocated RL / inference
work on a shared GPU:

1. When a worker finishes a rollout phase, can it hand its physical HBM back to the driver
   while keeping its virtual addresses, so it can wake later without reallocating or reloading?
2. When is streaming data from host memory over PCIe actually cheaper than keeping it resident
   or recomputing it?

The numbers below were measured on my RTX 4050 Laptop (6 GB, SM 8.9, CUDA 12.9) unless noted.
Raw logs, JSON, and figures are in `artifacts/`; the full write-up is in `docs/benchmarks.md`.

## What is in the repo

- `csrc/vmm_core.cu`, `csrc/vmm_core.h` - CUDA Driver API VMM core. Each allocation reserves VA
  with `cuMemAddressReserve` and backs it with a physical handle. `vmm_sleep_all` unmaps and
  releases the physical handle while leaving the VA reserved; `vmm_wake_all` allocates a fresh
  handle and maps it onto the same VA. Also exports the `vmm_malloc` / `vmm_free` C ABI for
  PyTorch's `CUDAPluggableAllocator`.
  - Sleep and wake roll back the blocks they already touched if a step fails partway through.
  - Blocks imported from another process (Linux FD import) are skipped by sleep/wake and
    cannot be re-exported. `VmmStats` reports `imported_block_count` separately.
  - `vmm_last_error` copies the error string under the lock into a thread-local buffer.
- `csrc/vmm_ipc_linux.cpp` - Linux POSIX FD export/import and `SCM_RIGHTS` socket helpers;
  the Windows build returns `VMM_ERR_UNSUPPORTED_OS` for these entry points.
- `scripts/ipc_roundtrip.py` and `tests/test_ipc_linux.py` - two-process Linux test: parent
  exports a VMM block FD over a Unix socket, child imports it with `SCM_RIGHTS`, verifies the
  data, and checks the imported-block sleep/wake and re-export guards.
- `csrc/dma_profiler.cu` - pageable vs. `cudaHostRegister` vs. `cudaMallocHost` transfers,
  double-buffered 2-stream overlap, and a per-layer router D2H sync bypass benchmark.
- `src/p4_vmm/` - ctypes bindings, 20-cycle ghost-memory leak auditor, PCIe crossover model.
- `tests/` - pytest suite: VMM lifecycle/error paths, 20-cycle sleep/wake leak audit, DMA
  profiler, crossover model.
- `docs/benchmarks.md` - full measured results and the AIKosh command bundle.
- `docs/superpowers/` - design spec and original implementation plan.
- `artifacts/` - checked-in JSON/logs/figures. The `nsys` `.nsys-rep` and `.sqlite` files are
  local outputs of `scripts/run_profiles.ps1` (the summary text is checked in).

## Measured results (RTX 4050 Laptop)

**20-cycle sleep/wake on a 256 MB BF16 slab** via `CUDAPluggableAllocator` + `MemPool`:

- Physical VRAM reclaimed on sleep: `100.0%` every cycle (min and mean), residual VMM mapped
  `0.0 MB` after cleanup, `tensor.data_ptr()` unchanged across all 20 cycles.
- Mean sleep `1.809 ms`, mean wake `0.335 ms` (max `0.769 ms`).
- PyTorch still reports `256.0 MB` allocated during sleep while VMM physical mapped bytes drop
  to `0.0 MB` - that is the ghost-memory gap this repo exists to expose.
- `compute-sanitizer --tool memcheck --leak-check full`: `0 bytes leaked in 0 allocations`,
  `0 errors`.

**Pinned vs. pageable H2D (`64 MB`):**

| Transfer | GB/s | Share of 15.75 GB/s PCIe 4.0 x8 |
|---|---|---|
| pageable `cudaMemcpy` | 8.312 | 52.8% |
| `cudaHostRegister` pinned | 12.727 | 80.8% |
| `cudaMallocHost` pinned | 12.904 | 81.9% |
| pinned D2H | 13.180 | 83.7% |

`cudaHostRegister` H2D is 1.53x pageable. That gap is why the pinned bytes per second, not the
marketing link rate, is what goes into the offload-vs-recompute decision.

**2-stream double-buffered overlap (`128 MB` = 8 x 16 MB chunks, 256 FMA iters):**

- serial pageable `19.686 ms` -> serial pinned `13.820 ms` -> overlapped `10.890 ms`.
- `1.81x` over serial pageable, `1.27x` over serial pinned; `2.639 ms` of compute is hidden
  behind `10.424 ms` of H2D.

**Per-layer router D2H sync bypass (`L = 28` layers):**

| Batch | Sync ms | Bypass ms | Speedup |
|---|---|---|---|
| 1 | 0.688 | 0.536 | 1.283x |
| 4 | 0.789 | 0.602 | 1.311x |
| 8 | 0.695 | 0.576 | 1.206x |
| 16 | 0.715 | 0.726 | 0.984x |

The bypass wins at small batches and flips at `B = 16`, where per-layer compute exceeds the
sync cost. It is a batch-dependent optimization, not a blanket win.

**Offload-vs.-recompute crossover:** with the measured `12.727 GB/s` pinned link and the 8.9
TFLOPS FP32 peak, the crossover is `8.9e12 / 12.727e9 = 699.3 FLOPs/byte`. Data with reuse
below that is cheaper to recompute or keep resident than to stream over PCIe.

**A100 MIG 1g.5gb (`aikosh-5g`):** `cudaMallocHost` H2D `26.206 GB/s`, pinned D2H `22.684 GB/s`;
`compute-sanitizer` reported `0 leaks`, `0 errors`. On that slice, pageable H2D was already
`12.379 GB/s`, so the pinned gap is much smaller than on the laptop.

**Cross-process POSIX FD IPC (WSL2 Ubuntu 24.04, RTX 4050, driver 621.47):** an 8 MB VMM
block was exported as a shareable FD and passed over a Unix socket to a second process, which
imported it at `0xa00000000`, verified the full payload via `cuMemcpyDtoH`, saw `sleep_all`
skip the imported block without changing its bytes, got `Cannot re-export` on a re-export
attempt, and freed it back to zero active/imported blocks. Log:
`artifacts/ipc_roundtrip_wsl.log`.

## What I take from this

- VA-preserving sleep/wake works and is cheap on this GPU: ~1.8 ms sleep, ~0.34 ms wake for a
  256 MB slab, with 100% of physical pages returned each time. PyTorch's allocator counters
  stay at 256 MB the whole time, which is exactly why measuring `cuMemGetInfo` mattered.
- Pinned H2D (12.7 GB/s) is ~1.53x pageable on this laptop and ~81% of the PCIe 4.0 x8
  roofline. Double buffering hides the compute I gave it (2.6 ms) but is still link-bound.
- The crossover model says offload only pays off for high-reuse data (>699 FLOPs/byte here).
  For most decode/activation reuse in this range, recompute or residency is the better call.
- D2H sync bypass is a real 1.2-1.3x at batches 1-8 and a loss at 16. Worth gating on batch size.

## Caveats

- The sleep/wake, DMA, and leak-audit measurements are single-process on one GPU. The Linux
  POSIX-FD export/import path in `vmm_ipc_linux.cpp` has now been tested end-to-end across two
  processes on WSL2 Ubuntu 24.04 (`scripts/ipc_roundtrip.py`,
  `artifacts/ipc_roundtrip_wsl.log`); it has not yet been rerun on the AIKosh A100 MIG tier.
- The D2H bypass timings come from the synthetic per-layer loop in `dma_profiler.cu`, not from
  a live vLLM/SGLang router.
- Local `ncu` fails with `ERR_NVGPUCTRPERM` on both the Windows host and WSL2 Ubuntu
  (`ncu` 2022.4.1) because GPU performance counters need host admin/Developer permission, so
  there is no ncu roofline in `artifacts/`. The `nsys` summary and
  compute-sanitizer logs are checked in.
- The AIKosh `p4_pytest.log` predates the three added VMM error-path tests and reads `4 passed,
  1 skipped` (the Windows-only IPC guard test is skipped on Linux).

## Reproduce

```powershell
./build.ps1                 # builds build\dma_profiler.exe and build\vmm_core.dll
pytest -q                   # 8 tests on Windows (needs torch + pytest)
./scripts/run_profiles.ps1  # compute-sanitizer memcheck + nsys + ncu
```

```bash
# Linux / A100 MIG tier
make ARCH=-arch=sm_80 && PYTHONPATH=src pytest -q
make ipc-test
compute-sanitizer --tool memcheck --leak-check full ./build/dma_profiler 64
```