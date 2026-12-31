"""ctypes bindings and PyTorch CUDAPluggableAllocator bridge for vmm_core."""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VmmStatsSnapshot:
    granularity_bytes: int
    total_va_reserved_bytes: int
    total_physical_mapped_bytes: int
    active_block_count: int
    sleeping_block_count: int
    imported_block_count: int
    cuda_free_bytes: int
    cuda_total_bytes: int
    last_sleep_ms: float
    last_wake_ms: float


class _CVmmStats(ctypes.Structure):
    _fields_ = [
        ("granularity_bytes", ctypes.c_size_t),
        ("total_va_reserved_bytes", ctypes.c_size_t),
        ("total_physical_mapped_bytes", ctypes.c_size_t),
        ("active_block_count", ctypes.c_size_t),
        ("sleeping_block_count", ctypes.c_size_t),
        ("imported_block_count", ctypes.c_size_t),
        ("cuda_free_bytes", ctypes.c_size_t),
        ("cuda_total_bytes", ctypes.c_size_t),
        ("last_sleep_ms", ctypes.c_double),
        ("last_wake_ms", ctypes.c_double),
    ]


def default_lib_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    name = "vmm_core.dll" if platform.system() == "Windows" else "libvmm_core.so"
    return root / "build" / name


class VmmLibrary:
    """Thin wrapper around the native CUDA VMM Driver API shared library."""

    def __init__(self, lib_path: Path | None = None) -> None:
        self.lib_path = Path(lib_path) if lib_path else default_lib_path()
        if not self.lib_path.exists():
            raise FileNotFoundError(
                f"Native VMM library not found at {self.lib_path}. Run build.ps1 or make first."
            )
        if platform.system() == "Windows":
            self._register_windows_cuda_dll_dirs()
        self._lib = ctypes.CDLL(str(self.lib_path))
        self._bind()

    @staticmethod
    def _register_windows_cuda_dll_dirs() -> None:
        candidates: list[Path] = []
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            candidates.append(Path(cuda_path) / "bin")
        nvcc_path = shutil.which("nvcc")
        if nvcc_path:
            candidates.append(Path(nvcc_path).resolve().parent)
        for d in candidates:
            if d.is_dir():
                os.add_dll_directory(str(d))

    def _bind(self) -> None:
        self._lib.vmm_init.argtypes = [ctypes.c_int]
        self._lib.vmm_init.restype = ctypes.c_int

        self._lib.vmm_is_supported.argtypes = [ctypes.c_int]
        self._lib.vmm_is_supported.restype = ctypes.c_int

        self._lib.vmm_get_granularity.argtypes = []
        self._lib.vmm_get_granularity.restype = ctypes.c_size_t

        self._lib.vmm_alloc_raw.argtypes = [ctypes.c_size_t]
        self._lib.vmm_alloc_raw.restype = ctypes.c_void_p

        self._lib.vmm_free_raw.argtypes = [ctypes.c_void_p]
        self._lib.vmm_free_raw.restype = ctypes.c_int

        self._lib.vmm_sleep_all.argtypes = []
        self._lib.vmm_sleep_all.restype = ctypes.c_int

        self._lib.vmm_wake_all.argtypes = []
        self._lib.vmm_wake_all.restype = ctypes.c_int

        self._lib.vmm_get_stats.argtypes = [ctypes.POINTER(_CVmmStats)]
        self._lib.vmm_get_stats.restype = ctypes.c_int

        self._lib.vmm_last_error.argtypes = []
        self._lib.vmm_last_error.restype = ctypes.c_char_p

        self._lib.vmm_ipc_export_fd.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        self._lib.vmm_ipc_export_fd.restype = ctypes.c_int

        self._lib.vmm_ipc_import_fd.argtypes = [
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self._lib.vmm_ipc_import_fd.restype = ctypes.c_int

        self._lib.vmm_ipc_send_fd.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t]
        self._lib.vmm_ipc_send_fd.restype = ctypes.c_int

        self._lib.vmm_ipc_recv_fd.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        self._lib.vmm_ipc_recv_fd.restype = ctypes.c_int

    def init(self, device_id: int = 0) -> None:
        rc = self._lib.vmm_init(device_id)
        if rc != 0:
            raise RuntimeError(f"vmm_init failed (rc={rc}): {self.last_error()}")

    def is_supported(self, device_id: int = 0) -> bool:
        return bool(self._lib.vmm_is_supported(device_id))

    def granularity(self) -> int:
        return int(self._lib.vmm_get_granularity())

    def alloc_raw(self, size_bytes: int) -> int:
        ptr = self._lib.vmm_alloc_raw(size_bytes)
        if not ptr:
            raise RuntimeError(f"vmm_alloc_raw({size_bytes}) failed: {self.last_error()}")
        return int(ptr)

    def free_raw(self, ptr: int) -> None:
        rc = self._lib.vmm_free_raw(ctypes.c_void_p(ptr))
        if rc != 0:
            raise RuntimeError(f"vmm_free_raw({ptr:#x}) failed (rc={rc}): {self.last_error()}")

    def sleep_all(self) -> None:
        rc = self._lib.vmm_sleep_all()
        if rc != 0:
            raise RuntimeError(f"vmm_sleep_all failed (rc={rc}): {self.last_error()}")

    def wake_all(self) -> None:
        rc = self._lib.vmm_wake_all()
        if rc != 0:
            raise RuntimeError(f"vmm_wake_all failed (rc={rc}): {self.last_error()}")

    def stats(self) -> VmmStatsSnapshot:
        raw = _CVmmStats()
        rc = self._lib.vmm_get_stats(ctypes.byref(raw))
        if rc != 0:
            raise RuntimeError(f"vmm_get_stats failed (rc={rc}): {self.last_error()}")
        return VmmStatsSnapshot(
            granularity_bytes=raw.granularity_bytes,
            total_va_reserved_bytes=raw.total_va_reserved_bytes,
            total_physical_mapped_bytes=raw.total_physical_mapped_bytes,
            active_block_count=raw.active_block_count,
            sleeping_block_count=raw.sleeping_block_count,
            imported_block_count=raw.imported_block_count,
            cuda_free_bytes=raw.cuda_free_bytes,
            cuda_total_bytes=raw.cuda_total_bytes,
            last_sleep_ms=raw.last_sleep_ms,
            last_wake_ms=raw.last_wake_ms,
        )

    def last_error(self) -> str:
        msg = self._lib.vmm_last_error()
        return msg.decode("utf-8", errors="replace") if msg else ""

    def ipc_export_fd(self, ptr: int) -> int:
        fd = ctypes.c_int(-1)
        rc = self._lib.vmm_ipc_export_fd(ctypes.c_void_p(ptr), ctypes.byref(fd))
        if rc == 5:
            raise NotImplementedError("POSIX FD VMM IPC is only supported on Linux")
        if rc != 0:
            raise RuntimeError(f"vmm_ipc_export_fd failed (rc={rc}): {self.last_error()}")
        return int(fd.value)

    def ipc_import_fd(self, fd: int, aligned_size: int) -> int:
        ptr = ctypes.c_void_p(0)
        rc = self._lib.vmm_ipc_import_fd(fd, aligned_size, ctypes.byref(ptr))
        if rc == 5:
            raise NotImplementedError("POSIX FD VMM IPC is only supported on Linux")
        if rc != 0:
            raise RuntimeError(f"vmm_ipc_import_fd failed (rc={rc}): {self.last_error()}")
        if not ptr.value:
            raise RuntimeError("vmm_ipc_import_fd returned a null pointer")
        return int(ptr.value)

    def ipc_send_fd(self, socket_path: str, fd: int, aligned_size: int) -> None:
        rc = self._lib.vmm_ipc_send_fd(os.fsencode(socket_path), fd, aligned_size)
        if rc == 5:
            raise NotImplementedError("POSIX FD VMM IPC is only supported on Linux")
        if rc != 0:
            raise RuntimeError(f"vmm_ipc_send_fd failed (rc={rc}): {self.last_error()}")

    def ipc_recv_fd(self, socket_path: str) -> tuple[int, int]:
        fd = ctypes.c_int(-1)
        aligned_size = ctypes.c_size_t(0)
        rc = self._lib.vmm_ipc_recv_fd(
            os.fsencode(socket_path), ctypes.byref(fd), ctypes.byref(aligned_size)
        )
        if rc == 5:
            raise NotImplementedError("POSIX FD VMM IPC is only supported on Linux")
        if rc != 0:
            raise RuntimeError(f"vmm_ipc_recv_fd failed (rc={rc}): {self.last_error()}")
        return int(fd.value), int(aligned_size.value)


def make_pytorch_vmm_mempool(lib_path: Path | None = None):
    """Create a PyTorch CUDAPluggableAllocator + MemPool backed by vmm_malloc/vmm_free."""
    import torch

    path = str(Path(lib_path) if lib_path else default_lib_path())
    allocator = torch.cuda.CUDAPluggableAllocator(path, "vmm_malloc", "vmm_free")
    pool = torch.cuda.MemPool(allocator.allocator())
    return allocator, pool
