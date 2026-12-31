#!/usr/bin/env python3
"""Two-process POSIX FD VMM IPC round-trip test (Linux only).

Parent allocates a VMM block, fills it with a deterministic pattern, exports a
shareable FD, and passes it over a Unix domain socket to a fresh child process.
The child imports the FD, verifies the data through the CUDA Driver API, checks
that sleep/wake leaves imported blocks alone, checks that re-export is rejected,
and frees the imported block.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from p4_vmm.vmm_bindings import VmmLibrary  # noqa: E402


def _load_libcuda():
    names = ["libcuda.so.1", "libcuda.so"]
    found = ctypes.util.find_library("cuda")
    if found:
        names.insert(0, found)
    last_err: Exception | None = None
    lib = None
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError as exc:
            last_err = exc
    if lib is None:
        raise RuntimeError(f"libcuda not found: {last_err}")
    lib.cuMemcpyHtoD_v2.argtypes = [ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t]
    lib.cuMemcpyHtoD_v2.restype = ctypes.c_int
    lib.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
    lib.cuMemcpyDtoH_v2.restype = ctypes.c_int
    lib.cuCtxSynchronize.argtypes = []
    lib.cuCtxSynchronize.restype = ctypes.c_int
    return lib


def _pattern(size: int) -> bytes:
    block = bytes(((i * 131 + 17) & 0xFF) for i in range(4096))
    return (block * ((size + len(block) - 1) // len(block)))[:size]


def _dtoh(cuda, ptr: int, size: int) -> bytes:
    buf = (ctypes.c_ubyte * size)()
    rc = cuda.cuMemcpyDtoH_v2(ctypes.byref(buf), ptr, size)
    if rc != 0:
        raise RuntimeError(f"cuMemcpyDtoH_v2 failed (rc={rc})")
    return bytes(buf)


def run_child(sock_path: str) -> int:
    lib = VmmLibrary()
    cuda = _load_libcuda()
    fd, size = lib.ipc_recv_fd(sock_path)
    try:
        ptr = lib.ipc_import_fd(fd, size)
    finally:
        os.close(fd)

    expected = _pattern(size)
    s_import = lib.stats()
    data_ok = _dtoh(cuda, ptr, size) == expected

    # Imported blocks must be skipped by sleep/wake and stay mapped/readable.
    lib.sleep_all()
    s_sleep = lib.stats()
    sleep_ok = (
        s_sleep.active_block_count == 1
        and s_sleep.imported_block_count == 1
        and s_sleep.sleeping_block_count == 0
        and s_sleep.total_physical_mapped_bytes == size
    )
    data_after_sleep_ok = _dtoh(cuda, ptr, size) == expected
    lib.wake_all()
    s_wake = lib.stats()

    reexport_blocked = False
    try:
        lib.ipc_export_fd(ptr)
    except RuntimeError as exc:
        reexport_blocked = "Cannot re-export" in str(exc)

    lib.free_raw(ptr)
    s_free = lib.stats()
    result = {
        "ok": bool(
            data_ok
            and s_import.imported_block_count == 1
            and s_import.active_block_count == 1
            and sleep_ok
            and data_after_sleep_ok
            and reexport_blocked
            and s_free.active_block_count == 0
            and s_free.imported_block_count == 0
            and s_free.total_va_reserved_bytes == 0
        ),
        "imported_va": hex(ptr),
        "aligned_size": size,
        "data_verified": data_ok,
        "imported_stats": {
            "active": s_import.active_block_count,
            "imported": s_import.imported_block_count,
            "sleeping": s_import.sleeping_block_count,
        },
        "sleep_skips_imported": sleep_ok,
        "data_after_sleep_verified": data_after_sleep_ok,
        "wake_stats": {
            "active": s_wake.active_block_count,
            "imported": s_wake.imported_block_count,
            "sleeping": s_wake.sleeping_block_count,
        },
        "reexport_blocked": reexport_blocked,
        "free_stats": {
            "active": s_free.active_block_count,
            "imported": s_free.imported_block_count,
            "sleeping": s_free.sleeping_block_count,
        },
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


def run_parent() -> int:
    lib = VmmLibrary()
    cuda = _load_libcuda()
    lib.init(0)
    gran = lib.granularity()
    size = 4 * gran
    ptr = lib.alloc_raw(size)
    host = _pattern(size)
    host_buf = (ctypes.c_ubyte * size).from_buffer_copy(host)
    rc = cuda.cuMemcpyHtoD_v2(ptr, ctypes.byref(host_buf), size)
    if rc != 0 or cuda.cuCtxSynchronize() != 0:
        raise RuntimeError(f"parent H2D copy failed (rc={rc})")
    if _dtoh(cuda, ptr, size) != host:
        raise RuntimeError("parent readback did not match pattern")

    fd = lib.ipc_export_fd(ptr)
    sock_path = f"/tmp/p4_vmm_ipc_{os.getpid()}.sock"
    try:
        os.unlink(sock_path)
    except FileNotFoundError:
        pass

    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--child", sock_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10.0
        while not os.path.exists(sock_path) and proc.poll() is None and time.time() < deadline:
            time.sleep(0.02)
        if not os.path.exists(sock_path):
            out, err = proc.communicate(timeout=5)
            raise RuntimeError(f"child did not create socket (rc={proc.returncode}): {out} {err}")
        try:
            lib.ipc_send_fd(sock_path, fd, size)
        finally:
            os.close(fd)
        out, err = proc.communicate(timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"child failed (rc={proc.returncode}): {out} {err}")
        child = json.loads(out.strip().splitlines()[-1])
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        try:
            os.unlink(sock_path)
        except FileNotFoundError:
            pass
        lib.free_raw(ptr)

    s_free = lib.stats()
    result = {
        "ok": bool(
            child.get("ok")
            and s_free.active_block_count == 0
            and s_free.imported_block_count == 0
            and s_free.total_va_reserved_bytes == 0
        ),
        "granularity_bytes": gran,
        "roundtrip_bytes": size,
        "parent_va": hex(ptr),
        "parent_free_stats": {
            "active": s_free.active_block_count,
            "imported": s_free.imported_block_count,
            "sleeping": s_free.sleeping_block_count,
        },
        "child": child,
    }
    print(json.dumps(result, sort_keys=True))
    return 0 if result["ok"] else 1


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        return run_child(sys.argv[2])
    return run_parent()


if __name__ == "__main__":
    raise SystemExit(main())
