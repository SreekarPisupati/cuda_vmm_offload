import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import pytest

from p4_vmm.vmm_bindings import default_lib_path


def test_cross_process_posix_fd_ipc_roundtrip():
    if platform.system() != "Linux":
        pytest.skip("Linux POSIX FD IPC test")
    if not default_lib_path().exists():
        pytest.skip("build/libvmm_core.so not built; run make first")

    root = Path(__file__).resolve().parents[1]
    script = root / "scripts" / "ipc_roundtrip.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src") + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    assert result["ok"] is True
    child = result["child"]
    assert child["data_verified"] is True
    assert child["sleep_skips_imported"] is True
    assert child["data_after_sleep_verified"] is True
    assert child["reexport_blocked"] is True
