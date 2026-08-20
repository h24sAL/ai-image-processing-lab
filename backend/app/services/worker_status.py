"""Study worker process status (PID file + command-line match)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any


def default_worker_pid_file() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "study_worker.pid"


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes

            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            handle = ctypes.windll.kernel32.OpenProcess(
                PROCESS_QUERY_LIMITED_INFORMATION, False, pid
            )
            if handle:
                ctypes.windll.kernel32.CloseHandle(handle)
                return True
            return False
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _command_line_for_pid(pid: int) -> str | None:
    if pid <= 0:
        return None
    if sys.platform == "win32":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter \"ProcessId={pid}\").CommandLine",
                ],
                text=True,
                timeout=8,
                stderr=subprocess.DEVNULL,
            )
            text = (out or "").strip()
            return text or None
        except Exception:  # noqa: BLE001
            return None
    try:
        proc_path = Path(f"/proc/{pid}/cmdline")
        if proc_path.exists():
            raw = proc_path.read_bytes().replace(b"\x00", b" ").decode("utf-8", "replace")
            return raw.strip() or None
    except Exception:  # noqa: BLE001
        return None
    return None


def command_matches_study_worker(command_line: str | None) -> bool:
    if not command_line:
        return False
    normalized = command_line.replace("\\", "/").lower()
    return "app.workers.study_worker" in normalized or "app/workers/study_worker" in normalized


def read_pid_file(pid_file: Path | None = None) -> int | None:
    path = Path(pid_file) if pid_file is not None else default_worker_pid_file()
    if not path.exists():
        return None
    try:
        raw = path.read_text(encoding="utf-8").strip()
        pid = int(raw)
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def latest_job_heartbeat_hint() -> dict[str, Any] | None:
    """Best-effort hint from the most recently heartbeating active job."""
    try:
        from app.services.study_job_store import StudyJobStore

        jobs = StudyJobStore().list_active()
    except Exception:  # noqa: BLE001
        return None
    if not jobs:
        return None
    best = None
    best_hb = ""
    for job in jobs:
        hb = str(job.get("heartbeat_at") or "")
        if hb >= best_hb:
            best_hb = hb
            best = job
    if best is None:
        return None
    return {
        "job_id": best.get("id"),
        "study_id": best.get("study_id"),
        "state": best.get("state"),
        "lease_owner": best.get("lease_owner"),
        "heartbeat_at": best.get("heartbeat_at"),
        "lease_expires_at": best.get("lease_expires_at"),
    }


def get_worker_status(*, pid_file: Path | None = None) -> dict[str, Any]:
    path = Path(pid_file) if pid_file is not None else default_worker_pid_file()
    pid = read_pid_file(path)
    alive = bool(pid and _pid_alive(pid))
    cmdline = _command_line_for_pid(pid) if alive and pid is not None else None
    matches = command_matches_study_worker(cmdline) if alive else False
    running = bool(alive and matches)
    return {
        "running": running,
        "pid": pid if running else (pid if alive else None),
        "pid_file": str(path),
        "pid_file_exists": path.exists(),
        "process_alive": alive,
        "command_matches": matches,
        "command_line": cmdline,
        "heartbeat_hint": latest_job_heartbeat_hint(),
    }
