"""Cancellable subprocess execution tied to DrugMiner job IDs."""

import os
import signal
import subprocess
import threading
import time
from typing import Dict, Optional, Sequence

from ouroboros_agent.core.job_manager import job_manager

_LOCK = threading.RLock()
_PROCESSES: Dict[str, subprocess.Popen] = {}


def _terminate(process: subprocess.Popen, grace_seconds: float = 5.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        process.terminate()
    try:
        process.wait(timeout=max(0.1, grace_seconds))
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        process.kill()


def cancel_process(job_id: str) -> bool:
    with _LOCK:
        process = _PROCESSES.get(job_id)
    if process is None or process.poll() is not None:
        return False
    _terminate(process)
    return True


def run_cancellable(
    job_id: str,
    command: Sequence[str],
    *,
    cwd: Optional[str] = None,
    env: Optional[dict] = None,
    timeout: Optional[float] = None,
    text: bool = True,
) -> subprocess.CompletedProcess:
    started = time.monotonic()
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        env=env,
        text=text,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    with _LOCK:
        _PROCESSES[job_id] = process
    try:
        while True:
            try:
                stdout, stderr = process.communicate(timeout=0.5)
                return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                if job_manager.is_cancel_requested(job_id):
                    _terminate(process)
                    stdout, stderr = process.communicate()
                    raise RuntimeError("Job cancellation requested")
                if timeout is not None and time.monotonic() - started >= float(timeout):
                    _terminate(process)
                    stdout, stderr = process.communicate()
                    raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
    finally:
        with _LOCK:
            _PROCESSES.pop(job_id, None)
