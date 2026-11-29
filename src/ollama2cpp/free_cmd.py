"""The ``free`` command: stop Ollama and our own server so the GPU memory they hold is released.

No CLI parsing lives here (see ``__main__``); :func:`run_free` returns the process exit code. Only Ollama's own
processes (matched by exact executable name) and the server recorded in our pid file are ever stopped.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import psutil

__all__ = ["OLLAMA_PROCESS_NAMES", "find_ollama_processes", "stop_processes"]

logger = logging.getLogger(__name__)

OLLAMA_PROCESS_NAMES = frozenset(
    {"ollama", "ollama.exe", "ollama app.exe", "ollama_llama_server", "ollama_llama_server.exe"}
)
_TRAY_PREFIX = "ollama app"  # the Windows tray app restarts the server, so it must be stopped first
KILL_GRACE = 3.0


def find_ollama_processes() -> list[psutil.Process]:
    """List the running Ollama processes (server, runners and the Windows tray app).

    Returns:
        list[psutil.Process]: Matching processes, the tray app first so it cannot respawn the server.
    """
    found: list[tuple[bool, psutil.Process]] = []
    for process in psutil.process_iter():
        try:
            name = process.name().lower()
        except psutil.Error:
            continue
        if name in OLLAMA_PROCESS_NAMES:
            found.append((not name.startswith(_TRAY_PREFIX), process))
    found.sort(key=lambda item: item[0])  # stable: only the tray app moves
    return [process for _, process in found]


def stop_processes(procs: Sequence[psutil.Process], timeout: float = 10.0) -> list[psutil.Process]:
    """Terminate processes in the given order, then kill the ones still alive after ``timeout``.

    Args:
        procs: Processes to stop (already verified as Ollama's).
        timeout: Seconds to wait after terminate before killing.

    Returns:
        list[psutil.Process]: The processes that could not be stopped (empty on success).
    """
    survivors: list[psutil.Process] = []
    pending: list[psutil.Process] = []
    for process in procs:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            logger.warning("Access denied stopping pid %s", process.pid)
            survivors.append(process)
            continue
        pending.append(process)
    _gone, alive = psutil.wait_procs(pending, timeout=timeout)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            survivors.append(process)
    _gone, alive = psutil.wait_procs([p for p in alive if p not in survivors], timeout=KILL_GRACE)
    return [*survivors, *alive]
