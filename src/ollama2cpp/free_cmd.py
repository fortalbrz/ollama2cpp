"""The ``free`` command: stop Ollama and our own server so the GPU memory they hold is released.

No CLI parsing lives here (see ``__main__``); :func:`run_free` returns the process exit code. Only Ollama's own
processes (matched by exact executable name) and the server recorded in our pid file are ever stopped.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence

import psutil

from ollama2cpp import constants, optimizer, server, ui
from ollama2cpp.commands import find_server, peek_config, pick_device, server_endpoint
from ollama2cpp.config import Config
from ollama2cpp.hardware import Device

__all__ = ["OLLAMA_PROCESS_NAMES", "find_ollama_processes", "run_free", "stop_processes"]

logger = logging.getLogger(__name__)

OLLAMA_PROCESS_NAMES = frozenset(
    {"ollama", "ollama.exe", "ollama app.exe", "ollama_llama_server", "ollama_llama_server.exe"}
)
_TRAY_PREFIX = "ollama app"  # the Windows tray app restarts the server, so it must be stopped first
KILL_GRACE = 3.0
FREE_WAIT_S = 10.0  # how long to wait for the driver to hand the VRAM back
FREE_POLL_S = 0.5
HOLD_TOLERANCE_MIB = 1024  # other processes may hold this much VRAM (a desktop session) without a warning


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
    killed: list[psutil.Process] = []
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            survivors.append(process)
            continue
        killed.append(process)
    _gone, still_alive = psutil.wait_procs(killed, timeout=KILL_GRACE)
    return [*survivors, *still_alive]


# --- run -----------------------------------------------------------------------------------------------------------


def _settled_device(cfg: Config | None) -> Device | None:
    """Read the device until its free memory stops changing (or ``FREE_WAIT_S`` passes); None when there is no GPU."""
    deadline = time.monotonic() + FREE_WAIT_S
    previous: Device | None = None
    while True:
        device = pick_device(cfg, find_server(cfg))
        if device is None or device.free_mib <= 0 or (previous is not None and device.free_mib == previous.free_mib):
            return device
        if time.monotonic() >= deadline:
            return device
        previous = device
        time.sleep(FREE_POLL_S)


def _show_vram(before: Device | None, after: Device | None, *, ollama_running: bool = False) -> None:
    """Print free VRAM before and after, and say who still holds a lot of it.

    Args:
        before: The device before anything was stopped.
        after: The device once the memory settled.
        ollama_running: Ollama is still running (declined or could not be stopped), so it is the likely holder.
    """
    if before is None or after is None:
        ui.show_notice("info", "No GPU detected; nothing to measure.")
        return
    if before.free_mib <= 0 or after.free_mib <= 0:  # 0 means the backend does not report free memory
        ui.show_notice("info", f"Free VRAM is unknown (the backend does not report it); {after.total_mib} MiB total.")
        return
    freed = f"{before.free_mib} -> {after.free_mib}" if before.free_mib != after.free_mib else str(after.free_mib)
    ui.show_notice("info", f"VRAM free: {freed} MiB of {after.total_mib} MiB ({after.name}).")
    held = after.total_mib - after.free_mib
    if held <= HOLD_TOLERANCE_MIB:
        return
    if ollama_running:
        ui.show_notice("info", f"{held} MiB of VRAM is still in use; Ollama is still running.")
    else:
        ui.show_notice(
            "warn",
            f"{held} MiB of VRAM is still in use by other processes (not Ollama or ollama2cpp); they were left alone.",
        )


def _describe(process: psutil.Process) -> str:
    try:
        return f"{process.name()} ({process.pid})"
    except psutil.Error:
        return f"pid {process.pid}"


def run_free(*, assume_yes: bool = False) -> int:
    """Unload Ollama's models, stop Ollama and our own server, and report the VRAM that came back.

    Declining the question leaves Ollama running; our own server is stopped regardless. Processes that are not
    Ollama's or ours are never touched.

    Args:
        assume_yes: Do not ask before stopping Ollama.

    Returns:
        int: 0 on success or when there was nothing to stop, 1 when an Ollama process could not be stopped.
    """
    cfg, _state = peek_config()
    before = pick_device(cfg, find_server(cfg))
    procs = find_ollama_processes()
    ours = server.describe_running(*server_endpoint(cfg), constants.home())[0] == "ours"
    if not procs and not ours:
        ui.show_notice("info", "Nothing to stop: Ollama and the ollama2cpp server are not running.")
        _show_vram(before, before)
        return 0
    survivors: list[psutil.Process] = []
    ollama_left = False
    if procs:
        if ui.confirm(f"Stop Ollama ({len(procs)} processes)?", assume_yes=assume_yes, default=False):
            optimizer.unload_ollama()  # False only means Ollama is unreachable; its processes are stopped anyway
            survivors = stop_processes(procs)
            if not survivors:
                ui.show_notice("ok", "Stopped Ollama.")
        else:
            ollama_left = True
            ui.show_notice("info", "Left Ollama running.")
    if ours:
        server.stop(constants.home())
        ui.show_notice("ok", "Stopped the ollama2cpp server.")
    if survivors:
        names = ", ".join(_describe(p) for p in survivors)
        ui.show_notice("warn", f"Could not stop: {names}. Close them yourself.")
    _show_vram(before, _settled_device(cfg), ollama_running=ollama_left or bool(survivors))
    return 1 if survivors else 0
