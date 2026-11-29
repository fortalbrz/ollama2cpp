"""Tests for the ``free`` command: Ollama process discovery and shutdown, then the ``run_free`` orchestration."""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psutil
import pytest

from ollama2cpp import free_cmd, optimizer, proc, server, ui
from ollama2cpp.hardware import Device

SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]
STOP_TIMEOUT = 5.0


class StubProcess:
    """A stand-in for ``psutil.Process``.

    ``stubborn`` keeps ``wait`` timing out until ``kill`` is called; ``term_error`` / ``kill_error`` make the
    matching call raise.
    """

    def __init__(
        self,
        name: str,
        pid: int = 1,
        *,
        log: list[str] | None = None,
        deny: bool = False,
        gone: bool = False,
        stubborn: bool = False,
        term_error: Exception | None = None,
        kill_error: Exception | None = None,
    ) -> None:
        self._name = name
        self.pid = pid
        self.log = log if log is not None else []
        self.deny = deny
        self.gone = gone
        self.stubborn = stubborn
        self.killed = False
        self.term_error = term_error
        self.kill_error = kill_error
        self.info = {"name": name}

    def name(self) -> str:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        return self._name

    def terminate(self) -> None:
        if self.deny:
            raise psutil.AccessDenied(self.pid)
        if self.term_error is not None:
            raise self.term_error
        self.log.append(self._name)

    def kill(self) -> None:
        if self.kill_error is not None:
            raise self.kill_error
        self.killed = True
        self.log.append(f"kill:{self._name}")

    def wait(self, timeout: float | None = None) -> int:
        if self.stubborn and not self.killed:
            raise psutil.TimeoutExpired(timeout or 0)
        return 0


def _patch_iter(monkeypatch: pytest.MonkeyPatch, procs: list[StubProcess]) -> None:
    monkeypatch.setattr(psutil, "process_iter", lambda *_a, **_k: iter(procs))


def test_find_matches_only_exact_ollama_names(monkeypatch: pytest.MonkeyPatch) -> None:
    names = ["ollama.exe", "Ollama App.exe", "ollama_llama_server.exe", "ollama2cpp.exe", "python.exe"]
    _patch_iter(monkeypatch, [StubProcess(n, i) for i, n in enumerate(names)])
    found = [p.name() for p in free_cmd.find_ollama_processes()]
    assert found == ["Ollama App.exe", "ollama.exe", "ollama_llama_server.exe"]


def test_find_skips_vanished_process(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_iter(monkeypatch, [StubProcess("ollama.exe", 1, gone=True), StubProcess("ollama", 2)])
    assert [p.pid for p in free_cmd.find_ollama_processes()] == [2]


def test_stop_processes_stops_real_children(reaper: Callable[[proc.Handle], proc.Handle]) -> None:
    children = [reaper(proc.spawn(SLEEPER)) for _ in range(2)]
    survivors = free_cmd.stop_processes([psutil.Process(c.pid) for c in children], timeout=STOP_TIMEOUT)
    assert survivors == []
    assert all(c.wait(timeout=STOP_TIMEOUT) is not None for c in children)


def test_stop_processes_keeps_access_denied(reaper: Callable[[proc.Handle], proc.Handle]) -> None:
    child = reaper(proc.spawn(SLEEPER))
    denied = StubProcess("ollama.exe", 42, deny=True)
    survivors = free_cmd.stop_processes([denied, psutil.Process(child.pid)], timeout=STOP_TIMEOUT)  # type: ignore[list-item]
    assert survivors == [denied]
    assert child.wait(timeout=STOP_TIMEOUT) is not None


def test_stop_processes_terminates_in_given_order() -> None:
    log: list[str] = []
    stubs: list[Any] = [StubProcess(n, i, log=log) for i, n in enumerate(["ollama app.exe", "ollama.exe", "ollama"])]
    free_cmd.stop_processes(stubs, timeout=0.01)
    assert log[:3] == ["ollama app.exe", "ollama.exe", "ollama"]


def test_stop_processes_kills_what_ignores_terminate() -> None:
    log: list[str] = []
    stubborn = StubProcess("ollama.exe", 7, log=log, stubborn=True)
    assert free_cmd.stop_processes([stubborn], timeout=0.01) == []  # type: ignore[list-item]
    assert log == ["ollama.exe", "kill:ollama.exe"]


def test_stop_processes_reports_kill_access_denied_once() -> None:
    stuck = StubProcess("ollama.exe", 7, stubborn=True, kill_error=psutil.AccessDenied(7))
    assert free_cmd.stop_processes([stuck], timeout=0.01) == [stuck]  # type: ignore[list-item]


def test_stop_processes_treats_vanished_as_stopped() -> None:
    on_terminate = StubProcess("ollama.exe", 1, term_error=psutil.NoSuchProcess(1))
    on_kill = StubProcess("ollama", 2, stubborn=True, kill_error=psutil.NoSuchProcess(2))
    assert free_cmd.stop_processes([on_terminate, on_kill], timeout=0.01) == []  # type: ignore[list-item]


# --- run_free ------------------------------------------------------------------------------------------------------


def _gpu(free: int, total: int = 12288) -> Device:
    return Device("CUDA0", "RTX Test", total, free)


@dataclass
class Rig:
    """Scripted seams for ``run_free``; ``calls`` records the order of side effects."""

    procs: list[Any] = field(default_factory=list)
    running: str = "none"
    survivors: list[Any] = field(default_factory=list)
    devices: list[Device | None] = field(default_factory=lambda: [_gpu(2000)])
    confirm: bool = True
    calls: list[str] = field(default_factory=list)
    stopped: list[Any] = field(default_factory=list)


@pytest.fixture
def rig(monkeypatch: pytest.MonkeyPatch) -> Rig:
    state = Rig()

    def pick(_cfg: object, _binary: object) -> Device | None:
        return state.devices.pop(0) if len(state.devices) > 1 else state.devices[0]

    def stop_procs(procs: Any, timeout: float = 10.0) -> list[Any]:
        del timeout
        state.calls.append("stop_processes")
        state.stopped.extend(procs)
        return list(state.survivors)

    def unload() -> bool:
        state.calls.append("unload")
        return True

    def stop_ours(base: object = None, **_kw: Any) -> bool:
        del base
        state.calls.append("server_stop")
        return True

    monkeypatch.setattr(free_cmd, "find_ollama_processes", lambda: list(state.procs))
    monkeypatch.setattr(free_cmd, "stop_processes", stop_procs)
    monkeypatch.setattr(free_cmd, "pick_device", pick)
    monkeypatch.setattr(free_cmd, "find_server", lambda _cfg: None)
    monkeypatch.setattr(free_cmd, "peek_config", lambda: (None, "missing"))
    monkeypatch.setattr(free_cmd, "server_endpoint", lambda _cfg: ("127.0.0.1", 8080))
    monkeypatch.setattr(server, "describe_running", lambda _h, _p, _b=None: (state.running, None))
    monkeypatch.setattr(server, "stop", stop_ours)
    monkeypatch.setattr(optimizer, "unload_ollama", unload)
    monkeypatch.setattr(ui, "confirm", lambda *_a, **_k: state.confirm)
    monkeypatch.setattr(ui.console, "width", 220)
    monkeypatch.setattr(free_cmd, "FREE_WAIT_S", 0.05)
    monkeypatch.setattr(free_cmd, "FREE_POLL_S", 0.01)
    return state


def test_nothing_running_exit_0(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    assert free_cmd.run_free() == 0
    assert "Nothing to stop" in capsys.readouterr().out
    assert rig.calls == []


def test_stops_ollama_and_our_server_in_order(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.procs = [StubProcess("ollama.exe", 1), StubProcess("ollama app.exe", 2)]
    rig.running = "ours"
    assert free_cmd.run_free() == 0
    assert rig.calls == ["unload", "stop_processes", "server_stop"]
    assert "Stopped the ollama2cpp server" in capsys.readouterr().out


def test_unreachable_ollama_still_stops_processes(rig: Rig, monkeypatch: pytest.MonkeyPatch) -> None:
    rig.procs = [StubProcess("ollama.exe", 1)]
    monkeypatch.setattr(optimizer, "unload_ollama", lambda: False)
    assert free_cmd.run_free() == 0
    assert rig.calls == ["stop_processes"]


def test_declined_confirmation_leaves_ollama_but_stops_our_server(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.procs = [StubProcess("ollama.exe", 1)]
    rig.running = "ours"
    rig.confirm = False
    assert free_cmd.run_free() == 0
    assert rig.calls == ["server_stop"]
    assert "Left Ollama running" in capsys.readouterr().out


def test_survivor_gives_exit_1_and_names_it(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    stuck = StubProcess("ollama.exe", 42)
    rig.procs = [stuck]
    rig.survivors = [stuck]
    assert free_cmd.run_free() == 1
    assert "ollama.exe (42)" in capsys.readouterr().out


def test_reports_before_and_after_vram(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.procs = [StubProcess("ollama.exe", 1)]
    rig.devices = [_gpu(2000), _gpu(11000)]
    assert free_cmd.run_free() == 0
    assert "2000 -> 11000 MiB of 12288 MiB" in capsys.readouterr().out


def test_foreign_vram_holder_is_reported_not_killed(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    ollama = StubProcess("ollama.exe", 1)
    rig.procs = [ollama]
    rig.devices = [_gpu(2000), _gpu(8000)]
    assert free_cmd.run_free() == 0
    assert "still in use by other processes" in capsys.readouterr().out
    assert rig.stopped == [ollama]


def test_no_gpu_prints_info(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.procs = [StubProcess("ollama.exe", 1)]
    rig.devices = [None]
    assert free_cmd.run_free() == 0
    assert "No GPU detected" in capsys.readouterr().out


def test_unknown_free_vram_is_not_reported_as_zero(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.procs = [StubProcess("ollama.exe", 1)]
    rig.devices = [_gpu(0), _gpu(0)]
    assert free_cmd.run_free() == 0
    out = capsys.readouterr().out
    assert "Free VRAM is unknown" in out
    assert "still in use" not in out


def test_declined_stop_does_not_blame_other_processes(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    rig.procs = [StubProcess("ollama.exe", 1)]
    rig.confirm = False
    rig.devices = [_gpu(2000), _gpu(2000)]
    assert free_cmd.run_free() == 0
    out = capsys.readouterr().out
    assert "other processes" not in out
    assert "Ollama is still running" in out


def test_survivor_does_not_blame_other_processes(rig: Rig, capsys: pytest.CaptureFixture[str]) -> None:
    stuck = StubProcess("ollama.exe", 42)
    rig.procs = [stuck]
    rig.survivors = [stuck]
    rig.devices = [_gpu(2000), _gpu(2000)]
    assert free_cmd.run_free() == 1
    assert "other processes" not in capsys.readouterr().out
