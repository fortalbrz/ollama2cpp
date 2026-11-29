"""Tests for the ``free`` command: Ollama process discovery and shutdown, then the ``run_free`` orchestration."""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import psutil
import pytest

from ollama2cpp import free_cmd, proc

SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]
STOP_TIMEOUT = 5.0


class StubProcess:
    """A stand-in for ``psutil.Process`` that records ``terminate`` calls."""

    def __init__(
        self, name: str, pid: int = 1, *, log: list[str] | None = None, deny: bool = False, gone: bool = False
    ) -> None:
        self._name = name
        self.pid = pid
        self.log = log if log is not None else []
        self.deny = deny
        self.gone = gone
        self.info = {"name": name}

    def name(self) -> str:
        if self.gone:
            raise psutil.NoSuchProcess(self.pid)
        return self._name

    def terminate(self) -> None:
        if self.deny:
            raise psutil.AccessDenied(self.pid)
        self.log.append(self._name)

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int:
        del timeout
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
