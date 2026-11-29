# `free` Command Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `ollama2cpp free`: unload Ollama's models, stop Ollama's processes, stop our own llama-server, and report free VRAM before and after.

**Architecture:** A new module `src/ollama2cpp/free_cmd.py` (same shape as `optimize_cmd.py`: no CLI parsing, `run_free` returns the exit code and prints through `ui`). It reuses `optimizer.unload_ollama`, `server.stop` / `server.describe_running`, and `commands.pick_device`. Ollama processes are found and stopped with `psutil` by exact executable name. A thin typer entry in `__main__.py` calls it through `_finish`.

**Tech Stack:** Python 3.12, typer, rich (`ui`), psutil, pytest (+ `CliRunner`).

**Spec:** [docs/superpowers/specs/2026-11-29-free-command-design.md](../specs/2026-11-29-free-command-design.md)

## Global Constraints

- Never stop a process that is not Ollama (exact names below) or our own recorded llama-server.
- Ollama process names, compared case-insensitively: `ollama`, `ollama.exe`, `ollama app.exe`, `ollama_llama_server`, `ollama_llama_server.exe`.
- Only option: `-y/--yes`. Command name: `free`.
- Nothing running: say so, exit 0.
- Gates (CLAUDE.md fix order): `uv run ruff format .` → `uv run ruff check . --fix` → `uv run pyrefly check` → `uv run pytest -x`; coverage gate `--cov-fail-under=90`.
- Google-style docstrings, lazy `%` logging, no blind `except`, `from __future__ import annotations`.

## Review Focus

1. Nothing is running (no Ollama, no server): exit 0, "nothing to stop" message, no terminate calls. (Task 2)
2. The tray app (`ollama app.exe`) must be terminated before the server processes, or it respawns the server. (Task 1)
3. A process that cannot be stopped (`psutil.AccessDenied`) or already vanished (`NoSuchProcess`): no traceback; the other processes are still stopped; exit 1 only if one survives. (Task 1, Task 2)
4. Ollama is unreachable (unload returns False) but its processes exist: still stop them. (Task 2)
5. A foreign process holds VRAM afterwards: warn that it was left alone, never kill it. (Task 2)
6. No GPU detected: no crash, an info line instead of the before/after numbers. (Task 2)

---

### Task 1: Find and stop Ollama's processes

**Files:**
- Create: `src/ollama2cpp/free_cmd.py`
- Test: `tests/test_free_cmd.py`

**Interfaces:**
- Produces:
  - `OLLAMA_PROCESS_NAMES: frozenset[str]` (the lower-cased names above).
  - `find_ollama_processes() -> list[psutil.Process]`: every running process whose lower-cased `name()` is in `OLLAMA_PROCESS_NAMES`, tray app (`ollama app.exe`) first; unreadable or vanished processes are skipped.
  - `stop_processes(procs: Sequence[psutil.Process], timeout: float = 10.0) -> list[psutil.Process]`: terminate in the given order, `psutil.wait_procs(timeout)`, kill survivors, return the processes still alive (empty on success). `NoSuchProcess` counts as stopped; `AccessDenied` leaves the process in the returned list.

- [ ] **Step 1: Write failing tests** in `tests/test_free_cmd.py`:
  - `test_find_matches_only_exact_ollama_names`: monkeypatch `psutil.process_iter` to yield stubs named `"ollama.exe"`, `"Ollama App.exe"`, `"ollama_llama_server.exe"`, `"ollama2cpp.exe"`, `"python.exe"`; assert the result's names are exactly the first three, with the tray app first.
  - `test_find_skips_vanished_process`: a stub whose `name()` raises `psutil.NoSuchProcess(1)` is skipped, others still returned.
  - `test_stop_processes_stops_real_children`: spawn two `[sys.executable, "-c", "import time; time.sleep(60)"]` with `proc.spawn` + the `reaper` fixture (tests/conftest.py), wrap in `psutil.Process`, call `stop_processes(..., timeout=5)`; assert returned list is empty and `p.poll()` is not None for both.
  - `test_stop_processes_keeps_access_denied`: a stub whose `terminate()` raises `psutil.AccessDenied` is returned in the survivors list, and a second stub (real child) is still stopped.
  - `test_stop_processes_terminates_in_given_order`: stubs recording `terminate()` calls into a shared list; assert the order equals the input order.

- [ ] **Step 2: Run** `uv run pytest tests/test_free_cmd.py -x` — Expected: FAIL (`ModuleNotFoundError: ollama2cpp.free_cmd`).

- [ ] **Step 3: Implement** the two functions plus the constant in `src/ollama2cpp/free_cmd.py` (module docstring in the style of `optimize_cmd.py`, `__all__ = ["OLLAMA_PROCESS_NAMES", "find_ollama_processes", "run_free", "stop_processes"]` — `run_free` is added in Task 2, so list it only then). Use `psutil.process_iter()` and catch `psutil.Error` per process; sort so names starting with `"ollama app"` come first (stable otherwise). In `stop_processes`, after `wait_procs`, `kill()` survivors and `wait_procs` once more (grace 3 s, mirror `server._terminate_tree`).

- [ ] **Step 4: Run** `uv run pytest tests/test_free_cmd.py -x` — Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ollama2cpp/free_cmd.py tests/test_free_cmd.py
git commit -m "feat(free): find and stop Ollama processes"
```

---

### Task 2: `run_free` orchestration and VRAM report

**Files:**
- Modify: `src/ollama2cpp/free_cmd.py`
- Test: `tests/test_free_cmd.py`

**Interfaces:**
- Consumes (Task 1): `find_ollama_processes() -> list[psutil.Process]`, `stop_processes(procs, timeout) -> list[psutil.Process]`.
- Consumes (existing): `commands.peek_config() -> tuple[Config | None, ConfigState]`, `commands.find_server(cfg) -> Path | None`, `commands.pick_device(cfg, binary) -> Device | None`, `commands.server_endpoint(cfg) -> tuple[str, int]`, `server.describe_running(host, port, base) -> tuple[str, str | None]` (state `"ours"` when our server runs), `server.stop(base) -> bool`, `optimizer.unload_ollama() -> bool`, `ui.confirm(question, *, assume_yes, default) -> bool`, `ui.show_notice(level, message)`, `constants.home()`. Import `pick_device`/`find_server`/`peek_config`/`server_endpoint` by name from `ollama2cpp.commands` (as `optimize_cmd.py` does) so tests can monkeypatch them on `free_cmd`.
- Produces: `run_free(*, assume_yes: bool = False) -> int` (0 on success or nothing to do, 1 when an Ollama process could not be stopped); module constants `FREE_WAIT_S = 10.0`, `FREE_POLL_S = 0.5`, `HOLD_TOLERANCE_MIB = 1024`.

Behavior of `run_free`, in order:
1. Read `peek_config()`, take the VRAM reading `before = pick_device(cfg, find_server(cfg))` (may be None).
2. `procs = find_ollama_processes()`; `ours = server.describe_running(*server_endpoint(cfg), constants.home())[0] == "ours"`.
3. If neither: `ui.show_notice("info", "Nothing to stop: Ollama and the ollama2cpp server are not running.")`, show the VRAM line (step 7), return 0.
4. If `procs`: `ui.confirm(f"Stop Ollama ({len(procs)} processes)?", assume_yes=assume_yes, default=False)`. If declined: `show_notice("info", "Left Ollama running.")`, `procs = []`. Otherwise call `optimizer.unload_ollama()` (ignore the result; a False only means Ollama is unreachable) then `stop_processes(procs)`.
5. If `ours`: `server.stop(constants.home())` and `show_notice("ok", "Stopped the ollama2cpp server.")`.
6. If survivors remain: `show_notice("warn", ...)` naming them (`name (pid)`), result code 1.
7. VRAM report: poll `pick_device` every `FREE_POLL_S` until two consecutive `free_mib` readings are equal or `FREE_WAIT_S` passes (skip polling when `before is None`). Print `VRAM free: {before.free_mib} -> {after.free_mib} MiB of {after.total_mib} MiB ({after.name})`. If `after.total_mib - after.free_mib > HOLD_TOLERANCE_MIB`: `show_notice("warn", f"{held} MiB of VRAM is still in use by other processes (not Ollama or ollama2cpp); they were left alone.")`. When `before is None`: `show_notice("info", "No GPU detected; nothing to measure.")`.

- [ ] **Step 1: Write failing tests** in `tests/test_free_cmd.py`. Monkeypatch on `free_cmd`: `find_ollama_processes`, `stop_processes` (record calls, return a configurable survivor list), `pick_device` (return a scripted sequence of `Device`s), `find_server` (→ None), `peek_config` (→ `(None, "missing")`), `server_endpoint` (→ `("127.0.0.1", 8080)`); and on `server`: `describe_running`, `stop`; on `optimizer`: `unload_ollama`; set `FREE_WAIT_S = 0.05` and `FREE_POLL_S = 0.01`. Capture output with `capsys`/`ui.console` the way `tests/test_cli_commands.py` does (see its `_wide_console` fixture). Tests, named after Review Focus:
  - `test_nothing_running_exit_0`: no processes, `("none", None)`; assert return 0, output contains `"Nothing to stop"`, `stop_processes` and `server.stop` not called.
  - `test_stops_ollama_and_our_server_in_order`: two procs + `("ours", "m")`; assert call order `unload_ollama` → `stop_processes` → `server.stop`, return 0, output contains `"Stopped the ollama2cpp server"`.
  - `test_unreachable_ollama_still_stops_processes`: `unload_ollama` returns False; `stop_processes` still called.
  - `test_declined_confirmation_leaves_ollama_but_stops_our_server`: monkeypatch `ui.confirm` → False; `stop_processes`/`unload_ollama` not called, `server.stop` called, output contains `"Left Ollama running"`.
  - `test_survivor_gives_exit_1_and_names_it`: `stop_processes` returns one stub (name `"ollama.exe"`, pid 42); return 1, output contains `"ollama.exe (42)"`.
  - `test_reports_before_and_after_vram`: devices scripted `free 2000` then `free 11000` then `free 11000`; output contains `"2000 -> 11000 MiB of 12288 MiB"`.
  - `test_foreign_vram_holder_is_reported_not_killed`: after-device `total 12288, free 8000`; output contains `"still in use by other processes"`; `stop_processes` called only with the Ollama list.
  - `test_no_gpu_prints_info`: `pick_device` → None with an Ollama proc present; return 0, output contains `"No GPU detected"`.

- [ ] **Step 2: Run** `uv run pytest tests/test_free_cmd.py -x` — Expected: FAIL (`AttributeError: ... has no attribute 'run_free'`).

- [ ] **Step 3: Implement** `run_free` (and constants, add `"run_free"` to `__all__`) in `src/ollama2cpp/free_cmd.py` following the behavior list above; keep helpers (`_settled_device`, `_vram_report`) private and small. Output wording is free except for the substrings the tests pin.

- [ ] **Step 4: Run** `uv run pytest tests/test_free_cmd.py -x` — Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ollama2cpp/free_cmd.py tests/test_free_cmd.py
git commit -m "feat(free): run_free stops Ollama and our server and reports VRAM"
```

---

### Task 3: CLI entry, README, full gate

**Files:**
- Modify: `src/ollama2cpp/__main__.py` (add after `stop`, ~line 169; add `free_cmd` to the `ollama2cpp` import line)
- Modify: `README.md` (commands table, ~line 62 after the `stop` row; examples block)
- Test: `tests/test_cli_commands.py` (append a section `# --- free ---`)

**Interfaces:**
- Consumes (Task 2): `free_cmd.run_free(*, assume_yes: bool = False) -> int`.
- Produces: CLI command `ollama2cpp free [-y/--yes]`.

- [ ] **Step 1: Write failing tests** in `tests/test_cli_commands.py`, using the existing `rig` fixture and `rig.invoke`; monkeypatch `free_cmd.find_ollama_processes` → `[]` so no real Ollama is touched:
  - `test_free_nothing_running_exit_0`: `rig.invoke("free")` → exit code 0, output contains `"Nothing to stop"`.
  - `test_free_passes_yes_flag`: monkeypatch `free_cmd.run_free` with a recorder; `rig.invoke("free", "-y")` → recorder saw `assume_yes=True`.
  - `test_free_stops_our_server`: `rig.running = ("ours", BIG)`; `rig.invoke("free")` → exit 0, `rig.stops == [1]`.

- [ ] **Step 2: Run** `uv run pytest tests/test_cli_commands.py -k free -x` — Expected: FAIL (`No such command 'free'`).

- [ ] **Step 3: Implement** in `__main__.py`:

```python
@app.command()
def free(
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Do not ask before stopping Ollama.")] = False,
) -> None:
    """Stop Ollama and our llama-server and free the VRAM they hold (other processes are left alone)."""
    _finish(lambda: free_cmd.run_free(assume_yes=yes))
```

  README: add the row `| \`free\` | Unload Ollama's models, stop Ollama and the ollama2cpp server, and show the VRAM freed. Other GPU users are never touched. | \`-y/--yes\` |` after the `stop` row, and `uv run ollama2cpp free` to the examples block.

- [ ] **Step 4: Run the full gate** in CLAUDE.md order: `uv run ruff format .`, `uv run ruff check . --fix`, `uv run pyrefly check`, `uv run pytest -x`. Expected: all clean, tests pass, coverage ≥ 90%. Fix any lint/type findings in the new files.

- [ ] **Step 5: Smoke test by hand** (real machine): `uv run ollama2cpp free --help` shows the command; `uv run ollama2cpp free` with Ollama and the server stopped prints "Nothing to stop" and the VRAM line.

- [ ] **Step 6: Commit**

```bash
git add src/ollama2cpp/__main__.py README.md tests/test_cli_commands.py
git commit -m "feat(free): add the free command to the CLI and README"
```
