# `free` command — design (approved 2026-11-29)

## Intent
One CLI command that stops the Ollama server (if running) and frees the GPU VRAM held by things ollama2cpp knows
about, so a benchmark or a big model can use the whole GPU.

## Goals
- Unload Ollama models (`keep_alive: 0`), then stop Ollama's processes, then stop our own llama-server.
- Print free VRAM before and after.
- Nothing running: say so, exit 0.

## Non-goals / anti-goals
- Never kill processes that are not Ollama or our own llama-server (foreign VRAM holders are only reported).
- No uninstalling/disabling of Ollama services or autostart.

## Constraints
- Ollama has no shutdown API; stop by exact executable name (`ollama.exe`, `ollama app.exe`,
  `ollama_llama_server.exe`; `ollama`, `ollama_llama_server` elsewhere). The tray app must go too or it respawns the server.
- All process launching goes through `proc.py`. Free VRAM via `hardware.detect_devices` / `commands.pick_device`.
- Repo gates: ruff format/check, pyrefly, pytest with 90% coverage.

## Approaches
1. **New `free` command (chosen):** unload → kill Ollama by name → `server.stop` → report VRAM.
2. Flags on `stop` (`stop --ollama`): rejected, `stop` is documented as "never touches other processes".
3. Kill by listing GPU PIDs (`nvidia-smi`): rejected, vendor-specific and can hit foreign processes.

## Decisions
- Name `free`; only option `-y/--yes`. Asks before killing Ollama unless `-y`; without a TTY it follows the repo's
  `ui.confirm` convention (no question possible, so it proceeds). Declining leaves Ollama running; our own server is
  still stopped (builder's call, 2026-11-29).
- Ollama processes are found and stopped with `psutil` (already a dependency, used by `server.py`) instead of
  `taskkill`/`pkill` through `proc.py`: one code path for all platforms, no shell-out (builder's call, 2026-11-29).
- Module `free_cmd.py` returning an exit code, typer entry in `__main__.py`, tests with faked `proc`, README row.

## Left to the builder
Exact wait/poll timings for VRAM to come back, output wording, process-name matching details per platform.
