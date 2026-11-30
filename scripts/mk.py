"""Cross-platform helpers for the Makefile (no grep/awk/rm/test, so it runs on Windows)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = re.compile(r"^([a-zA-Z_-]+):.*?## (.*)$")


def help_() -> int:
    """Print every Makefile target that carries a ``## description`` comment.

    Returns:
        Process exit code (always 0).
    """
    for line in (ROOT / "Makefile").read_text(encoding="utf-8").splitlines():
        if match := TARGET.match(line):
            sys.stdout.write(f"  {match.group(1):<12} {match.group(2)}\n")
    return 0


def clean() -> int:
    """Remove build artifacts (``dist`` and ``build``), ignoring missing ones.

    Returns:
        Process exit code (always 0).
    """
    for name in ("dist", "build"):
        shutil.rmtree(ROOT / name, ignore_errors=True)
    return 0


def require_token() -> int:
    """Fail unless ``UV_PUBLISH_TOKEN`` is set (the value is never printed).

    Returns:
        0 when the token is present, 1 otherwise.
    """
    if os.environ.get("UV_PUBLISH_TOKEN"):
        return 0
    sys.stderr.write("UV_PUBLISH_TOKEN is not set\n")
    return 1


def _wheel() -> Path | None:
    """Return the newest built wheel in ``dist/``, or None when there is none."""
    wheels = sorted((ROOT / "dist").glob("*.whl"), key=lambda path: path.stat().st_mtime)
    return wheels[-1] if wheels else None


def _install(*uv_args: str) -> int:
    """Reinstall the freshly built wheel with ``uv pip install``.

    Args:
        *uv_args: Extra arguments selecting the target environment.

    Returns:
        uv's exit code, or 1 when no wheel has been built.
    """
    wheel = _wheel()
    if wheel is None:
        sys.stderr.write("no wheel in dist/ - run `make build` first\n")
        return 1
    uv = shutil.which("uv") or "uv"
    return subprocess.call([uv, "pip", "install", "--reinstall", *uv_args, str(wheel)])  # ruff: ignore[subprocess-without-shell-equals-true]


def install_venv() -> int:
    """Install the built wheel into the project's ``.venv``.

    Returns:
        uv's exit code, or 1 when ``.venv`` or the wheel is missing.
    """
    for relative in (".venv/Scripts/python.exe", ".venv/bin/python"):
        python = ROOT / relative
        if python.exists():
            return _install("--python", str(python))
    sys.stderr.write(".venv not found - run `make sync` first\n")
    return 1


def install_system() -> int:
    """Install the built wheel into the system Python (``uv pip install --system``).

    Returns:
        uv's exit code, or 1 when the wheel is missing.
    """
    return _install("--system")


COMMANDS = {
    "help": help_,
    "clean": clean,
    "require-token": require_token,
    "install-venv": install_venv,
    "install-system": install_system,
}


def main(argv: list[str]) -> int:
    """Dispatch to a helper by name.

    Args:
        argv: Command-line arguments after the program name; the first is the command.

    Returns:
        The helper's exit code, or 2 for a missing or unknown command.
    """
    if len(argv) != 1 or argv[0] not in COMMANDS:
        sys.stderr.write(f"usage: mk.py {{{'|'.join(COMMANDS)}}}\n")
        return 2
    return COMMANDS[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
