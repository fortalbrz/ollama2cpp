@echo off
cd %~dp0..\
.venv\Scripts\activate
uv run ruff format .
uv run ruff check . --fix
uv run pyrefly check
uv run pytest -x
cd %~dp0\