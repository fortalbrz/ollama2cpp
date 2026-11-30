.DEFAULT_GOAL := help
.PHONY: help sync format lint typecheck test check build clean install-venv install-system publish

# Portable on Windows (cmd/PowerShell) and POSIX shells: no grep/awk/rm/test and no
# inline python -c quoting. Helper steps live in scripts/mk.py and run through uv.
MK := uv run python scripts/mk.py

help: ## Show this help
	@$(MK) help

sync: ## Install all dependencies and extras
	uv sync --all-extras

format: ## Format code (ruff)
	uv run ruff format .

lint: ## Lint code, auto-fixing what it can (ruff)
	uv run ruff check . --fix

typecheck: ## Type-check (pyrefly)
	uv run pyrefly check

test: ## Run the test suite with the coverage gate
	uv run pytest

check: format lint typecheck test ## Run the full CI fix order

build: clean ## Build sdist and wheel into dist/
	uv build

clean: ## Remove build artifacts
	@$(MK) clean

start: ## Start llama-server on a model.
	uv run ollama2cpp serve

stop: ## Stop the server that ollama2cpp started.
	uv run ollama2cpp stop

list ## Installed models: kind, size, quantisation, whether it fits VRAM, optimized or not.
	uv run ollama2cpp list

status: ## Server state, config path, GPU memory, default model's profile.
	uv run ollama2cpp status

free: ## Unload Ollama's models, stop Ollama and the ollama2cpp server, and show the VRAM freed.
	uv run ollama2cpp free

install-venv: build ## Build and install the package into the project's .venv
	@$(MK) install-venv

install-system: build ## Build and install the package into the system Python
	@$(MK) install-system

publish: check build ## Publish to PyPI using the UV_PUBLISH_TOKEN environment variable
	@$(MK) require-token
	uv publish
