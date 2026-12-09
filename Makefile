SHELL := /bin/bash

PYTHON := python3

# Use sgoinfre if available, otherwise HOME
SGOINFRE := $(shell if [ -d /sgoinfre/$(USER) ]; then echo /sgoinfre/$(USER); else echo $(HOME); fi)

# Cache and environment directories
UV_CACHE_DIR := $(SGOINFRE)/.cache/uv
HF_CACHE_DIR := $(SGOINFRE)/.cache/huggingface
VENV_DIR := $(SGOINFRE)/.venv

# Environment variables used by uv and Hugging Face
export UV_CACHE_DIR := $(UV_CACHE_DIR)
export UV_PROJECT_ENVIRONMENT := $(VENV_DIR)
export HF_HOME := $(HF_CACHE_DIR)
export TRANSFORMERS_CACHE := $(HF_CACHE_DIR)

# Main command
RUN := uv run python -m src

.PHONY: all install run debug download-model clean fclean lint lint-strict lint-strict-venv

all: install

dirs:
	mkdir -p "$(UV_CACHE_DIR)"
	mkdir -p "$(HF_CACHE_DIR)"
	mkdir -p "$(VENV_DIR)"

install: dirs
	@if ! command -v uv >/dev/null 2>&1; then \
			echo "Installing uv..."; \
			curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi
	uv sync

download-model: install
	$(RUN) --download-model

run: install
	$(RUN)

debug:
	uv run python -m pdb -m src

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	rm -rf .mypy_cache

fclean: clean
	rm -rf "$(VENV_DIR)"
	rm -rf "$(UV_CACHE_DIR)"
	rm -rf "$(HF_CACHE_DIR)"
	rm -rf .venv

lint:
	uv run flake8 . --exclude=.venv,llm_sdk
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 . --exclude=.venv,llm_sdk
	uv run mypy . --strict
