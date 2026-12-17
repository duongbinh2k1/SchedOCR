.PHONY: setup setup-paddle lint format typecheck test test-gpu env-check check-budget

PY ?= .venv/bin/python
# Paddle looks for libcuda.so; under WSL2 it lives here (harmless elsewhere).
export LD_LIBRARY_PATH := /usr/lib/wsl/lib:$(LD_LIBRARY_PATH)
PADDLE_VERSION ?= 3.4.0
PADDLEOCR_VERSION ?= 3.7.0
PADDLEX_VERSION ?= 3.7.2
# Optional local Paddle wheel, to avoid a 3 GB download.
PADDLE_WHEEL ?=

setup:          ## venv with the package and dev tools
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -e ".[render,bench,dev]"
	$(PY) -m pre_commit install

setup-paddle:   ## Paddle GPU (CUDA 12.9 build) and PaddleOCR
	if [ -n "$(PADDLE_WHEEL)" ]; then uv pip install --python $(PY) "$(PADDLE_WHEEL)"; \
	else uv pip install --python $(PY) "paddlepaddle-gpu==$(PADDLE_VERSION)" --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/; fi
	uv pip install --python $(PY) "paddleocr==$(PADDLEOCR_VERSION)" "paddlex[ocr]==$(PADDLEX_VERSION)"

lint:
	$(PY) -m ruff check src tests
	$(PY) -m ruff format --check src tests

format:
	$(PY) -m ruff format src tests
	$(PY) -m ruff check --fix src tests

typecheck:
	$(PY) -m mypy src

test:
	$(PY) -m pytest

test-gpu:
	$(PY) -m pytest -m gpu

env-check:      ## the GPU is free of other work
	$(PY) -m schedocr.cli env-check

BUDGET_GIB ?= 4
check-budget: env-check  ## Paddle's allocator stops within a worker budget
	$(PY) -m schedocr.cli check-budget --budget-gib $(BUDGET_GIB)
