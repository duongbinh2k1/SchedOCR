.PHONY: setup setup-paddle lint format typecheck test test-slow test-gpu env-check check-budget constraints \
	monitoring mlflow-log mlflow-ui

PY ?= .venv/bin/python
# Paddle looks for libcuda.so; under WSL2 it lives here (harmless elsewhere).
export LD_LIBRARY_PATH := /usr/lib/wsl/lib:$(LD_LIBRARY_PATH)
# this checkout's code, also where the venv was installed from another one (a git worktree)
export PYTHONPATH := $(CURDIR)/src
# another version: change it here and in constraints.txt
PADDLE_VERSION ?= 3.4.0
PADDLEOCR_VERSION ?= 3.7.0
PADDLEX_VERSION ?= 3.7.2
# Optional local Paddle wheel, to avoid a 3 GB download.
PADDLE_WHEEL ?=

setup:          ## venv with the package and dev tools
	uv venv --python 3.11 .venv
	uv pip install --python $(PY) -c constraints.txt -e ".[render,serve,bench,dev]"
	$(PY) -m pre_commit install

setup-paddle:   ## Paddle GPU (CUDA 12.9 build) and PaddleOCR
	if [ -n "$(PADDLE_WHEEL)" ]; then uv pip install --python $(PY) "$(PADDLE_WHEEL)"; \
	else uv pip install --python $(PY) "paddlepaddle-gpu==$(PADDLE_VERSION)" --index-url https://www.paddlepaddle.org.cn/packages/stable/cu129/; fi
	uv pip install --python $(PY) -r constraints.txt "paddleocr==$(PADDLEOCR_VERSION)" "paddlex[ocr]==$(PADDLEX_VERSION)"

constraints:    ## write constraints.txt from the venv (after a change of versions, before new runs)
	uv pip freeze --python $(PY) --exclude-editable > constraints.new || { rm constraints.new; exit 1; }
	sed -i 's/^paddlepaddle-gpu @ .*/paddlepaddle-gpu==$(PADDLE_VERSION)/' constraints.new
	sed -i '/^#/!d' constraints.txt && cat constraints.new >> constraints.txt && rm constraints.new

lint:
	$(PY) -m ruff check src tests scripts
	$(PY) -m ruff format --check src tests scripts

format:
	$(PY) -m ruff format src tests scripts
	$(PY) -m ruff check --fix src tests scripts

typecheck:
	$(PY) -m mypy src tests scripts

test:
	$(PY) -m pytest

test-slow:      ## the slow tests (PaddleX assembly on CPU)
	$(PY) -m pytest -m slow

test-gpu:
	$(PY) -m pytest -m gpu

env-check:      ## the GPU is free of other work
	$(PY) -m schedocr.cli env-check

BUDGET_GIB ?= 4
check-budget: env-check  ## Paddle's allocator stops within a worker budget
	$(PY) -m schedocr.cli check-budget --budget-gib $(BUDGET_GIB)

monitoring:     ## Prometheus (:9090), Loki and Grafana (:3000) for `schedocr serve` on :8000
	mkdir -p results/runs logs  # Alloy reads logs from both
	docker compose -f deploy/docker-compose.yml up -d

# MLflow in its own environment: it would change packages Paddle depends on.
MLFLOW = uv run --isolated --no-project --with "mlflow>=3" --with-editable .

mlflow-log:     ## log every finished run under results/runs to MLflow
	$(MLFLOW) python -m schedocr_bench.cli log-mlflow results/runs/*/*/

mlflow-ui:      ## browse the logged runs on :5000
	$(MLFLOW) mlflow ui --backend-store-uri sqlite:///results/mlflow.db --port 5000
