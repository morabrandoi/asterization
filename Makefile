.PHONY: setup view test lint fix bundle
PY ?= .venv/bin/python
# scikit-image has no ready-made build for Python 3.15 yet, so prefer an older one
PYTHON ?= $(shell command -v python3.12 || command -v python3.13 || command -v python3.14 || command -v python3.11 || echo python3)

setup:
	$(PYTHON) -m venv .venv
	$(PY) -m pip install -q -e ".[dev]"

view:
	@echo "http://localhost:8741"
	@python3 -m http.server 8741 --directory viewer

bundle:
	$(PY) -m asterize.bundle

test:
	$(PY) -m pytest -q
	node --test tests/*.mjs

lint:
	$(PY) -m ruff check . && $(PY) -m ruff format --check .

fix:
	$(PY) -m ruff check --fix . && $(PY) -m ruff format .
