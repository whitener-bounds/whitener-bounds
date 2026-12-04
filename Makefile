# Common tasks. `make tables` and `make check` run on a CPU with the Python standard
# library only; the experiments need a CUDA GPU (see README.md).
#
#   make tables    results/ -> tex/: the tables, figures and numbers of the paper
#   make check     the same, then verify that tex/ is byte-identical to the committed files

PY ?= python3
UV ?= uv run --no-sync

.PHONY: help setup test tables check

help:
	@echo "make setup    install the environment with uv (GPU experiments and tests)"
	@echo "make test     check the linear algebra against direct computations"
	@echo "make tables   regenerate tex/ from results/ (standard library only, a few seconds)"
	@echo "make check    regenerate tex/ and verify it is byte-identical to the committed files"

setup:
	uv sync --extra dev

test:
	$(UV) python -m pytest -q

tables:
	$(PY) analysis/tables_layerwise.py
	$(PY) analysis/fig_layerwise.py
	$(PY) analysis/tables_downstream.py
	$(PY) analysis/tables_misc.py
	$(PY) analysis/make_numbers.py

check: tables
	@git diff --quiet -- tex/ && echo "tex/ is byte-identical to the committed files" \
	  || { git diff --stat -- tex/; echo "tex/ differs from the committed files"; exit 1; }
