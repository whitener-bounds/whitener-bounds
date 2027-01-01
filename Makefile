# Common tasks. `make tables` and `make check` run on a CPU with the Python standard
# library only; `make figures` needs pdflatex, and the experiments need a CUDA GPU (see README.md).
#
#   make tables    results/ -> tex/: the tables, figures and quoted numbers of the paper
#   make check     the same, then verify that tex/ is byte-identical to the committed files
#   make figures   the same, then compile the three figures to PDF files in build/

PY ?= python3
UV ?= uv run --no-sync

.PHONY: help setup test tables check figures

help:
	@echo "make setup    install the environment with uv (GPU experiments and tests)"
	@echo "make test     check the linear algebra against direct computations"
	@echo "make tables   regenerate tex/ from results/ (standard library only, a few seconds)"
	@echo "make check    regenerate tex/ and verify it is byte-identical to the committed files"
	@echo "make figures  compile the figures of the paper to PDF files in build/ (needs pdflatex)"

setup:
	uv sync --extra dev

test:
	$(UV) python -m pytest -q

tables:
	$(PY) analysis/tables.py
	$(PY) analysis/figures.py
	$(PY) analysis/quoted_numbers.py

check: tables
	@git diff --quiet -- tex/ && echo "tex/ is byte-identical to the committed files" \
	  || { git diff --stat -- tex/; echo "tex/ differs from the committed files"; exit 1; }

figures: tables
	@mkdir -p build
	@for f in layers diagonal drift; do \
	  pdflatex -interaction=nonstopmode -halt-on-error -output-directory build tex/fig_$$f.tex > /dev/null \
	    && echo "wrote build/fig_$$f.pdf" || exit 1; \
	done
