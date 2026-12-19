#!/usr/bin/env bash
# Reproduces every number, table row and figure in main.tex (seed 42, ~20 min on 2 CPU cores).
set -e
cd "$(dirname "$0")"
python code/01_run_experiments.py
python code/01b_sensitivity.py
python code/01c_preprocessing_audit.py
python code/02_make_figures.py
python code/03_draw_architecture.py
python code/04_make_tables.py
echo "Done. Upload main.tex, references.bib, figures/ and tables/ to Overleaf (or run pdflatex/bibtex)."
