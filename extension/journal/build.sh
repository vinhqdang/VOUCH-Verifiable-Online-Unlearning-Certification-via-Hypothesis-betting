#!/bin/sh
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode main.tex >/dev/null; bibtex main >/dev/null
pdflatex -interaction=nonstopmode main.tex >/dev/null; pdflatex -interaction=nonstopmode main.tex >/dev/null
