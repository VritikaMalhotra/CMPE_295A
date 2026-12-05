#!/usr/bin/env bash
# Rebuild the IEEE-format report: report.tex from ../report/*.md, then report.pdf (tectonic runs BibTeX itself).
# The figures are rebuilt separately with fig/src/build.sh.
set -euo pipefail
cd "$(dirname "$0")"
python3 build_ieee.py
tectonic report.tex
echo "built $(pwd)/report.pdf"
