#!/usr/bin/env bash
# Rebuild Fig. 1 and Fig. 2 from the HTML sources in this directory.
#   ./build.sh          -> ../fig1_software.pdf, ../fig2_infrastructure.pdf (vector, fonts embedded)
#                          ../fig1_software.png, ../fig2_infrastructure.png (200 dpi previews)
#   ./build.sh --check  -> also prints the in-page layout self-check for each figure
# Needs: Google Chrome, node (for icons.js), poppler (pdftoppm, pdfinfo, pdffonts).
set -euo pipefail
cd "$(dirname "$0")"
SRC="$PWD"
OUT="$(cd .. && pwd)"
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PROFILE="$(mktemp -d)"
trap 'rm -rf "$PROFILE"' EXIT

node make_icons.mjs

chrome() {
  "$CHROME" --headless=new --disable-gpu --no-first-run --no-default-browser-check \
    --user-data-dir="$PROFILE" --allow-file-access-from-files \
    --run-all-compositor-stages-before-draw --virtual-time-budget=4000 "$@" 2>/dev/null
}

for fig in fig1_software fig2_infrastructure; do
  # figure size is declared once, in the page's @page rule
  read -r W_IN H_IN < <(sed -n 's/.*@page *{ *size: *\([0-9.]*\)in *\([0-9.]*\)in.*/\1 \2/p' "$fig.html")
  chrome --no-pdf-header-footer --print-to-pdf="$OUT/$fig.pdf" "file://$SRC/$fig.html"
  uv run --quiet --no-project --with pypdf==7.2.0 python -I fix_pagebox.py "$OUT/$fig.pdf" "$W_IN" "$H_IN"
  pdftoppm -r 200 -png -singlefile "$OUT/$fig.pdf" "$OUT/$fig"
  echo "== $fig"
  pdfinfo -box "$OUT/$fig.pdf" | grep -E "^(Pages|MediaBox):"
  pdffonts "$OUT/$fig.pdf" | tail -n +3 | awk '{print "   font:", $1, "emb=" $(NF-4)}'
  if [[ "${1:-}" == "--check" ]]; then
    chrome --dump-dom "file://$SRC/$fig.html?check" | sed -n 's/.*CHECK\(.*\)ENDCHECK.*/\1/p'
  fi
done
