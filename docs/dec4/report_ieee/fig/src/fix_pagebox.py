"""Set a PDF's page boxes to the exact figure size.

Chrome rounds @page sizes to whole points (7.16 in = 515.52 pt becomes 516 pt).
This keeps the top-left origin of Chrome's page and trims the excess on the
right and bottom, which hold no content.

usage: python fix_pagebox.py FILE.pdf WIDTH_IN HEIGHT_IN
"""
import sys

from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

path, w_in, h_in = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
w, h = round(w_in * 72, 4), round(h_in * 72, 4)
reader = PdfReader(path)
writer = PdfWriter(clone_from=reader)
for page in writer.pages:
    x0, y0, x1, y1 = (float(v) for v in page.mediabox)
    if x1 - x0 + 1e-6 < w or y1 - y0 + 1e-6 < h:
        raise SystemExit(f"{path}: page {x1 - x0}x{y1 - y0} pt is smaller than {w}x{h} pt")
    box = RectangleObject([x0, y1 - h, x0 + w, y1])
    page.mediabox = box
    page.cropbox = box
    page.trimbox = box
    page.bleedbox = box
    page.artbox = box
with open(path, "wb") as fh:
    writer.write(fh)
