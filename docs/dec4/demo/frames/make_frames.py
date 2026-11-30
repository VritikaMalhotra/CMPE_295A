#!/usr/bin/env python3
"""Title and closing frames for the Dec 4 demo (shots 1 and 10), 1920x1080 PNG.

    python docs/dec4/demo/frames/make_frames.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, SURFACE, ACCENT = "#1a1a19", "#6b6a66", "#fcfcfb", "#2a78d6"
TITLE = "Where 4-Bit Quantization Breaks\nSmall Tool-Calling Agents,\nand Which Repairs Fix It"
TEAM = "Yashashav Devalapalli Kamalraj · Ekant Kapgate · Vritika Malhotra"


def frame(name, lines):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_facecolor(SURFACE)
    ax.add_patch(plt.Rectangle((0.08, 0.86), 0.06, 0.008, color=ACCENT, transform=ax.transAxes))
    for y, text, size, color, weight in lines:
        ax.text(0.08, y, text, fontsize=size, color=color, weight=weight, va="top", ha="left",
                transform=ax.transAxes, linespacing=1.35)
    fig.savefig(os.path.join(HERE, name), facecolor=SURFACE)
    plt.close(fig)


frame("shot01_title.png", [
    (0.83, "CMPE 295A · Early prototype demo · December 4, 2026", 22, MUTED, "normal"),
    (0.74, TITLE, 44, INK, "bold"),
    (0.44, "Where in a small agent's conversation does 4-bit damage appear,\n"
           "and which repair fixes it, at what cost?", 28, INK, "normal"),
    (0.22, TEAM, 24, INK, "normal"),
    (0.16, "Advisor: Dr. Bertin Cordova-Diba · San José State University", 22, MUTED, "normal"),
])
frame("shot10_closing.png", [
    (0.83, "What this prototype establishes, and what comes next", 22, MUTED, "normal"),
    (0.74, "A controlled testbed on llama.cpp's real 4-bit code paths,\n"
           "with a pre-registered analysis on a held-out task set", 36, INK, "bold"),
    (0.52, "Repository: github.com/VritikaMalhotra/CMPE_295A\n"
           "Pre-registration: OSF xwq5y (embargoed until 2027-11-22)", 26, INK, "normal"),
    (0.34, "Next: cost runs (RQ4) · core scope by Dec 11 · CMPE 295B: costs (M6), workshop paper (M7), release (M8)",
     22, INK, "normal"),
    (0.16, TEAM, 22, MUTED, "normal"),
])
print("wrote", sorted(f for f in os.listdir(HERE) if f.endswith(".png")))
