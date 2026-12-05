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


# ---------------------------------------------------------------- pipeline map (screen for the contribution segments)
# Components only, in the order a run moves through the testbed, each tagged with the shot that shows it. No names:
# each member points at the parts they built while they speak.
LINE, BOX, GROUP = "#b9b7b0", "#ffffff", "#f0efeb"


def box(ax, x, y, w, h, text, tag=None, fill=BOX, size=15, weight="normal", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.008", transform=ax.transAxes,
                                facecolor=fill, edgecolor=LINE, linewidth=1.6, linestyle="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, text, fontsize=size, color=INK, weight=weight, ha="center", va="center",
            transform=ax.transAxes, linespacing=1.3)
    if tag:
        ax.text(x + w / 2, y + h + 0.012, tag, fontsize=12, color=MUTED, ha="center", va="bottom",
                transform=ax.transAxes)


def arrow(ax, x0, y0, x1, y1, both=False, dashed=False, label=None, dx=0.0, dy=0.012):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), xycoords="axes fraction",
                arrowprops=dict(arrowstyle="<|-|>" if both else "-|>", color=INK, lw=1.6, mutation_scale=16,
                                linestyle="--" if dashed else "-", shrinkA=0, shrinkB=0))
    if label:
        ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, label, fontsize=11, color=MUTED, ha="center", va="bottom",
                transform=ax.transAxes)


def pipeline(name):
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=SURFACE)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_facecolor(SURFACE)
    ax.add_patch(plt.Rectangle((0.06, 0.915), 0.06, 0.008, color=ACCENT, transform=ax.transAxes))
    ax.text(0.06, 0.895, "How one run moves through the testbed", fontsize=28, color=INK, weight="bold", va="top",
            transform=ax.transAxes)
    ax.text(0.94, 0.895, "grey tags: the demo shot that shows each part", fontsize=16, color=MUTED, va="top",
            ha="right", transform=ax.transAxes)
    # pre-registration, linked by hash to the registry and by the registered analysis to the tests
    box(ax, 0.06, 0.74, 0.88, 0.065, "Pre-registration on OSF (xwq5y): hypotheses, analysis plan, holdout task list, "
        "hash of the run specs", tag=None, fill=GROUP, size=15)
    y, h = 0.42, 0.20                                             # main row
    box(ax, 0.06, y, 0.11, h, "Experiment\nconfig + run\nregistry", "shot 2")
    box(ax, 0.19, y, 0.11, h, "Slurm arrays\non the CoE HPC\n(requeue after\nwalltime)", "shot 3")
    ax.add_patch(FancyBboxPatch((0.32, y), 0.32, h, boxstyle="round,pad=0,rounding_size=0.008",
                                transform=ax.transAxes, facecolor=GROUP, edgecolor=LINE, linewidth=1.6))
    ax.text(0.48, y + h + 0.012, "shots 4–5: the episode loop, one model step at a time", fontsize=12, color=MUTED,
            ha="center", va="bottom", transform=ax.transAxes)
    iy, ih = y + 0.035, h - 0.07
    box(ax, 0.335, iy, 0.085, ih, "llama-server\nCUDA · CPU\n(Metal here)", size=14)
    box(ax, 0.4375, iy, 0.085, ih, "Episode\nrunner\n+ prompt\nformat", size=14)
    box(ax, 0.54, iy, 0.085, ih, "BFCL tools\n+ checker", size=14)
    arrow(ax, 0.4375, iy + ih / 2, 0.42, iy + ih / 2, both=True)
    arrow(ax, 0.5225, iy + ih / 2, 0.54, iy + ih / 2, both=True)
    box(ax, 0.66, y, 0.08, h, "Step\nlogger", "shot 4")
    box(ax, 0.76, y, 0.08, h, "Failure\nclassifier\n+ codebook", "shot 6")
    box(ax, 0.86, y, 0.08, h, "Damage\nmap +\nregistered\ntests", "shots 7, 9")
    for x0, x1 in ((0.17, 0.19), (0.30, 0.32), (0.64, 0.66), (0.74, 0.76), (0.84, 0.86)):
        arrow(ax, x0, y + h / 2, x1, y + h / 2)
    arrow(ax, 0.115, 0.74, 0.115, y + h, dashed=True, label="hash", dx=0.022, dy=-0.01)
    arrow(ax, 0.90, 0.74, 0.90, y + h, dashed=True, label="analysis", dx=0.03, dy=-0.01)
    # formats and repairs feed the server: model files and grammars
    ry, rh = 0.18, 0.15
    ax.add_patch(FancyBboxPatch((0.06, ry), 0.58, rh, boxstyle="round,pad=0,rounding_size=0.008",
                                transform=ax.transAxes, facecolor=GROUP, edgecolor=LINE, linewidth=1.6))
    ax.text(0.35, ry - 0.012, "shot 8: formats and repairs, as model files and grammars on the same runtime",
            fontsize=12, color=MUTED, ha="center", va="top", transform=ax.transAxes)
    for i, t in enumerate(("4-bit formats\nQ4_0 · Q4_K_M · IQ4_XS\n+ KL checks", "R1\ngrammar-\nconstrained calls",
                           "R2 added bits\nQ8_0 · R2b · R2c", "R3\nQAD-trained\nQ4_0")):
        box(ax, 0.075 + i * 0.1395, ry + 0.02, 0.1275, rh - 0.04, t, size=13)
    arrow(ax, 0.3775, ry + rh, 0.3775, iy, label="model files, grammars", dx=0.06, dy=-0.03)
    # C4 cost harness: the same runner and server with a profiler (295B: M6)
    box(ax, 0.66, ry, 0.28, rh, "C4 cost harness (295B, M6)\nsame runner and server + profiler:\n"
        "latency · decode time · energy · memory", "shot 9b", size=13)
    arrow(ax, 0.68, ry + rh, 0.62, y, dashed=True, label="reuses", dx=0.032, dy=-0.02)
    fig.savefig(os.path.join(HERE, name), facecolor=SURFACE)
    plt.close(fig)


from matplotlib.patches import FancyBboxPatch  # noqa: E402

pipeline("pipeline.png")
print("wrote", sorted(f for f in os.listdir(HERE) if f.endswith(".png")))
