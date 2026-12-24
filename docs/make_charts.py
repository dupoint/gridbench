# Redraws the two gridbench charts (needs matplotlib):  python3 docs/make_charts.py
#   docs/reasoning-index.png  the Reasoning Index with every model at the same 64K output-token limit
#   docs/budget.png           the same, plus what each model added with its full budget
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path

OUT = os.path.dirname(os.path.abspath(__file__))
LOCAL, CLOUD = "#257de0", "#f47230"
LOCAL_T, CLOUD_T = "#bed8f6", "#fcd1b8"          # lighter tints of the same two hues, for the extra budget
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["hatch.linewidth"] = 0.8

# name, setup, (index, solved) at 64K, (index, solved) with the full budget, full budget, local?
MODELS = [
    ("Claude Opus 5.5", "cloud", (418.8, 15), (454.8, 16), "128K", False),
    ("DeepSeek V4.1 Flash 1214", "local", (344.1, 15), (363.6, 15), "192K", True),
    ("Mistral 5 Nano", "local", (360.7, 15), (403.6, 16), "192K", True),
    ("Mistral 5 Flash", "cloud", (325.5, 13), (389.1, 15), "192K", False),
    ("Mistral 5 Nano", "cloud", (271.0, 13), (335.1, 15), "192K", False),
    ("Gemini 4 Neon", "cloud", (278.0, 13), (278.0, 13), "64K", False),
    ("Gemini 4 Hydrogen", "cloud", (205.8, 12), (205.8, 12), "64K", False),
    ("Gemini 3.8 Flash", "cloud", (204.7, 8), (204.7, 8), "64K", False),
    ("Qwen3.8-Flash-Next", "local", (204.6, 11), (289.7, 13), "192K", True),
    ("GPT-6 Luna", "cloud", (167.5, 9), (167.5, 9), "192K", False),
    ("Muse Glimmer 1.5 30B", "local", (166.4, 11), (229.0, 13), "192K", True),
    ("Qwen4 35B", "local", (122.2, 6), (191.4, 10), "192K", True),
]
W, DPI, XMAX, BH, R_PX = 1200, 200, 500, 0.46, 7
TOP_PX, BOTTOM_PX, ROW_PX = 225, 150, 88
H = TOP_PX + BOTTOM_PX + ROW_PX * len(MODELS)


def bar_path(x0, x1, y0, h, rx, ry, round_end):
    """A bar from x0 to x1: square at x0, and rounded at x1 when round_end."""
    k, ya, yb = 0.5523, y0, y0 + h
    if not round_end or x1 - x0 < rx:
        return Path([(x0, ya), (x1, ya), (x1, yb), (x0, yb), (x0, ya)],
                    [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY])
    verts = [(x0, ya), (x1 - rx, ya), (x1 - rx + k * rx, ya), (x1, ya + ry - k * ry), (x1, ya + ry),
             (x1, yb - ry), (x1, yb - ry + k * ry), (x1 - rx + k * rx, yb), (x1 - rx, yb), (x0, yb), (x0, ya)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CLOSEPOLY]
    return Path(verts, codes)


def frame(title, subtitle, legend, footnote, n, xmax=XMAX):
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor="white")
    ax = fig.add_axes([0.335, BOTTOM_PX / H, 0.6 if xmax == XMAX else 0.56, ROW_PX * n / H])
    ax.set_xlim(0, xmax); ax.set_ylim(n - 0.5, -0.5)
    ax.set_yticks([]); ax.set_xticks(range(0, XMAX + 1, 100))
    ax.tick_params(axis="x", colors=TEXT2, labelsize=6.5, length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.text(0.04, 1 - 60 / H, title, fontsize=12.5, fontweight="bold", color=TEXT, ha="left")
    fig.text(0.04, 1 - 102 / H, subtitle, fontsize=6.6, color=TEXT2, ha="left")
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(0.035, 1 - 124 / H), ncol=len(legend), frameon=False,
               fontsize=7, labelcolor=TEXT, handlelength=1.2, handleheight=0.9, columnspacing=1.4, handletextpad=0.5)
    fig.text(0.04, 60 / H, footnote, fontsize=5.6, color=TEXT2, ha="left", va="center", linespacing=1.5)
    fig.canvas.draw()
    bb = ax.get_window_extent()
    return fig, ax, R_PX / (bb.width / xmax), R_PX / (bb.height / n)


def names(ax, i, name, setup):
    ax.text(-0.02, i - 0.1, name, transform=ax.get_yaxis_transform(), va="center", ha="right",
            fontsize=7.6, color=TEXT, fontweight="bold")
    ax.text(-0.02, i + 0.22, setup, transform=ax.get_yaxis_transform(), va="center", ha="right", fontsize=5.6, color=TEXT2)


# 1. the index, every model at 64K
rows = sorted(MODELS, key=lambda m: -m[2][0])
fig, ax, rx, ry = frame(
    "gridbench Reasoning Index",
    "16 logic-grid puzzles, graded cell by cell, every model limited to 64K output tokens. Higher is better, no ceiling.",
    [Patch(color=LOCAL, label="Run locally"), Patch(color=CLOUD, label="Cloud API")],
    "All models tested with 64K tokens output limit (Gemini limit on OpenRouter). Responses cut short do not count towards a score.\n"
    "Tests and code are open source (Gridbench, Github)",
    len(rows))
for i, (name, setup, (v, solved), _, _, local) in enumerate(rows):
    ax.add_patch(PathPatch(bar_path(0, v, i - BH / 2, BH, rx, ry, True), fc=LOCAL if local else CLOUD, ec="none", zorder=3))
    ax.text(v + 6, i, f"{v:.1f}", va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold", zorder=4)
    ax.text(v + 6, i + 0.33, f"{solved}/16 solved", va="center", ha="left", fontsize=5.8, color=TEXT2, zorder=4)
    names(ax, i, name, setup)
fig.savefig(os.path.join(OUT, "reasoning-index.png"), dpi=DPI, facecolor="white")
plt.close(fig)

# 2. what a bigger budget adds
rows = sorted(MODELS, key=lambda m: -m[3][0])
fig, ax, rx, ry = frame(
    "Give them room to think",
    "The same 16 puzzles. Solid: every model at 64K output tokens. Shaded: the extra each model scored with its full budget.",
    [Patch(color=LOCAL, label="Local, at 64K"), Patch(color=CLOUD, label="Cloud, at 64K"),
     Patch(facecolor="#e8e8e8", edgecolor="#9a9a9a", hatch="////", lw=0, label="Extra with a bigger budget")],
    "Extended budgets: 192K for local models, Mistral and GPT-6, 128K for Claude. Gemini remained limited to 64K (Google's own limit).",
    len(rows), xmax=620)
for i, (name, setup, (v64, s64), (vf, sf), budget, local) in enumerate(rows):
    c, t = (LOCAL, LOCAL_T) if local else (CLOUD, CLOUD_T)
    extra = vf - v64 > 0.05
    y0 = i - BH / 2
    ax.add_patch(PathPatch(bar_path(0, v64, y0, BH, rx, ry, not extra), fc=c, ec="none", zorder=3))
    if extra:
        ax.add_patch(PathPatch(bar_path(v64, vf, y0, BH, rx, ry, True), fc=t, ec=c, lw=0, hatch="////", zorder=3))
        ax.add_patch(PathPatch(bar_path(v64 - 0.6, v64 + 0.6, y0, BH, rx, ry, False), fc="white", ec="none", zorder=3.5))
    ax.text(vf + 6, i, f"{vf:.1f}", va="center", ha="left", fontsize=8.5, color=TEXT, fontweight="bold", zorder=4)
    note = (f"+{vf - v64:.1f} with {budget}" + (f" · {s64} → {sf} solved" if sf != s64 else " · same solves")) if extra \
        else f"{sf}/16 solved · {budget} is its limit" if budget == "64K" else f"{sf}/16 solved · no gain past 64K"
    ax.text(vf + 6, i + 0.33, note, va="center", ha="left", fontsize=5.8, color=TEXT2, zorder=4)
    names(ax, i, name, setup)
fig.savefig(os.path.join(OUT, "budget.png"), dpi=DPI, facecolor="white")
print("ok")
