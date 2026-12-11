"""Appendix schematic: why net accuracy hides answer churn (illustrative, no data).

Eight illustrative answers before and after generation-blinding: some correct answers break,
some wrong answers are fixed, one wrong answer moves to another wrong option, the rest stay, so
accuracy is unchanged although many answers changed.

Output: outputs/figures/appendix_fig_churn_schematic.{pdf,png}

Usage:
    python figures/fig_churn_schematic.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.font_manager import FontProperties

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("FIG_OUT") or os.path.join(HERE, "..", "outputs", "figures")
os.makedirs(OUT, exist_ok=True)
RED, BLACK, BROWN, GREEN, WHITE = "#B3141B", "#111111", "#6B3A12", "#1E7B4D", "#FFFFFF"
TNR = os.environ.get("TNR_FONT_DIR", "/usr/share/fonts/truetype/msttcorefonts/")   # Times New Roman .ttf


def _tnr(fname, **fallback):
    """Times New Roman from TNR_FONT_DIR, or a serif fallback when the .ttf files are not installed."""
    p = os.path.join(TNR, fname)
    return FontProperties(fname=p) if os.path.exists(p) else FontProperties(family="serif", **fallback)


F = {"r": _tnr("Times_New_Roman.ttf"),
     "b": _tnr("Times_New_Roman_Bold.ttf", weight="bold"),
     "sym": FontProperties(family="DejaVu Sans")}
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

W, H = 340, 236                                    # canvas units = 0.01 inch
fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")


def box(x, y, w, h, ec, fc=WHITE, lw=1.2, r=2.5, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", ec=ec, fc=fc, lw=lw, zorder=z))


def text(x, y, s, size=7, font="b", color=BLACK, ha="center"):
    ax.text(x, y, s, fontproperties=F[font], fontsize=size, color=color, ha=ha, va="center", zorder=10)


def tab(x, y, w, h, s, fc, size=7, tc=WHITE):
    box(x, y, w, h, fc, fc=fc, lw=0.8)
    text(x + w / 2, y + h / 2 - 0.3, s, size=size, color=tc)


GT = ["A", "C", "B", "D", "A", "B", "C", "D"]                      # ground truth per question
BEFORE = ["A", "C", "D", "D", "C", "B", "A", "D"]                  # answers with the image
AFTER = ["A", "B", "B", "D", "B", "A", "C", "D"]                   # answers when blinded during generation
XL, XR, CW_, CH_, Y0, DY = 70, 222, 30, 13, 194, 17

tab(XL - 42, Y0 + 22, 104, 15, "With the image", BLACK)
tab(XR - 34, Y0 + 22, 118, 15, "Blind during generation", RED)
for i, (g, b, a) in enumerate(zip(GT, BEFORE, AFTER)):
    y = Y0 - i * DY
    for x, ans in ((XL, b), (XR, a)):
        col = GREEN if ans == g else RED
        box(x - CW_ / 2, y - CH_ / 2, CW_, CH_, col, lw=1.4)
        text(x, y - 0.2, ans, size=7.4, color=col)
        text(x + CW_ / 2 + 6, y - 0.2, "✓" if ans == g else "✗", size=7.0, color=col, font="sym")
    if a == b:
        c, ls, lw = BLACK, (0, (2, 1.6)), 0.9
    elif b == g:
        c, ls, lw = RED, "-", 1.5                                     # break: correct -> wrong
    elif a == g:
        c, ls, lw = GREEN, "-", 1.5                                   # fix: wrong -> correct
    else:
        c, ls, lw = BROWN, "-", 1.5                                   # lateral: wrong -> other wrong
    ax.add_patch(FancyArrowPatch((XL + CW_ / 2 + 13, y), (XR - CW_ / 2 - 2, y), arrowstyle="-|>",
                                 mutation_scale=7, color=c, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0, zorder=5))

# legend and the two summaries, each inside a box
ly = 26
box(6, ly - 21, W - 12, 42, BLACK, lw=1.1)
items = [(BLACK, (0, (2, 1.6)), "answer unchanged"), (RED, "-", "correct → wrong (break)"),
         (GREEN, "-", "wrong → correct (fix)"), (BROWN, "-", "wrong → other wrong (lateral)")]
for k, (c, ls, lab) in enumerate(items):
    x0, y0 = 14 + (k % 2) * 162, ly + 9 - (k // 2) * 14
    ax.add_patch(FancyArrowPatch((x0, y0), (x0 + 22, y0), arrowstyle="-|>", mutation_scale=6, color=c,
                                 lw=1.3, linestyle=ls, shrinkA=0, shrinkB=0, zorder=5))
    text(x0 + 28, y0 - 0.2, lab, size=6.4, font="r", ha="left")
tab(6, 50, W - 12, 15, "Same accuracy before and after, yet many answers changed", BLACK, size=6.8)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"appendix_fig_churn_schematic.{ext}"), dpi=300 if ext == "png" else None,
                facecolor=WHITE)
print("saved appendix_fig_churn_schematic")
