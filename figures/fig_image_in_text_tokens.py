"""Figure 3: corruption tracing over depth, all six aligned models in one chart.

Coloured curves: destruction of the sighted-over-blind advantage when the question-token states
are corrupted at each depth (pale per model, bold mean). Gold: the image-token control, which must
stay at zero. Data: results/layer_profile (experiments/corruption_depth.py).

Usage:
    python figures/fig_image_in_text_tokens.py
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from style import MODELS6_COLORS, INK, MUT, GRID, CORE, HFN, BASE, clean, save

from style import PROMPT
from style import NAVY, IMGGOLD
fig, ax = plt.subplots(figsize=(3.4, 2.9))
txt_curves, img_curves = [], []
for cm, name in CORE.items():
    f = os.path.join(BASE, "layer_profile", f"{HFN[cm]}_mmstar.json")
    d = json.load(open(f))
    depth = [p["depth_pct"] for p in d["profile"]]
    txt_curves.append([p["text_all_destruction"] for p in d["profile"]])
    img_curves.append([p["image_destruction"] for p in d["profile"]])
t, im = np.array(txt_curves), np.array(img_curves)
for c in txt_curves:
    ax.plot(depth, c, color=PROMPT, alpha=0.28, lw=1.0, zorder=2)
for c in img_curves:
    ax.plot(depth, c, color=IMGGOLD, alpha=0.6, lw=0.9, zorder=2)
ax.plot(depth, t.mean(0), color=PROMPT, lw=2.5, solid_capstyle="round", zorder=4,
        label="corrupt text-token states, mean")
ax.plot(depth, im.mean(0), color=IMGGOLD, lw=2.2, ls=(0, (4, 3)), zorder=4,
        label="corrupt image-token states, mean")
ax.plot([], [], color=PROMPT, alpha=0.32, lw=1.0, label="individual models (text)")
ax.plot([], [], color=IMGGOLD, alpha=0.6, lw=0.9, label="individual models (image)")
ax.axhline(0, color=INK, lw=0.7, zorder=1)
ax.text(99, 102, "question-blind", fontsize=7.8, color=NAVY, va="bottom", ha="right")
ax.set_xlabel("corruption depth (% of layers)")
ax.set_ylabel("destruction of the visual advantage (%)")
ax.set_xlim(0, 100)
ax.set_ylim(-27, 118)
leg = ax.legend(loc="upper left", frameon=False, fontsize=7.0, labelspacing=0.25,
                handlelength=1.6, borderaxespad=0.1)
clean(ax)
# the question-blind reference line starts right of the legend so it never strikes through it
fig.canvas.draw()
leg_right = leg.get_window_extent().transformed(ax.transAxes.inverted()).x1
ax.axhline(100, xmin=min(leg_right + 0.03, 0.9), color=NAVY, lw=0.9, ls=(0, (4, 3)), zorder=1)
save(fig, "main_fig3_image_in_text_tokens")
