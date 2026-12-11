"""Appendix figures for the chain-of-thought results.

    appendix_fig1_cot_gain        accuracy change from chain-of-thought prompting per model and
                                  dataset (MMStar, MathVista)
    appendix_fig2_lockin_curves   layer-wise agreement with the final answer, with and without
                                  chain of thought, one panel per model, with the lock-in depth

Data: results/cot_logitlens and results/cot_precommit.

Usage:
    python figures/fig_cot_lockin.py
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from style import GREEN, SKY, INK, MUT, GRID, CORE, HFN, BASE, clean, save
from style import NAVY, supp_grid

# ---------------- fig5a: CoT gain grouped bars ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.7))
names = list(CORE.values())
x = np.arange(len(names))
w = 0.36
DS = (("mmstar", GREEN, "MMStar"), ("mathvista", SKY, "MathVista"))
pool = []
for j, (ds, col, lab) in enumerate(DS):
    for i, (cm, name) in enumerate(CORE.items()):
        f = os.path.join(BASE, "cot_logitlens", f"{HFN[cm]}_{ds}.json")
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        g = 100 * (d["q1"]["postcot_acc"] - d["q1"]["precommit_acc"])
        pool.append(g)
        ax.bar(x[i] + (j - 0.5) * (w + 0.04), g, w, color=col, zorder=3,
               label=lab if i == 0 else None)
ax.axhline(0, color=INK, lw=0.8)
mean = np.mean(pool)
ax.axhline(mean, color=NAVY, lw=0.9, ls=(0, (4, 3)))
ax.text(len(names) - 0.45, mean - 0.55, f"mean: {mean:+.1f} pp", ha="right", va="top",
        fontsize=8, color=NAVY)
ax.set_xticks(x)
ax.set_xticklabels(["Qwen2.5-3B", "Qwen2.5-7B", "InternVL3-2B", "InternVL3-8B",
                    "Idefics2-8B", "OneVision-7B"], fontsize=7.8, rotation=28, ha="right")
ax.set_ylabel("accuracy gain from CoT (pp)")
ax.set_ylim(-12.5, 5)
ax.legend(loc="lower right", frameon=False)
clean(ax)
save(fig, "appendix_fig1_cot_gain")
plt.close(fig)

# ---------------- fig5b: lock-in curves, 2x3 grid over all six models ----------------
def curve_model(dirname, cm):
    NBINS = 22
    acc = [[] for _ in range(NBINS)]
    for ds in ("mmstar", "mathvista"):
        f = os.path.join(BASE, dirname, f"{HFN[cm]}_{ds}_per_sample.jsonl")
        if not os.path.exists(f):
            continue
        for line in open(f):
            r = json.loads(line)
            lens = r.get("lens", {})
            nL = len(lens)
            if nL < 10:
                continue
            for L in range(nL):
                v = lens.get(str(L))
                if v is None:
                    continue
                hit = v if isinstance(v, int) else v.get("hit")
                if hit is not None:
                    acc[min(int(L / (nL - 1) * (NBINS - 1)), NBINS - 1)].append(hit)
    return np.array([np.mean(a) if a else np.nan for a in acc])


fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.4), sharex=True, sharey=True)
xs = np.linspace(0, 100, 22)
for ax, (cm, name) in zip(axes.flat, CORE.items()):
    for dirname, col, ls in (("cot_logitlens", GREEN, "-"), ("cot_precommit", NAVY, (0, (3, 2)))):
        y = curve_model(dirname, cm)
        ax.plot(xs, 100 * y, color=col, ls=ls, lw=1.5, solid_capstyle="round")
        pk = np.nanmax(y)
        lk = xs[np.argmax(y >= 0.9 * pk)]
        ax.axvline(lk, color=col, lw=0.7, alpha=0.5)
    ax.text(0.05, 0.94, name, transform=ax.transAxes, fontsize=8.6, color=INK,
            fontweight="bold", va="top")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_axisbelow(True)
    supp_grid(ax, "both")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(labelsize=7.5)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], color=GREEN, lw=1.6, label="with CoT"),
                    Line2D([], [], color=NAVY, lw=1.6, ls=(0, (3, 2)),
                           label="without CoT")],
           loc="upper center", bbox_to_anchor=(0.5, 1.035), ncol=2, frameon=False,
           fontsize=8, handlelength=1.7)
fig.supxlabel("network depth (% of layers)", fontsize=10, y=0.012)
fig.supylabel("agreement with final answer (%)", fontsize=10, x=0.008)
fig.subplots_adjust(left=0.08, bottom=0.14, right=0.99, top=0.92, wspace=0.18, hspace=0.16)
save(fig, "appendix_fig2_lockin_curves")
plt.close(fig)
