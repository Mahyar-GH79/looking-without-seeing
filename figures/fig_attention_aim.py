"""Appendix figure: where generation-time image attention is aimed.

Agreement of the generation-time image-attention map with the prompt-time map (top-1 patch
agreement against chance, Spearman overlap) over the decode steps, per model.

Data: results/attn_traj (summaries and image-token counts).

Usage:
    python figures/fig_attention_aim.py
"""
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from style import CORE, HFN, INK, MUT, MODELS6_COLORS, BASE, clean, save

TRAJ = os.path.join(BASE, "attn_traj")
MIN_N = 100          # a model enters the figure only on a full run, not a smoke run

rows, dropped = [], []
for key, disp in CORE.items():                    # the six aligned models, paper order
    f = os.path.join(TRAJ, f"{HFN[key]}_mmstar.json")
    if not os.path.exists(f):
        dropped.append((disp, "no run")); continue
    d = json.load(open(f))
    if d["n"] < MIN_N:
        dropped.append((disp, f"n={d['n']}")); continue
    # mean image-token count, for this model's peak-hit chance level
    sf = os.path.join(TRAJ, f"{HFN[key]}_mmstar_steps.jsonl")
    nimg = np.mean([json.loads(l)["n_img"] for l in open(sf)])
    rows.append(dict(disp=disp, n=d["n"], nimg=nimg,
                     ov=np.array([b["ov"] for b in d["by_decile"]]),
                     ph=np.array([b["ph"] for b in d["by_decile"]])))

assert rows, "no attn_traj runs found"
for disp, why in dropped:
    print(f"  DROPPED {disp}: {why}")

x = np.arange(1, 11) * 10 - 5                     # decile midpoints, % of generation
ov = np.array([r["ov"] for r in rows])
ph = np.array([r["ph"] for r in rows])
# n_img spans 307-1336 across models, so peak-hit chance is model-specific. We draw the
# most conservative (largest) one, i.e. the model with the fewest patches to choose from.
chance = float(max(1.0 / r["nimg"] for r in rows))

fig, axes = plt.subplots(2, 1, figsize=(3.4, 4.5), sharex=True)

for ax, mat, ylab, ylim in (
        (axes[0], ov, "rank correlation with\nthe prompt-phase map", (0.0, 1.0)),
        (axes[1], ph, "top-attended patch matches\nthe prompt's peak (%)", (0.0, 0.62))):
    for i, r in enumerate(rows):
        ax.plot(x, mat[i], "-", color=MODELS6_COLORS[i % len(MODELS6_COLORS)], lw=1.0,
                alpha=0.65, zorder=2, label=r["disp"])
    ax.plot(x, mat.mean(0), "-", color=INK, lw=2.3, zorder=4, label="mean")
    ax.set_ylabel(ylab)
    ax.set_ylim(*ylim)
    clean(ax)

axes[0].axhline(0, color=MUT, lw=0.8, ls=(0, (4, 3)), zorder=1)
axes[0].annotate("unrelated ordering", (98, 0), xytext=(0, 4), textcoords="offset points",
                 ha="right", fontsize=7.0, color=MUT)
axes[0].legend(loc="lower left", frameon=False, fontsize=6.6, labelspacing=0.2,
               handlelength=1.2, borderaxespad=0.2, ncol=2, columnspacing=0.9)

axes[1].axhline(chance, color=MUT, lw=0.9, ls=(0, (4, 3)), zorder=1)
axes[1].annotate(f"chance ($\\leq${100*chance:.1f}%)", (98, chance), xytext=(0, 4),
                 textcoords="offset points", ha="right", fontsize=7.0, color=MUT)
axes[1].set_yticks(np.arange(0.0, 0.61, 0.1))
axes[1].set_yticklabels([f"{100*t:.0f}" for t in np.arange(0.0, 0.61, 0.1)])
axes[1].set_xlabel("generation progress (% of decode steps)")
axes[1].set_xlim(0, 100)

save(fig, "appendix_fig12_attention_aim")
plt.close(fig)

print(f"\nmodels in figure: {len(rows)}  ({', '.join(r['disp'] for r in rows)})")
print(f"chance peak-hit : {100*chance:.2f}%  (mean 1/n_img over models)")
print(f"overlap  mean   : first {ov.mean(0)[0]:.2f}  min {ov.mean(0).min():.2f}  "
      f"last {ov.mean(0)[-1]:.2f}   per-model range {ov.min():.2f}-{ov.max():.2f}")
print(f"peak-hit mean   : first {100*ph.mean(0)[0]:.0f}%  last {100*ph.mean(0)[-1]:.0f}%  "
      f"= {ph.mean(0)[-1]/chance:.0f}x chance")
for r in rows:
    print(f"   {r['disp']:14s} n={r['n']:4d} n_img={r['nimg']:6.0f}  "
          f"ov {r['ov'][0]:.2f}->{r['ov'][-1]:.2f}   ph {100*r['ph'][0]:.0f}%->{100*r['ph'][-1]:.0f}%")
