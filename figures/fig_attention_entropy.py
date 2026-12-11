"""Appendix figure: entropy of the image-attention distribution during generation, per model.

Data: results/attn_traj summaries (experiments/attention_trajectory.py).

Usage:
    python figures/fig_attention_entropy.py
"""
import json, os
import matplotlib.pyplot as plt
from style import MODELS6_COLORS, INK, MUT, GRID, CORE, HFN, BASE, clean, save

fig, ax = plt.subplots(figsize=(3.4, 2.7))
for (cm, hf), col in zip(HFN.items(), MODELS6_COLORS):
    f = os.path.join(BASE, "attn_traj", f"{hf}_mmstar.json")
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    xs = [r["decile"] * 10 - 5 for r in d["by_decile"]]
    ys = [r["ent"] for r in d["by_decile"]]
    ax.plot(xs, ys, "-", color=col, lw=1.4, alpha=0.9, zorder=2, label=CORE[cm])
    ax.plot(-4, d["prompt_entropy"], "o", ms=5.5, mfc="white", mec=col, mew=1.3, zorder=3)
ax.plot([], [], "o", ms=5, mfc="white", mec=INK, mew=1.2, label="prompt-phase reference")
ax.set_xlabel("generation progress (%)")
ax.set_ylabel("normalized attention entropy\nover image patches")
ax.set_xlim(-8, 100)
ax.set_ylim(0.5, 1.0)
ax.legend(loc="lower left", frameon=False, fontsize=6.6, labelspacing=0.22,
          handlelength=1.4, borderaxespad=0.1, ncol=2, columnspacing=0.8)
clean(ax)
save(fig, "appendix_fig5_attention_entropy")
