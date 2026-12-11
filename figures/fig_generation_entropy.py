"""Appendix figure: next-token (predictive) entropy over the generation, sighted vs generation-blind.

Data: results/entropy_vqa (experiments/entropy_vqa.py).

Usage:
    python figures/fig_generation_entropy.py
"""
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from style import MODELS6_COLORS, INK, MUT, GRID, CORE, HFN, BASE, clean, save

NB = 10
NAME = {"Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
        "InternVL3-2B-hf": "InternVL3-2B", "InternVL3-8B-hf": "InternVL3-8B",
        "idefics2-8b": "Idefics2-8B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OneVision-7B"}
ORDER = list(HFN.values())


def trajectory(path):
    """mean base entropy per generation decile (NaN-robust), across samples."""
    bins = [[] for _ in range(NB)]
    for line in open(path):
        r = json.loads(line)
        e = np.array(r.get("base", {}).get("ent", []), dtype=float)
        e = e[np.isfinite(e)] if len(e) else e
        L = len(e)
        if L < NB:
            continue
        for b in range(NB):
            seg = e[int(b * L / NB):max(int(b * L / NB) + 1, int((b + 1) * L / NB))]
            if len(seg):
                bins[b].append(seg.mean())
    return np.array([np.mean(v) if v else np.nan for v in bins])


fig, ax = plt.subplots(figsize=(3.4, 2.7))
xs = np.linspace(5, 95, NB)
allc = []
for hf, col in zip(ORDER, MODELS6_COLORS):
    f = os.path.join(BASE, "entropy_vqa", f"{hf}_mmstar.jsonl")
    if not os.path.exists(f):
        continue
    y = trajectory(f)
    if np.all(np.isnan(y)):
        continue
    ax.plot(xs, y, "-", color=col, lw=1.5, alpha=0.9, zorder=2, label=NAME[hf])
    allc.append(y)
ax.plot(xs, np.nanmean(allc, axis=0), color="#000000", lw=2.4, zorder=3, label="mean")
ax.set_xlabel("generation progress (%)")
ax.set_ylabel("next-token entropy (nats)")
ax.set_xlim(0, 100)
ax.set_ylim(0.0, 2.40)   # data spans 0.38-1.94; the empty band below 0.35 carries the legend
ax.legend(loc="lower center", frameon=False, fontsize=6.8, labelspacing=0.25,
          handlelength=1.4, borderaxespad=0.3, ncol=2, columnspacing=1.2)
clean(ax)
save(fig, "appendix_fig6_generation_entropy")
