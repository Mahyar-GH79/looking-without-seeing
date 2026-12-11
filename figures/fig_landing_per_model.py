"""Appendix figure: landing rate per model against its own permutation null.

The share of wrong answers that, when flipped by generation-blinding (or prompt-blinding), land
on the correct option, against chance from shuffling the ground truth within dataset x
sighted-letter strata (seed 0).

Usage:
    python figures/fig_landing_per_model.py
"""
import collections, json, os
import numpy as np
import matplotlib.pyplot as plt
from style import (PROMPT, GEN, GREEN, AMBER, INK, MUT, NEUTRAL, BASE, clean, save,
                             core_records)

rng = np.random.RandomState(0)
CORE = {"qwen25_3b": "Qwen2.5-3B", "qwen25_7b": "Qwen2.5-7B", "internvl2b": "InternVL3-2B",
        "internvl8b": "InternVL3-8B", "idefics2_8b": "Idefics2-8B", "onevision": "OneVision-7B"}
DS = ("mmstar", "mathvista", "mmmu")

# ================= landing rate per model, against its own stratified null =================
names, obs_l, chc_l = [], [], []
for cm, disp in CORE.items():
    strata = collections.defaultdict(list)
    for ds in DS:
        for r in core_records(cm, ds):
            b, g = r["base"].get("letter"), r["gen_ko"].get("letter")
            if b is None or g is None or g == b or b == r["gt"]:
                continue
            strata[(ds, b)].append((g, r["gt"]))
    obs = sum(1 for ev in strata.values() for l, gt in ev if l == gt)
    n = max(sum(len(ev) for ev in strata.values()), 1)
    null = np.zeros(2000)
    for ev in strata.values():
        gts = [gt for _, gt in ev]
        for i in range(2000):
            rng.shuffle(gts)
            null[i] += sum(1 for (l, _), gt in zip(ev, gts) if l == gt)
    names.append(disp); obs_l.append(100 * obs / n); chc_l.append(100 * null.mean() / n)
    print(f"  landing {disp:14s}: n={n} obs={100*obs/n:.2f}% chance={100*null.mean()/n:.2f}% "
          f"excess={100*obs/n-100*null.mean()/n:+.2f}  perm-p={np.mean(null >= obs):.4f}")

fig, ax = plt.subplots(figsize=(3.4, 2.7))
x = np.arange(len(names))
ax.bar(x, obs_l, 0.58, color=GEN, zorder=3, label="observed landing rate")
for i, c in enumerate(chc_l):
    ax.plot([x[i] - 0.33, x[i] + 0.33], [c, c], "-", color=INK, lw=1.6, zorder=5,
            label="stratified permutation chance" if i == 0 else None)
for i, (o, c) in enumerate(zip(obs_l, chc_l)):
    ax.annotate(f"$+${o-c:.0f}", (x[i], o), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=7.4, color=INK, fontweight="bold")
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=7.6, rotation=28, ha="right")
ax.set_ylabel("wrong answers landing on the\ncorrect option when blinded (%)")
ax.set_ylim(0, 72)
ax.legend(loc="upper left", frameon=False, fontsize=7.0, labelspacing=0.25,
          handlelength=1.4, borderaxespad=0.2)
clean(ax)
save(fig, "appendix_fig10_landing_permodel")
plt.close(fig)
print("landing per model:", [(n, round(o), round(c)) for n, o, c in zip(names, obs_l, chc_l)])
