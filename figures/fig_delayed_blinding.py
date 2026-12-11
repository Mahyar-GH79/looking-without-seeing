"""Appendix figure: delayed blinding.

x: number of initial decode steps with image access (T); y: net accuracy cost of blinding from
step T onward, with bootstrap CIs. T = 0 is recomputed from the stored generation-blind letters
on the same first-600 MMStar items. Data: results/delayed_blind and the core runs.

Usage:
    python figures/fig_delayed_blinding.py
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from style import (GEN, INK, MUT, GRID, CORE, HFN, BASE, MODELS6_COLORS,
                      load_core, clean, save, core_by_index)

KEEPS = [16, 48, 128]
rng = np.random.RandomState(0)

# per-sample outcomes: per MODEL and pooled, for each T, list of (base_correct, cond_correct)
per_T = {m: {T: [] for T in [0] + KEEPS} for m in list(CORE) + ["ALL"]}
flip_T = {T: [0, 0] for T in [0] + KEEPS}

for cm in CORE:
    f = os.path.join(BASE, "delayed_blind", f"{HFN[cm]}_mmstar.jsonl")
    if not os.path.exists(f):
        continue
    ST = core_by_index(cm, "mmstar")     # re-join gt/base/gen_ko from the core run
    for line in open(f):
        r = json.loads(line)
        if "error" in r or r.get("base") is None:
            continue
        if r["index"] not in ST or ST[r["index"]][1] is None:
            continue
        r["gt"], r["base"], r["gen_ko_stored"] = ST[r["index"]]
        gt, b = r["gt"], r["base"]
        g0 = r.get("gen_ko_stored")
        if g0 is not None:
            per_T[cm][0].append((b == gt, g0 == gt))
            per_T["ALL"][0].append((b == gt, g0 == gt))
            flip_T[0][0] += 1
            flip_T[0][1] += int(g0 != b)
        for T in KEEPS:
            k = r.get(f"keep{T}")
            if k and k.get("letter") is not None:
                per_T[cm][T].append((b == gt, k["letter"] == gt))
                per_T["ALL"][T].append((b == gt, k["letter"] == gt))
                flip_T[T][0] += 1
                flip_T[T][1] += int(k["letter"] != b)

def costs_for(key):
    ys = []
    for T in [0] + KEEPS:
        arr = np.array(per_T[key][T], dtype=float)
        ys.append(100 * (arr[:, 0].mean() - arr[:, 1].mean()) if len(arr) else np.nan)
    return ys


fig, ax = plt.subplots(figsize=(3.4, 3.0))
xpos = np.arange(4)
for cm, col in zip(CORE, MODELS6_COLORS):
    print(f"  delayed {cm:12s}:", [round(v, 2) for v in costs_for(cm)], [len(per_T[cm][T]) for T in [0] + KEEPS])
    ax.plot(xpos, costs_for(cm), "o-", color=col, lw=1.2, ms=3.6, alpha=0.85,
            mec="white", mew=0.4, zorder=2, label=CORE[cm])
# pooled, black bold, with bootstrap CIs
ys, los, his, flips = [], [], [], []
for T in [0] + KEEPS:
    arr = np.array(per_T["ALL"][T], dtype=float)
    cost = 100 * (arr[:, 0].mean() - arr[:, 1].mean())
    bs = [100 * (s[:, 0].mean() - s[:, 1].mean())
          for s in (arr[rng.randint(0, len(arr), len(arr))] for _ in range(1000))]
    ys.append(cost)
    los.append(np.percentile(bs, 2.5)); his.append(np.percentile(bs, 97.5))
    flips.append(100 * flip_T[T][1] / flip_T[T][0])
    print(f"T={T:3d}: pooled cost={cost:+.2f}pp [{los[-1]:+.2f},{his[-1]:+.2f}] flip={flips[-1]:.0f}%")
ax.errorbar(xpos, ys, yerr=[np.array(ys) - np.array(los), np.array(his) - np.array(ys)],
            fmt="D-", color="#000000", lw=2.4, ms=5.5, mec="white", mew=0.6,
            ecolor="#3a3a3a", elinewidth=0.9, capsize=2.6, capthick=0.9, zorder=4,
            label="pooled")
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(xpos)
ax.set_xticklabels(["0\n(fully blinded\ngeneration)", "16", "48", "128\n($\\approx$ median\nlength)"],
                   fontsize=7.8)
ax.set_xlabel("decode steps with image access before blinding")
ax.set_ylabel("accuracy cost of blinding\nfrom that step on (pp)")
ax.legend(loc="upper right", frameon=False, fontsize=6.8, labelspacing=0.25,
          handlelength=1.5, borderaxespad=0.1)
clean(ax)
save(fig, "appendix_fig4_delayed_blinding")
