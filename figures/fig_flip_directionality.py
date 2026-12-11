"""Figure 2 (flip directionality) and the appendix attention-during-generation figure.

    main_fig1_flip_directionality   per-model directionality (break - fix) / flips for the two
                                    knockouts, pooled over the three benchmarks, with multinomial
                                    bootstrap 95% CIs (2,000 resamples, seed 0)
    main_fig2_attention_generation  mean attention mass on the image during generation per model
                                    (results/attn_traj)

Usage:
    python figures/fig_flip_directionality.py
"""
import collections, json, os
import numpy as np
import matplotlib.pyplot as plt
from style import (PROMPT, GEN, GREEN, INK, MUT, GRID, NEUTRAL, CORE, HFN, BASE,
                      load_core, clean, save)

rows = load_core()
rng = np.random.RandomState(0)
NB, NP_ = 2000, 2000


def counts(sub, cond):
    c = collections.Counter()
    for r in sub:
        x = r[cond]
        if x is None:
            continue
        bc = r["base"] == r["gt"]
        c["nc" if bc else "nw"] += 1
        if x != r["base"]:
            c["break" if bc else ("fix" if x == r["gt"] else "lat")] += 1
    return c


def dir_ci(c):
    n = c["break"] + c["fix"] + c["lat"]
    p = np.array([c["break"], c["fix"], c["lat"]]) / max(n, 1)
    draws = rng.multinomial(n, p, size=NB).astype(float)
    d = (draws[:, 0] - draws[:, 1]) / max(n, 1)
    return (c["break"] - c["fix"]) / max(n, 1), np.percentile(d, [2.5, 97.5])

# ---------------- fig3a: directionality grouped bars ----------------
fig, ax = plt.subplots(figsize=(3.4, 2.7))
names = list(CORE.values())
x = np.arange(len(names) + 1)   # +1 for pooled
w = 0.36
for i, (cm, name) in enumerate(list(CORE.items()) + [("ALL", "All (pooled)")]):
    sub = rows if cm == "ALL" else [r for r in rows if r["m"] == cm]
    for cond, col, dx in (("gen", GEN, -w / 2 - 0.02), ("prm", PROMPT, w / 2 + 0.02)):
        d, (lo, hi) = dir_ci(counts(sub, cond))
        print(f"  directionality {name:14s} {cond}: {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        ax.bar(x[i] + dx, d, w, color=col, zorder=3)
        ax.errorbar(x[i] + dx, d, yerr=[[d - lo], [hi - d]], fmt="none",
                    ecolor="#3a3a3a", elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels(["Qwen2.5-3B", "Qwen2.5-7B", "InternVL3-2B", "InternVL3-8B",
                    "Idefics2-8B", "OneVision-7B", "All (pooled)"], fontsize=7.8,
                   rotation=28, ha="right")
ax.set_ylabel("flip directionality  $(\\mathrm{break}-\\mathrm{fix})/\\mathrm{flips}$")
ax.set_ylim(-0.12, 0.58)
ax.bar(0, 0, color=GEN, label="blinded during generation")
ax.bar(0, 0, color=PROMPT, label="blinded at the prompt")
ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=1.0,
          borderaxespad=0.1).set_zorder(0.9)   # opaque box above the grid (0.5) but below bars and error bars
clean(ax)
save(fig, "main_fig1_flip_directionality")
plt.close(fig)

# ---------------- attention mass on the image during generation ----------------
from style import MODELS6_COLORS
fig, ax = plt.subplots(figsize=(3.4, 2.6))
curves = []
for (cm, hf), col in zip(HFN.items(), MODELS6_COLORS):
    f = os.path.join(BASE, "attn_traj", f"{hf}_mmstar.json")
    if not os.path.exists(f):
        continue
    d = json.load(open(f))
    xs = [r["decile"] * 10 - 5 for r in d["by_decile"]]
    ys = [100 * r["img"] for r in d["by_decile"]]
    curves.append(ys)
    ax.plot(xs, ys, color=col, alpha=0.8, lw=1.2, zorder=2, label=CORE[cm])
arr = np.array(curves)
ax.plot(xs, arr.mean(0), color="#000000", lw=2.6, solid_capstyle="round", zorder=3,
        label="mean")
ax.axhline(0, color=INK, lw=0.7)
ax.set_xlabel("generation progress (%)")
ax.set_ylabel("attention mass on the image (%)")
ax.set_xlim(0, 100)
ax.set_ylim(0, 14)
ax.legend(loc="upper right", frameon=False, fontsize=6.8, labelspacing=0.25,
          handlelength=1.5, borderaxespad=0.1)
clean(ax)
save(fig, "main_fig2_attention_generation")
plt.close(fig)
