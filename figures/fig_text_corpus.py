"""Text-corpus figures from the core runs (six aligned models).

    main_fig4_confabulation     share of responses that refer to the image after the point where
                                the blinded chain diverges (sighted vs generation-blind), and the
                                share that state missing image access (generation- vs prompt-blind)
    main_fig5_survival_probe    accuracy of all answers vs answers that survive generation-blinding
    appendix_fig3_divergence    word position at which the generation-blind chain first diverges,
                                with the flip rate per bucket

Uses the text-derived features of src/text_features.py, so it runs on full outputs and on the
compact results alike.

Usage:
    python figures/fig_text_corpus.py
"""
import collections, re
import numpy as np
import matplotlib.pyplot as plt
from style import (PROMPT, GEN, PURPLE, INK, MUT, GRID, NEUTRAL, CORE,
                      load_core, clean, save)

rows = load_core(with_text=True)      # each row carries the text features "tf" of src/text_features.py


# ---------------- fig6a: confabulation, horizontal bars ----------------
suf = []
for r in rows:
    f = r["tf"]
    if not f["has_b"] or not f["has_g"]:
        continue
    if f["suf8"]:                      # both suffixes after the divergence point have >= 8 words
        suf.append((f["vis_b"], f["vis_g"]))   # visual words after divergence: sighted, blinded
vb = 100 * np.mean([s[0] for s in suf])
vg = 100 * np.mean([s[1] for s in suf])
ack_g = 100 * np.mean([r["tf"]["ack_g"] for r in rows if r["tf"]["has_g"]])
ack_p = 100 * np.mean([r["tf"]["ack_p"] for r in rows if r["tf"]["has_p"]])

fig, ax = plt.subplots(figsize=(3.1, 2.5))
items = [("sighted", vb, INK), ("blinded during\ngeneration", vg, GEN),
         (None, None, None),
         ("blinded during\ngeneration ", ack_g, GEN),
         ("blinded at\nthe prompt", ack_p, PROMPT)]
ys = [4.0, 3.2, None, 1.6, 0.8]
for (lab, v, col), y in zip(items, ys):
    if lab is None:
        continue
    ax.barh(y, v, 0.62, color=col, zorder=3)
    ax.annotate(f"{v:.1f}%" if v < 10 else f"{v:.0f}%", (v, y), xytext=(4, 0),
                textcoords="offset points", va="center", fontsize=8.5, color=INK,
                fontweight="bold")
    ax.text(-1.2, y, lab.strip(), ha="right", va="center", fontsize=8.0, color=INK,
            linespacing=1.15)
ax.set_xlim(0, 58)
ax.set_ylim(0.25, 4.9)
ax.set_yticks([])
ax.set_xlabel("share of responses (%)")
clean(ax, grid_axis="x")
ax.spines["left"].set_visible(False)
print(f"  confabulation: visual refs sighted={vb:.2f}% gen-blind={vg:.2f}% (n={len(suf)}); "
      f"ack gen={ack_g:.3f}% prompt={ack_p:.3f}%")
save(fig, "main_fig4_confabulation")
plt.close(fig)

# ---------------- fig6b: survival probe, slope chart ----------------
from style import MODELS6_COLORS
fig, ax = plt.subplots(figsize=(3.4, 3.0))
x0, x1 = 0, 1
for (cm, name), col in zip(CORE.items(), MODELS6_COLORS):
    sub = [r for r in rows if r["m"] == cm and r["gen"] is not None]
    keep = [r for r in sub if r["gen"] == r["base"]]
    a0 = 100 * np.mean([r["base"] == r["gt"] for r in sub])
    a1 = 100 * np.mean([r["base"] == r["gt"] for r in keep])
    cov = 100 * len(keep) / len(sub)
    print(f"  survival {name:14s}: {a0:.2f} -> {a1:.2f} ({a1-a0:+.2f}pp) at {cov:.1f}% coverage")
    ax.plot([x0, x1], [a0, a1], color=col, lw=1.5, alpha=0.85, zorder=2,
            label=f"{name} ({cov:.0f}%)")
    ax.plot(x0, a0, "o", ms=4.6, color=col, mec="white", mew=0.5, zorder=3)
    ax.plot(x1, a1, "o", ms=4.6, color=col, mec="white", mew=0.5, zorder=3)
sub = [r for r in rows if r["gen"] is not None]
keep = [r for r in sub if r["gen"] == r["base"]]
a0 = 100 * np.mean([r["base"] == r["gt"] for r in sub])
a1 = 100 * np.mean([r["base"] == r["gt"] for r in keep])
print(f"  survival pooled: {a0:.2f} -> {a1:.2f} ({a1-a0:+.2f}pp) at {100*len(keep)/len(sub):.1f}% coverage")
ax.plot([x0, x1], [a0, a1], color="#000000", lw=2.8, zorder=4)
ax.plot(x0, a0, "D", ms=6.5, color="#000000", mec="white", mew=0.6, zorder=5)
ax.plot(x1, a1, "D", ms=6.5, color="#000000", mec="white", mew=0.6, zorder=5)
ax.annotate(f"pooled: {a0:.1f}% \u2192 {a1:.1f}%", (x1, a1), xytext=(8, -14),
            textcoords="offset points", va="center", fontsize=8.6, color="#000000",
            fontweight="bold")
ax.set_xticks([x0, x1])
ax.set_xticklabels(["all\nanswers", "answers surviving\ngeneration-blinding"], fontsize=8.6)
ax.set_xlim(-0.15, 1.75)
ax.set_ylabel("accuracy (%)")
ax.set_ylim(42, 80)
ax.set_ylim(42, 84)
ax.legend(loc="upper right", frameon=False, fontsize=6.9, labelspacing=0.25,
          handlelength=1.4, borderaxespad=0.1,
          title="model (retained coverage)", title_fontsize=7.0)
clean(ax)
save(fig, "main_fig5_survival_probe")
plt.close(fig)

# ---------------- fig6c: divergence anatomy ----------------
buckets = ["1–4", "5–16", "17–64", "65+"]
cnt = {b: [0, 0] for b in buckets}
for r in rows:
    f = r["tf"]
    if r["gen"] is None or not f["has_b"] or not f["has_g"] or f["same_bg"]:
        continue
    d = f["div"]                           # word index where the blinded chain diverges
    b = "1–4" if d < 5 else "5–16" if d < 17 else "17–64" if d < 65 else "65+"
    cnt[b][1] += 1
    if r["gen"] != r["base"]:
        cnt[b][0] += 1
tot = sum(v[1] for v in cnt.values())
print("  divergence:", {b: (cnt[b][1], round(100 * cnt[b][1] / tot, 1), round(100 * cnt[b][0] / max(cnt[b][1], 1), 1))
                        for b in buckets}, f"diverged {100*tot/len(rows):.1f}% of {len(rows)}")
fig, ax = plt.subplots(figsize=(3.4, 2.5))
x = np.arange(4)
share = [100 * cnt[b][1] / tot for b in buckets]
flip = [100 * cnt[b][0] / max(cnt[b][1], 1) for b in buckets]
RAMP = ["#9ecae1", "#4292c6", "#08519c", "#08306b"]
ax.bar(x, share, 0.6, color=RAMP, zorder=3)
for xi, s, f in zip(x, share, flip):
    ax.annotate(f"{s:.0f}%", (xi, s), xytext=(0, 2.5), textcoords="offset points",
                ha="center", fontsize=8.5, color=INK, fontweight="bold")
    ax.annotate(f"flips: {f:.0f}%", (xi, s), xytext=(0, 14), textcoords="offset points",
                ha="center", fontsize=7.8, color=MUT)
ax.set_xticks(x)
ax.set_xticklabels(buckets)
ax.set_xlabel("word at which the blinded CoT diverges")
ax.set_ylabel("share of diverged trajectories (%)")
ax.set_ylim(0, 60)
ax.text(0.98, 0.95, f"{100*tot/len(rows):.0f}% of all CoTs diverge",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.4, color=INK)
clean(ax)
save(fig, "appendix_fig3_divergence")
plt.close(fig)
