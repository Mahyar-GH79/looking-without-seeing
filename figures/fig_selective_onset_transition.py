"""Three appendix figures.

    appendix_fig7_risk_coverage      the survival probe as a tunable selective-prediction rule:
                                     the blinding onset T sweeps the coverage
    appendix_fig8_onset_trajectory   excess next-token entropy aligned to the blinding onset, step
                                     by step, with CI bands (zero before the onset by construction)
    appendix_fig9_transition_matrix  sighted answer -> blinded answer, row-normalized, for the two
                                     knockouts (six aligned models, MMStar)

Data: results/delayed_blind, results/entropy_vqa, results/caption_entropy and the core runs.

Usage:
    python figures/fig_selective_onset_transition.py
"""
import json, glob, os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from style import (PROMPT, GEN, GREEN, PURPLE, AMBER, INK, MUT, GRID, NEUTRAL,
                      MODELS6_COLORS, BASE, clean, save, core_by_index, core_records)
from style import NAVY

HF2CM = {"Qwen2.5-VL-3B-Instruct": "qwen25_3b", "Qwen2.5-VL-7B-Instruct": "qwen25_7b",
         "InternVL3-2B-hf": "internvl2b", "InternVL3-8B-hf": "internvl8b",
         "idefics2-8b": "idefics2_8b", "llava-onevision-qwen2-7b-ov-hf": "onevision"}


def rejoin(rows, hf):
    """delayed_blinding.py copies gt / base / gen_ko letters from the core run at run time;
    they are taken from the core run in results/ instead. keep{T} letters are the stored ones (they are new
    generations, not core letters). Rows whose re-joined base letter is missing are dropped, as
    delayed_blinding.py drops them at run time."""
    st = core_by_index(HF2CM[hf], "mmstar")
    out = []
    for r in rows:
        if r.get("index") not in st:
            continue
        gt, b, g = st[r["index"]]
        if b is None:
            continue
        r = dict(r, gt=gt, base=b, gen_ko_stored=g)
        out.append(r)
    return out

TASK_QA, TASK_CAP = NAVY, AMBER          # same task palette as main figs 6 and 7
rng = np.random.RandomState(0)

HF = {"Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
      "InternVL3-2B-hf": "InternVL3-2B", "InternVL3-8B-hf": "InternVL3-8B",
      "idefics2-8b": "Idefics2-8B", "llava-onevision-qwen2-7b-ov-hf": "OneVision-7B"}
A6 = ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "idefics2_8b", "onevision"]


def boot_ci(v, n=1000):
    v = np.asarray(v, float)
    if len(v) < 10:
        return np.nan, np.nan
    d = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(n)]
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


# ==================================================== FIG 7: risk-coverage
ONS = [("gen_ko_stored", 0), ("keep16", 16), ("keep48", 48), ("keep128", 128)]


def letter(v):
    return v if isinstance(v, str) else (v.get("letter") if isinstance(v, dict) else None)


fig, ax = plt.subplots(figsize=(3.4, 2.9))
pool = {t: [] for _, t in ONS}
pool_base = []
for i, (hf, disp) in enumerate(HF.items()):
    rows = [json.loads(l) for l in open(f"{BASE}/delayed_blind/{hf}_mmstar.jsonl")]
    rows = [r for r in rows if r.get("base") and r.get("gt")]
    rows = rejoin(rows, hf)
    base = np.mean([r["base"] == r["gt"] for r in rows])
    pool_base += [r["base"] == r["gt"] for r in rows]
    # y is the GAIN over this model's own full-coverage accuracy, so the single zero line
    # is the correct "random rejection" reference for every model (a pooled accuracy line
    # would put low-accuracy models below it and read as if the probe failed for them).
    xs, ys = [100.0], [0.0]                 # coverage 100% = keep everything, gain 0
    for key, t in ONS:
        keep = [r for r in rows if letter(r.get(key)) == r["base"]]
        xs.append(100 * len(keep) / len(rows))
        ys.append(100 * (np.mean([r["base"] == r["gt"] for r in keep]) - base))
        pool[t] += [r["base"] == r["gt"] for r in keep]
    print(f"  risk-coverage {disp:14s}:", [(t, round(x, 1), round(y, 2)) for (k_, t), x, y in zip(ONS, xs[1:], ys[1:])])
    o = np.argsort(xs)
    ax.plot(np.array(xs)[o], np.array(ys)[o], "-", color=MODELS6_COLORS[i], lw=1.0,
            alpha=0.6, zorder=2, label=disp)

pb = np.mean(pool_base)
px = np.array([100.0] + [100 * len(pool[t]) / len(pool_base) for _, t in ONS])
py = np.array([0.0] + [100 * (np.mean(pool[t]) - pb) for _, t in ONS])
o = np.argsort(px)
px, py = px[o], py[o]
ax.axhline(0, color=MUT, lw=1.1, ls=(0, (4, 3)), zorder=1)
ax.annotate("random rejection (no signal)", (102, 0), xytext=(0, -10),
            textcoords="offset points", ha="right", fontsize=7.0, color=MUT)
ax.plot(px, py, "-", color=INK, lw=2.3, zorder=4, label="pooled")
ax.plot(px, py, "o", ms=4.6, color=INK, mec="white", mew=0.8, zorder=5)
for key, t in ONS:
    x = 100 * len(pool[t]) / len(pool_base)
    y = 100 * (np.mean(pool[t]) - pb)
    ax.annotate(f"$T{{=}}{t}$", (x, y), xytext=(0, 7), textcoords="offset points",
                ha="center", fontsize=7.2, color=INK)
ax.set_xlabel("coverage: answers retained (%)")
ax.set_ylabel("accuracy gain over keeping\nevery answer (pp)")
ax.set_xlim(48, 104)
ax.set_ylim(-1.5, 15.5)
ax.legend(loc="upper right", frameon=False, fontsize=6.6, labelspacing=0.22,
          handlelength=1.3, borderaxespad=0.2, ncol=2, columnspacing=1.0)
clean(ax)
save(fig, "appendix_fig7_risk_coverage")
plt.close(fig)
print("  risk-coverage pooled:", [(t, round(100*len(pool[t])/len(pool_base), 1),
                                   round(100*np.mean(pool[t]), 1)) for _, t in ONS],
      " base", round(pb, 1))


# ============================================ FIG 8: peri-onset entropy trajectory
def peri(dirn, pat, T, lo, hi):
    acc = {o: [] for o in range(lo, hi + 1)}
    for f in sorted(glob.glob(os.path.join(dirn, pat))):
        for line in open(f):
            r = json.loads(line)
            if "error" in r:
                continue
            be = r.get("base", {}).get("ent", [])
            ce = r.get(f"keep{T}", {}).get("ent", [])
            for o in range(lo, hi + 1):
                i = T + o
                if 0 <= i < len(be) and i < len(ce):
                    d = ce[i] - be[i]
                    if np.isfinite(d):
                        acc[o].append(d)
    return acc


LO, HI = -8, 24
fig, ax = plt.subplots(figsize=(3.4, 2.8))
for dirn, pat, T, col, lab in (
        (f"{BASE}/entropy_vqa", "*_mmstar.jsonl", 16, TASK_QA, "question answering"),
        (f"{BASE}/caption_entropy", "*_cocotest.jsonl", 4, TASK_CAP, "captioning")):
    a = peri(dirn, pat, T, LO, HI)
    xs = np.array([o for o in range(LO, HI + 1) if len(a[o]) >= 500])  # plain captions
    # are ~12 tokens, so the captioning window runs out; 500 keeps the curve honest
    mu = np.array([np.mean(a[o]) for o in xs])
    ci = np.array([boot_ci(a[o]) for o in xs])
    ax.fill_between(xs, ci[:, 0], ci[:, 1], color=col, alpha=0.20, lw=0, zorder=2)
    ax.plot(xs, mu, "-", color=col, lw=1.9, zorder=3, label=f"{lab} ($T{{=}}{T}$)")
ax.axvline(0, color=NAVY, lw=0.9, ls=(0, (3, 2.5)), zorder=1)
ax.axhline(0, color=INK, lw=0.8, zorder=1)
ax.annotate("image access severed", (0, 0.97), xytext=(-4, 0), textcoords="offset points",
            fontsize=7.2, color=NAVY, rotation=90, va="top", ha="right",
            xycoords=("data", "axes fraction"))   # left of the line: that region is empty
ax.set_xlabel("decode step relative to blinding onset")
ax.set_ylabel("excess next-token entropy (nats)")
ax.set_xlim(LO, HI)
ax.set_ylim(-0.12, 1.05)
ax.legend(loc="upper right", frameon=False, fontsize=7.4, labelspacing=0.3,
          handlelength=1.5, borderaxespad=0.2)
clean(ax)
save(fig, "appendix_fig8_onset_trajectory")
plt.close(fig)


# ============================================ FIG 9: answer-transition matrices
L = "ABCD"
CMAP = LinearSegmentedColormap.from_list("paper", ["#ffffff", "#cfe3f0", "#7fb6d6", PROMPT])
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
stats = {}
for ax, cond, title, tcol in ((axes[0], "gen_ko", "blinded during generation", GEN),
                              (axes[1], "prompt_ko", "blinded at the prompt", PROMPT)):
    M = np.zeros((4, 4))
    for m in A6:
        for r in core_records(m, "mmstar"):
            b, x = r["base"].get("letter"), r[cond].get("letter")
            if isinstance(b, str) and isinstance(x, str) and b in L and x in L:
                M[L.index(b), L.index(x)] += 1
    R = 100 * M / M.sum(axis=1, keepdims=True)
    im = ax.imshow(R, cmap=CMAP, vmin=0, vmax=72, aspect="equal")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{R[i, j]:.0f}", ha="center", va="center", fontsize=8.4,
                    color="white" if R[i, j] > 45 else INK,
                    fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(4)); ax.set_xticklabels(list(L), fontsize=8.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(list(L), fontsize=8.5)
    ax.set_xlabel("answer when blinded", fontsize=9)
    ax.set_title(title, fontsize=9.2, color=tcol, fontweight="bold", pad=6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    off = M.copy(); np.fill_diagonal(off, 0)
    stats[cond] = (np.diag(R).mean(), 100 * off.sum(axis=0) / off.sum())
axes[0].set_ylabel("answer with the image", fontsize=9)
cb = fig.colorbar(im, ax=axes, fraction=0.030, pad=0.02)
cb.set_label("share of that row (%)", fontsize=8.5)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8, length=0)
save(fig, "appendix_fig9_transition_matrix")
plt.close(fig)
for k, (d, c) in stats.items():
    print(f"  {k}: mean diagonal {d:.1f}%   destination shares {np.round(c,1)}")
