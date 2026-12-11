"""Figure 4 (task boundary) and Figure 5 (onset-locked entropy contrast).

    main_fig6_task_boundary      performance lost under generation-blinding per model: accuracy in
                                 question answering vs CIDEr in captioning
    main_fig7_entropy_contrast   onset-locked entropy response when image access is severed,
                                 question answering vs captioning

Data: core runs, results/caption_pilot/metrics_*.json, results/entropy_summary.json.

Usage:
    python figures/fig_task_boundary.py
"""
import json, os
import numpy as np
import matplotlib.pyplot as plt
from style import (PROMPT, GEN, GREEN, PURPLE, AMBER, INK, MUT, GRID, NEUTRAL, CORE,
                      DATASETS, MODELS6_COLORS, BASE, load_core, clean, save)
from style import NAVY

# Task-contrast palette for the two boundary figures: navy (deciding) vs gold (describing).
# Deliberately distinct from GEN/PROMPT, which mean "blinding phase" in every other figure.
TASK_QA = os.environ.get("TASK_QA", NAVY)
TASK_CAP = os.environ.get("TASK_CAP", AMBER)
TASK_EDGE = os.environ.get("TASK_EDGE", "none")

CAP = json.load(open(os.path.join(BASE, "caption_pilot", "metrics_coco.json")))
CAPF = json.load(open(os.path.join(BASE, "caption_pilot", "metrics_flickr.json")))
ENT = json.load(open(os.path.join(BASE, "entropy_summary.json")))
# caption files are keyed by HF basename; map to display names in CORE order
CAPKEY = {"Qwen2.5-VL-3B": "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B": "Qwen2.5-VL-7B-Instruct",
          "InternVL3-2B": "InternVL3-2B-hf", "InternVL3-8B": "InternVL3-8B-hf",
          "Idefics2-8B": "idefics2-8b", "LLaVA-OneVision-7B": "llava-onevision-qwen2-7b-ov-hf"}
NAMES = ["Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "InternVL3-2B", "InternVL3-8B",
         "Idefics2-8B", "LLaVA-OneVision-7B"]
SHORT = ["Qwen2.5-3B", "Qwen2.5-7B", "InternVL3-2B", "InternVL3-8B",
         "Idefics2-8B", "OneVision-7B"]
CMKEY = dict(zip(NAMES, ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b",
                         "idefics2_8b", "onevision"]))

# ---------- VQA relative damage from generation-blinding ----------
rows = load_core()
vqa_rel = {}
for disp, cm in CMKEY.items():
    sub = [r for r in rows if r["m"] == cm]
    b = np.mean([r["base"] == r["gt"] for r in sub])
    g = np.mean([r["gen"] == r["gt"] for r in sub if r["gen"] is not None])
    vqa_rel[disp] = 100 * (b - g) / b
cap_rel = {n: 100 * (CAP[CAPKEY[n]]["base"]["CIDEr"] - CAP[CAPKEY[n]]["gen_ko"]["CIDEr"])
              / max(CAP[CAPKEY[n]]["base"]["CIDEr"], 1e-9) for n in NAMES}

# ================= main_fig6: the task boundary =================
fig, ax = plt.subplots(figsize=(3.4, 3.0))
y = np.arange(len(NAMES))[::-1]
h = 0.36
def pct(v):
    """sub-1% values need a decimal, otherwise InternVL3-8B's -0.4 prints as '-0%'."""
    out = f"{v:.0f}%" if abs(v) >= 1 else f"{v:.1f}%"
    return out.replace("-", "\u2212")                   # typographic minus


for i, n in enumerate(NAMES):
    v, c = vqa_rel[n], cap_rel[n]
    ax.barh(y[i] + h / 2 + 0.02, v, h, color=TASK_QA, zorder=3,
            edgecolor=TASK_EDGE, linewidth=0.6)
    ax.barh(y[i] - h / 2 - 0.02, c, h, color=TASK_CAP, zorder=3,
            edgecolor=TASK_EDGE, linewidth=0.6)
    # a negative value (blinding helped) is labelled just right of zero, away from the model names
    ax.annotate(pct(v), (max(v, 0.0), y[i] + h / 2 + 0.02), xytext=(3, 0),
                textcoords="offset points", va="center", ha="left",
                fontsize=7.4, color=INK)
    ax.annotate(pct(c), (c, y[i] - h / 2 - 0.02), xytext=(3, 0),
                textcoords="offset points", va="center", fontsize=7.4, color=INK,
                fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(SHORT, fontsize=8)
ax.set_xlim(-2, 112)          # InternVL3-8B's -0.4% bar is tiny; its label sits right of zero
ax.axvline(0, color=INK, lw=0.7, zorder=2)
ax.set_ylim(-0.75, len(NAMES) - 0.25)
ax.set_xlabel("performance lost when blinded\nduring generation (%)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=TASK_QA, edgecolor=TASK_EDGE,
                         label="question answering (accuracy)"),
                   Patch(facecolor=TASK_CAP, edgecolor=TASK_EDGE,
                         label="captioning (CIDEr)")],
          loc="lower left", bbox_to_anchor=(0.0, 1.005), frameon=False, fontsize=7.6,
          borderaxespad=0.0, labelspacing=0.25, handlelength=1.5)
clean(ax, grid_axis="x")
save(fig, "main_fig6_task_boundary")
plt.close(fig)

# ================= main_fig7: entropy contrast =================
fig, ax = plt.subplots(figsize=(3.4, 2.8))
groups = [("mmstar", "question\nanswering", TASK_QA, ["16", "48", "128"]),
          ("caption", "captioning", TASK_CAP, ["2", "4", "8"])]
xpos, labels, ticks = [], [], []
cur = 0
for task, glab, col, keys in groups:
    for k in keys:
        d = ENT[task]["pooled"][k]
        val = d["pct_of_step"]
        lo = 100 * d["ci"][0] / ENT[task]["reference_entropy"]
        hi = 100 * d["ci"][1] / ENT[task]["reference_entropy"]
        ax.bar(cur, val, 0.62, color=col, zorder=3, edgecolor=TASK_EDGE, linewidth=0.6)
        ax.errorbar(cur, val, yerr=[[val - lo], [hi - val]], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=4)
        ax.annotate(f"{val:.0f}%", (cur, hi), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=7.8, color=INK, fontweight="bold")
        xpos.append(cur); labels.append(k); cur += 1
    ticks.append((np.mean(xpos[-3:]), glab))
    cur += 0.9
ax.set_xticks(xpos)
ax.set_xticklabels(labels, fontsize=7.8)
for (xc, glab), col in zip(ticks, (TASK_QA, TASK_CAP)):
    ax.text(xc, 77.5, glab.replace("\n", " "), ha="center", va="top", fontsize=8.8,
            color=col, fontweight="bold")
ax.set_xlabel("blinding onset $T$ (decode steps)")
ax.set_ylabel("uncertainty response at onset\n(% of a typical step's entropy)")
ax.set_ylim(0, 79)
ax.axhline(0, color=INK, lw=0.8)
clean(ax)
save(fig, "main_fig7_entropy_contrast")
plt.close(fig)
print("\nVQA rel. damage:", {k: round(v, 1) for k, v in vqa_rel.items()})
print("CAP rel. damage:", {k: round(v, 1) for k, v in cap_rel.items()})
