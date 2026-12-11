"""Shared style and data loaders for every figure script.

Times New Roman, the Okabe-Ito colour-blind-safe palette, one chart per file. Importing this module
applies the style. Figures are written as PDF and PNG to outputs/figures/ (override with FIG_OUT).
The pale grid of the paper figures is on by default; set FIG_GRID=0 to switch it off.
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "analysis"))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import common as C                         # noqa: E402

# ---- Okabe-Ito palette (colour-blind safe) ----
PROMPT = "#0072B2"   # blue      : prompt-phase / prompt-blind  (fixed semantics)
GEN    = "#D55E00"   # vermillion: generation-phase / gen-blind (fixed semantics)
GREEN  = "#009E73"   # bluish green : accents (correct / gains)
PURPLE = "#CC79A7"   # reddish purple : survival probe
SKY    = "#56B4E9"
AMBER  = "#E69F00"
INK    = "#1a1a1a"
NAVY   = "#1B2A6B"   # reference lines and their labels; question answering in the task-contrast figures
IMGGOLD= "#D9A400"   # image-token control (main Fig. 3)
MUT    = NAVY
GRID   = NAVY
NEUTRAL= INK         # "sighted" / baseline bars
MODELS6_COLORS = [PROMPT, GEN, GREEN, AMBER, PURPLE, SKY]

plt.rcParams.update({
    "font.family": "Times New Roman",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.linewidth": 0.7,
    "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.labelcolor": INK, "axes.labelsize": 9.5,
    "legend.fontsize": 8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

BASE = C.RES
CORE = {"qwen25_3b": "Qwen2.5-VL-3B", "qwen25_7b": "Qwen2.5-VL-7B",
        "internvl2b": "InternVL3-2B", "internvl8b": "InternVL3-8B",
        "idefics2_8b": "Idefics2-8B", "onevision": "OneVision-7B"}
CORE8 = dict(CORE, gemma3_4b="Gemma3-4B", gemma3_12b="Gemma3-12B")
DATASETS = ("mmstar", "mathvista", "mmmu")
DSN = {"mmstar": "MMStar", "mathvista": "MathVista", "mmmu": "MMMU"}
HFN = {"qwen25_3b": "Qwen2.5-VL-3B-Instruct", "qwen25_7b": "Qwen2.5-VL-7B-Instruct",
       "internvl2b": "InternVL3-2B-hf", "internvl8b": "InternVL3-8B-hf",
       "idefics2_8b": "idefics2-8b", "onevision": "llava-onevision-qwen2-7b-ov-hf"}


def load_core(models=None, with_text=False):
    """Rows of the three-condition core corpus (one dict per sample with a parseable base answer).

    with_text=True adds the text-derived features of src/text_features.py under key "tf"
    (computed from the generated texts in full runs, read from the compact files otherwise)."""
    models = models or CORE
    if with_text:
        import text_features as TF
    rows = []
    for cm in models:
        for ds in DATASETS:
            for r in C.core_records(cm, ds):
                b = r["base"].get("letter")
                if b is None or r["gt"] is None:
                    continue
                row = dict(m=cm, ds=ds, gt=r["gt"], base=b,
                           gen=r["gen_ko"].get("letter"), prm=r["prompt_ko"].get("letter"))
                if with_text:
                    row["tf"] = TF.of_record(r)
                rows.append(row)
    return rows


def core_records(cm, ds):
    return C.core_records(cm, ds)


def core_by_index(cm, ds):
    """index -> (gt, base letter, generation-blind letter) from a core run."""
    return {r["index"]: (r["gt"], r["base"].get("letter"), r["gen_ko"].get("letter"))
            for r in C.core_records(cm, ds)}


SUPP_GRID = "#D5DCEC"   # pale blue-tinted grid


def supp_grid(ax, axis="y"):
    """Pale grid used in the paper figures (FIG_GRID=0 disables it)."""
    if os.environ.get("FIG_GRID", "1") != "0":
        ax.grid(axis=axis, color=SUPP_GRID, lw=0.6)
        ax.set_axisbelow(True)


def clean(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        supp_grid(ax, grid_axis)
    ax.set_axisbelow(True)


def save(fig, name):
    outdir = os.environ.get("FIG_OUT") or os.path.join(C.OUT, "figures")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, name)
    fig.savefig(out + ".pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print("saved", name, "->", outdir)
