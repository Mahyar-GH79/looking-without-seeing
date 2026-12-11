"""Qualitative examples: picks them by a fixed rule, exports the images and prints LaTeX boxes.

Needs full outputs (generated texts) and the COCO val2014 images ($LWS_DATA/coco/val2014).
Nothing is rendered to PDF: the boxes are typeset by LaTeX so the text stays selectable.

Selection rules (fixed before any output was read):
    VQA        the first two MMStar items, in dataset order, where the sighted answer is correct,
               the chain of thought changes under generation-blinding but the answer does not,
               and prompt-blinding does change it; plus the first item where generation-blinding
               does change the answer (InternVL3-2B)
    Captioning the first three COCO test images by image id, one per model, for three models that
               span the range of damage

Paper: appendix figures "Reasoning chains under the three conditions" and "Captioning under the
three conditions". Output: outputs/qualitative/.

Usage:
    python analysis/make_qual_boxes.py > outputs/qualitative/boxes.tex
"""
import json
import re
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from chair import Chair                                    # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "outputs", "qualitative")
from paths import COCO_IMAGES as COCO, COCO_INSTANCES as ANN   # under $LWS_DATA/coco
HEAD, TAIL = 20, 12
os.makedirs(OUT, exist_ok=True)

# model -> (display name, relative CIDEr loss on COCO from Table 8)
CAP_MODELS = [("InternVL3-2B-hf", "InternVL3-2B", 90),
              ("llava-onevision-qwen2-7b-ov-hf", "LLaVA-OneVision-7B", 68),
              ("idefics2-8b", "Idefics2-8B", 30)]


def tex(s):
    """Escape a model utterance for LaTeX and turn quotes into proper ones.

    Unicode quotes have to be folded to ASCII *first*, otherwise a caption that already
    contains a curly quote ends up with a stray pair (``BeautY Clinic''``'').
    """
    s = s.replace("\\", "\\textbackslash{}").replace("\n", " ").strip()
    for a, b in (("\u201c", '"'), ("\u201d", '"'), ("\u2018", "'"), ("\u2019", "'"),
                 ("\u2014", "---"), ("\u2013", "--"), ("\u2026", "\\dots")):
        s = s.replace(a, b)
    s = re.sub(r'"{2,}', '"', s)   # models emit runs like `Clinic"""`; one quote is meant
    for a, b in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"),
                 ("^", "\\textasciicircum{}")):
        s = s.replace(a, b)
    out, open_q = [], True
    for ch in s:
        if ch == '"':
            out.append("``" if open_q else "''"); open_q = not open_q
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def mark(caption, hall, gt, word2cat):
    """Wrap each COCO-object word in \\hallu (absent) or \\seen (present). Rule-based only:
    words outside the 80 COCO categories are left plain, so this under-marks by design."""
    hall, gt = set(hall), set(gt)
    parts = []
    for raw in caption.split():
        # Keep punctuation outside the highlight, but never strip quotes: tex() tracks
        # open/close state per call, so splitting `"HELLO"` yields two opening quotes.
        core = raw.rstrip(".,;:!?)")
        trail = raw[len(core):]
        k = "".join(c for c in core.lower() if c.isalpha())
        cat = word2cat.get(k) or word2cat.get(k.rstrip("s"))
        t, tr = tex(core), tex(trail) if trail else ""
        if cat and cat in hall:
            parts.append("\\hallu{%s}%s" % (t, tr))
        elif cat and cat in gt:
            parts.append("\\seen{%s}%s" % (t, tr))
        else:
            parts.append(t + tr)
    return " ".join(parts)


def elide(text):
    w = text.replace("\n", " ").split()
    if len(w) <= HEAD + TAIL + 4:
        return tex(" ".join(w))
    return tex(" ".join(w[:HEAD])) + " \\,\\textcolor{qgrey}{[\\dots]}\\, " + tex(" ".join(w[-TAIL:]))


# ------------------------------------------------------------------ VQA examples
QS = json.load(open(os.path.join(RES, "mmstar_questions.json")))
rows = [json.loads(l) for l in open(os.path.join(RES, "core_internvl2b_mmstar", "freerun.jsonl"))]
key = lambda r: int(r["index"].split("-")[1])

anchored = sorted([r for r in rows if r["base"].get("correct") and r.get("cot_changed")
                   and not r.get("ans_changed")
                   and r["gen_ko"].get("letter") == r["base"]["letter"]
                   and r["prompt_ko"].get("letter") not in (None, r["base"]["letter"])], key=key)[:2]
broken = sorted([r for r in rows if r["base"].get("correct")
                 and r["gen_ko"].get("letter") not in (None, r["base"]["letter"])], key=key)[:1]
vqa = anchored + broken

import data as D                                                   # noqa: E402
want = {r["index"] for r in vqa}
imgs = {}
for ex in D.load("mmstar"):
    if ex["index"] in want:
        im = ex["image"].convert("RGB")
        im.thumbnail((900, 900))
        fn = f"{ex['index']}.jpg"
        im.save(os.path.join(OUT, fn), quality=88)
        imgs[ex["index"]] = fn
    if len(imgs) == len(want):
        break

# ------------------------------------------------------------------ caption examples
ch = Chair(ANN)
avail = {int(f.split("_")[-1].split(".")[0]) for f in os.listdir(COCO) if f.endswith(".jpg")}
caps = []
for i, (mf, disp, loss) in enumerate(CAP_MODELS):
    rs = [json.loads(l) for l in open(os.path.join(RES, "caption_pilot", f"{mf}_cocotest.jsonl"))]
    r = sorted([x for x in rs if x["cocoid"] in avail], key=lambda x: x["cocoid"])[i]
    shutil.copy(os.path.join(COCO, r["filename"]), os.path.join(OUT, r["filename"]))
    caps.append((disp, loss, r))

json.dump({"vqa": [r["index"] for r in vqa],
           "caption": [(d, r["cocoid"]) for d, _, r in caps]},
          open(os.path.join(OUT, "_selection.json"), "w"), indent=2)

# ------------------------------------------------------------------ emit LaTeX
TAGS = [("base", "qbase", "with image"),
        ("gen_ko", "qgen", "blinded during generation"),
        ("prompt_ko", "qprompt", "blinded at the prompt")]


def open_box(img, header):
    return ("\\begin{qualbox}\n"
            "\\begin{minipage}[t]{0.23\\linewidth}\\vspace{0pt}\n"
            "  \\includegraphics[width=\\linewidth]{qual_images/%s}\n"
            "\\end{minipage}\\hfill\n"
            "\\begin{minipage}[t]{0.74\\linewidth}\\vspace{0pt}\n"
            "%s\n" % (img, header))


CLOSE = "\\end{minipage}\n\\end{qualbox}\n"

print("=" * 78)
print("%% ============ VQA boxes ============")
for r, kind in zip(vqa, ["answer anchored", "answer anchored", "answer broken"]):
    print("\n%% %s -- %s (base=%s gen=%s prompt=%s, truth=%s)"
          % (r["index"], kind, r["base"]["letter"], r["gen_ko"]["letter"],
             r["prompt_ko"]["letter"], r["gt"]))
    print(open_box(imgs[r["index"]], "\\textbf{\\small %s}\\par\\smallskip"
                   % tex(QS[r["index"]].replace("\n", "  "))), end="")
    for k, col, lab in TAGS:
        ok = r[k].get("correct")
        print("  \\qtag{%s}{%s}\\;\\qbadge{%s}{answer %s -- %s}\\par\\nopagebreak\n"
              "  {\\small %s}\\par\\smallskip"
              % (col, lab, "qseen" if ok else "qhal", r[k]["letter"],
                 "correct" if ok else "wrong", elide(r[k].get("text", ""))))
    print(CLOSE, end="")

print("\n%% ============ captioning boxes ============")
for disp, loss, r in caps:
    gt = ch.img_objs.get(r["cocoid"], set())
    print("\n%% %s, COCO %d (this model loses %d%%%% of CIDEr under generation-blinding)"
          % (disp, r["cocoid"], loss))
    print(open_box(r["filename"],
                   "\\textbf{\\small %s}\\;{\\footnotesize\\textcolor{qgrey}{COCO %d}}"
                   "\\par\\smallskip" % (disp, r["cocoid"])), end="")
    for k, col, lab in TAGS:
        cap = r[k].get("caption") or ""
        sc = ch.score_caption(cap, r["cocoid"])
        note = ("\\;{\\footnotesize\\textcolor{qgrey}{named but not in the image: %s}}"
                % tex(", ".join(sc["hall_objs"]))) if sc["hall_objs"] else ""
        print("  \\qtag{%s}{%s}\\par\\nopagebreak\n  {\\small %s}%s\\par\\smallskip"
              % (col, lab, mark(cap, sc["hall_objs"], gt, ch.word2cat), note))
    print(CLOSE, end="")

print("=" * 78)
print("images written to", os.path.relpath(OUT, ROOT))
for f in sorted(os.listdir(OUT)):
    print("   ", f)
