"""Scores the A-OKVQA format test (results/format_factorial) (CPU only, needs full outputs).

Per model and arm: the sighted score, the change under generation- and prompt-blinding, and the
share of the image's gain kept at the prompt,

    kept = 1 - (base - gen_blind) / (base - prompt_blind),

which puts accuracy, VQA accuracy and caption object recall on one scale. Open-ended answers are
extracted by rule (oe_extract in experiments/format_factorial.py) and scored with the official
leave-one-out VQA accuracy against the ten human answers.

The paper's numbers (Table 3) come from appendix_numbers.py, section "factorial", which imports
the helpers here.

Usage:
    python analysis/analyze_format_factorial.py
"""
import collections, json, os, re, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))   # oe_extract
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from caption_metrics import cider
from format_factorial import oe_extract

BASE = os.path.join(os.path.dirname(__file__), "..", "results")
from paths import COCO_CAPTIONS as CAPS        # $LWS_DATA/coco/annotations/captions_val2014.json
CONDS = ("base", "gen_ko", "prompt_ko")
QARMS = ("mc_direct", "mc_cot", "oe_direct", "oe_cot")

_NUM = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ART = {"a", "an", "the"}


def norm(s):
    s = (s or "").lower().replace("\n", " ").strip()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    s = re.sub(r"[^\w\s']", " ", s).replace("'", "")
    return " ".join(_NUM.get(w, w) for w in s.split() if w not in _ART)


def vqa_acc(pred, answers):
    """Official VQA accuracy: mean over the ten leave-one-out subsets of min(1, matches / 3)."""
    p = norm(pred)
    gts = [norm(a) for a in answers]
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(g == p for g in others) / 3.0))
    return float(np.mean(accs))


def answer(x, arm):
    """The committed answer. Open-ended CoT answers are re-extracted from the stored text with the
    current extractor, so runs started before the extractor fix are scored identically."""
    if arm != "oe_cot":
        return x["answer"]
    a = oe_extract(x["text"])
    if a is None:
        a = oe_extract(x["forced_text"]) if x.get("forced_text") else x["answer"]
    if a:
        a = re.sub(r"^\W*(final\s+)?answer\W*", "", a, flags=re.I).strip() or a
    return a


def anatomy(pairs):
    """pairs: (base_answer, cond_answer, base_correct, cond_correct)."""
    t = collections.Counter()
    for a, b, ca, cb in pairs:
        t["nc" if ca else "nw"] += 1
        if b != a:
            if ca and not cb:
                t["brk"] += 1
            elif cb and not ca:
                t["fix"] += 1
            else:
                t["lat"] += 1
    fl = t["brk"] + t["fix"] + t["lat"]
    n = t["nc"] + t["nw"]
    pw = (t["fix"] + t["lat"]) / max(t["nw"], 1)
    pc = t["brk"] / max(t["nc"], 1)
    return dict(n=n, flip=fl / max(n, 1), dir=(t["brk"] - t["fix"]) / max(fl, 1), brk=t["brk"], fix=t["fix"],
                anchor=pw / max(pc, 1e-9))


def main():
    from chair import Chair
    ch = Chair()
    refs = collections.defaultdict(list)
    for a in json.load(open(CAPS))["annotations"]:
        refs[a["image_id"]].append(a["caption"])
    d = os.path.join(BASE, "format_factorial")
    out = {}
    pooled = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in sorted(os.listdir(d)):
        if not f.endswith(".jsonl"):
            continue
        model = f[:-6]
        rows = [json.loads(l) for l in open(os.path.join(d, f))]
        rows = [r for r in rows if "error" not in r]
        res = {}
        for arm in QARMS:
            rs = [r for r in rows if arm in r]
            if not rs:
                continue
            sc = {}
            for c in CONDS:
                if arm.startswith("mc"):
                    sc[c] = [float(r[arm][c]["answer"] == r["gt_letter"]) for r in rs]
                else:
                    sc[c] = [vqa_acc(answer(r[arm][c], arm), r["direct_answers"]) for r in rs]
            b, g, p = (100 * np.mean(sc[c]) for c in CONDS)
            key = (lambda x: norm(x)) if arm.startswith("oe") else (lambda x: x)
            pairs = lambda c: [(key(answer(r[arm]["base"], arm)), key(answer(r[arm][c], arm)), sb >= 0.5, sx >= 0.5)
                               for r, sb, sx in zip(rs, sc["base"], sc[c])]
            res[arm] = dict(n=len(rs), base=b, d_gen=g - b, d_prompt=p - b,
                            share=(b - g) / (b - p) if b - p > 1e-9 else float("nan"),
                            gen=anatomy(pairs("gen_ko")), prompt=anatomy(pairs("prompt_ko")),
                            forced={c: float(np.mean([r[arm][c]["forced"] for r in rs])) for c in CONDS},
                            gen_len={c: float(np.median([r[arm][c]["gen_len"] for r in rs])) for c in CONDS})
            for c in CONDS:
                pooled[arm][c].extend(sc[c])
        for arm in ("cap_short", "cap_long"):
            rs = [r for r in rows if arm in r]
            if not rs:
                continue
            m = {}
            for c in CONDS:
                caps = [r[arm][c]["answer"] or "" for r in rs]
                ids = [r["image_id"] for r in rs]
                agg = ch.aggregate([ch.score_caption(x, i) for x, i in zip(caps, ids)])
                m[c] = dict(cider=cider(caps, [refs[i] for i in ids]) if arm == "cap_short" else None,
                            chair_s=100 * agg.get("chair_s", agg.get("CHAIR_s", 0)),
                            chair_i=100 * agg.get("chair_i", agg.get("CHAIR_i", 0)),
                            recall=100 * agg.get("recall", 0),
                            words=float(np.mean([len(x.split()) for x in caps])))
            # share on object coverage (annotated objects mentioned): defined for both lengths, and
            # well-posed under prompt-blinding, whose refusals mention nothing (CHAIR is then 0)
            met = "recall"
            b, g, p = (m[c][met] for c in CONDS)
            res[arm] = dict(n=len(rs), metrics=m, share=(b - g) / (b - p) if abs(b - p) > 1e-9 else float("nan"),
                            share_metric=met)
        out[model] = res
        print(f"\n== {model}")
        for arm, v in res.items():
            if arm in QARMS:
                print(f"  {arm:9s} n={v['n']:3d} base={v['base']:5.1f} dGen={v['d_gen']:+5.1f} dPrompt={v['d_prompt']:+6.1f} "
                      f"share={v['share']:5.2f} | gen flip={100*v['gen']['flip']:3.0f}% dir={v['gen']['dir']:+.2f} "
                      f"anchor=x{v['gen']['anchor']:.1f} | prompt dir={v['prompt']['dir']:+.2f}  len={v['gen_len']['base']:.0f}")
            else:
                mm = v["metrics"]
                print(f"  {arm:9s} n={v['n']:3d} " + "  ".join(
                    f"{c}: CIDEr={mm[c]['cider'] if mm[c]['cider'] is not None else float('nan'):.2f} "
                    f"CHs={mm[c]['chair_s']:.1f} rec={mm[c]['recall']:.1f} w={mm[c]['words']:.0f}"
                    for c in CONDS) + f"  share({v['share_metric']})={v['share']:.2f}")
    print("\n== pooled question arms (all models)")
    for arm in QARMS:
        if pooled[arm]["base"]:
            b, g, p = (100 * np.mean(pooled[arm][c]) for c in CONDS)
            print(f"  {arm:9s} base={b:5.1f} dGen={g-b:+5.1f} dPrompt={p-b:+6.1f} share={(b-g)/(b-p):.2f}")
    os.makedirs(os.path.join(BASE, "numbers"), exist_ok=True)
    json.dump(out, open(os.path.join(BASE, "numbers", "format_factorial.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
