"""Tracing baseline check (CPU only).

The blind pass of the corruption tracing blinds only the prompt-text tokens, so its generated
tokens still read the image ("question-blind"). This compares that baseline with the fully blind
core prompt-blind condition on the same items, and recomputes the destruction numbers of the
corruption-site table and of the depth profile (Figure 3) with the fully blind denominator.

Paper: appendix table "Accuracy on the 500 tracing samples per model" (sighted, question-blind,
fully blind, gap recovered) and the 43% versus 73% comparison in the text.

Output: outputs/tracing_baseline.json

Usage:
    python analysis/tracing_baseline.py
"""
import collections, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

RES = C.RES
A6 = {"qwen25_3b": "Qwen2.5-VL-3B-Instruct", "qwen25_7b": "Qwen2.5-VL-7B-Instruct",
      "internvl2b": "InternVL3-2B-hf", "internvl8b": "InternVL3-8B-hf",
      "idefics2_8b": "idefics2-8b", "onevision": "llava-onevision-qwen2-7b-ov-hf"}


def wii_dir(cm, ds):
    fx = os.path.join(RES, "where_is_image", f"{A6[cm]}_{ds}_per_sample.jsonl")
    return fx if os.path.exists(fx) else os.path.join(RES, "where_is_image", f"{A6[cm]}_{ds}_per_sample.jsonl")


def join(per_sample_path, cm, ds):
    core = {r["index"]: r for r in C.core_records(cm, ds)}
    out = []
    for line in open(per_sample_path):
        r = json.loads(line)
        c = core.get(r["index"])
        if c is None:
            continue
        out.append((r, c))
    return out


def main():
    res = {"tracing": {}, "profile": {}}
    print("== (a) where_is_image: 'blind' (prompt text blinded, generation sees image) vs core prompt_ko (fully blind)")
    for ds in ("mmstar", "mathvista"):
        for cm in A6:
            J = join(wii_dir(cm, ds), cm, ds)
            n = len(J)
            sighted = np.mean([r["sighted"] for r, _ in J])
            blind = np.mean([r["blind"] for r, _ in J])
            core_base = np.mean([c["base"].get("letter") == c["gt"] for _, c in J])
            core_prm = np.mean([c["prompt_ko"].get("letter") == c["gt"] for _, c in J])
            agree = np.mean([r["blind"] == int(c["prompt_ko"].get("letter") == c["gt"]) for r, c in J])
            dest = {}
            for L in ("L25", "L50", "L75"):
                a = np.mean([r[f"corrupt@{L}_text_all"] for r, _ in J])
                dest[L] = (100 * (sighted - a) / (sighted - blind), 100 * (sighted - a) / (sighted - core_prm))
            res["tracing"][f"{cm}/{ds}"] = dict(n=n, sighted=100 * sighted, blind=100 * blind, core_base=100 * core_base,
                                                core_prompt_ko=100 * core_prm, agree=100 * agree, dest_text_all=dest)
            print(f"  {ds:9s} {cm:12s} n={n} sighted={100*sighted:5.1f} blind(tracing)={100*blind:5.1f} "
                  f"core prompt_ko={100*core_prm:5.1f} (core base={100*core_base:5.1f}) | all-text destruction "
                  + "  ".join(f"{L}: {d[0]:5.0f}% -> {d[1]:5.0f}%" for L, d in dest.items()))
    print("== (a') layer_profile (main Figure 3): same comparison, text_all destruction at each depth")
    curves = {"tracing": [], "fully": []}
    for cm, hf in A6.items():
        J = join(os.path.join(RES, "layer_profile", f"{hf}_mmstar_per_sample.jsonl"), cm, "mmstar")
        prof = json.load(open(os.path.join(RES, "layer_profile", f"{hf}_mmstar.json")))
        s = np.mean([r["sighted"] for r, _ in J]); b = np.mean([r["blind"] for r, _ in J])
        p = np.mean([c["prompt_ko"].get("letter") == c["gt"] for _, c in J])
        ct, cf = [], []
        for pt in prof["profile"]:
            a = np.mean([r[f"L{pt['layer']}_text_all"] for r, _ in J])
            ct.append(100 * (s - a) / (s - b)); cf.append(100 * (s - a) / (s - p))
        curves["tracing"].append(ct); curves["fully"].append(cf)
        res["profile"][cm] = dict(n=len(J), sighted=100 * s, blind=100 * b, core_prompt_ko=100 * p,
                                  depth=[pt["depth_pct"] for pt in prof["profile"]], dest_tracing=ct, dest_fully_blind=cf,
                                  stored=[pt["text_all_destruction"] for pt in prof["profile"]])
        print(f"  {cm:12s} n={len(J)} sighted={100*s:5.1f} blind(tracing)={100*b:5.1f} core prompt_ko={100*p:5.1f}")
    depth = res["profile"]["qwen25_3b"]["depth"]
    mt, mf = np.mean(curves["tracing"], 0), np.mean(curves["fully"], 0)
    i = int(np.argmax(mt))
    print(f"  mean text_all destruction peak: {mt[i]:.1f}% at {depth[i]}% depth with the tracing 'blind' denominator; "
          f"{mf[i]:.1f}% at the same depth with the fully-blind (core prompt_ko) denominator; "
          f"fully-blind curve peak {mf.max():.1f}% at {depth[int(np.argmax(mf))]}%")
    res["profile_mean"] = dict(depth=depth, tracing=list(mt), fully_blind=list(mf))
    os.makedirs(C.OUT, exist_ok=True)
    json.dump(res, open(os.path.join(C.OUT, "tracing_baseline.json"), "w"), indent=1, default=float)
    print("wrote", os.path.join(C.OUT, "tracing_baseline.json"))


if __name__ == "__main__":
    main()
