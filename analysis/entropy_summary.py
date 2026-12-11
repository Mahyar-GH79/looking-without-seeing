"""Onset-locked entropy analysis for both tasks (CPU only) -> results/entropy_summary.json.

For onset T and window W: the mean per-step entropy in [T, T+W) minus [T-W, T) in the blinded
run, minus the same quantity at the same positions in the unblinded run. The baseline correction
removes the natural entropy drift of a generation, so the remainder is attributable to the
intervention. W = 8 for question answering (T = 16, 48, 128) and W = 2 for captioning
(T = 2, 4, 8). Bootstrap CIs use 2,000 resamples (seed 0).

Paper: Figure 5 and the appendix entropy table.

Usage:
    python analysis/entropy_summary.py
"""
import json, glob, os
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "entropy_summary.json")
NAME = {"Qwen2.5-VL-3B-Instruct": "Qwen2.5-VL-3B", "Qwen2.5-VL-7B-Instruct": "Qwen2.5-VL-7B",
        "InternVL3-2B-hf": "InternVL3-2B", "InternVL3-8B-hf": "InternVL3-8B",
        "idefics2-8b": "Idefics2-8B", "llava-onevision-qwen2-7b-ov-hf": "LLaVA-OneVision-7B"}
_RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TASKS = {"mmstar": dict(dirn=os.path.join(_RES, "entropy_vqa"), pat="*_mmstar.jsonl", keeps=(16, 48, 128), W=8),
         "caption": dict(dirn=os.path.join(_RES, "caption_entropy"), pat="*_cocotest.jsonl", keeps=(2, 4, 8), W=2)}
rng = np.random.RandomState(0)


def wmean(seq):
    a = np.array(seq, dtype=float)
    ok = np.isfinite(a)
    return a[ok].mean() if ok.sum() >= 2 else np.nan


def boot_ci(v, n=2000):
    v = np.asarray(v, dtype=float)
    if len(v) < 5:
        return (np.nan, np.nan)
    d = [v[rng.randint(0, len(v), len(v))].mean() for _ in range(n)]
    return tuple(np.percentile(d, [2.5, 97.5]))


summary = {}
for task, cfg in TASKS.items():
    summary[task] = {"per_model": {}, "pooled": {}, "reference_entropy": None}
    base_all, pooled = [], {T: [] for T in cfg["keeps"]}
    nonfinite = tot = 0
    for f in sorted(glob.glob(os.path.join(cfg["dirn"], cfg["pat"]))):
        raw = os.path.basename(f).split("_")[0] if False else None
        mid = os.path.basename(f)
        for k in NAME:
            if mid.startswith(k):
                mid = NAME[k]
                break
        dd = {T: [] for T in cfg["keeps"]}
        for line in open(f):
            r = json.loads(line)
            if "error" in r:
                continue
            be = r.get("base", {}).get("ent", [])
            e = np.array(be, dtype=float)
            nonfinite += int((~np.isfinite(e)).sum()); tot += len(e)
            base_all += e[np.isfinite(e)].tolist()
            for T in cfg["keeps"]:
                ce = r.get(f"keep{T}", {}).get("ent", [])
                W = cfg["W"]
                if len(ce) < T + W or len(be) < T + W:
                    continue
                jc = wmean(ce[T:T + W]) - wmean(ce[T - W:T])
                jb = wmean(be[T:T + W]) - wmean(be[T - W:T])
                if np.isfinite(jc) and np.isfinite(jb):
                    dd[T].append(jc - jb)
        summary[task]["per_model"][mid] = {
            str(T): dict(mean=float(np.mean(v)) if v else None, n=len(v),
                         ci=[float(x) for x in boot_ci(v)] if len(v) >= 5 else [None, None])
            for T, v in dd.items()}
        for T in cfg["keeps"]:
            pooled[T] += dd[T]
    ref = float(np.mean(base_all))
    summary[task]["reference_entropy"] = ref
    summary[task]["nonfinite_pct"] = 100 * nonfinite / max(tot, 1)
    for T in cfg["keeps"]:
        v = pooled[T]
        lo, hi = boot_ci(v)
        summary[task]["pooled"][str(T)] = dict(mean=float(np.mean(v)), n=len(v),
                                               ci=[float(lo), float(hi)],
                                               pct_of_step=100 * float(np.mean(v)) / ref)
json.dump(summary, open(OUT, "w"), indent=2)
for task in TASKS:
    s = summary[task]
    print(f"\n{task}: reference {s['reference_entropy']:.2f} nats, "
          f"non-finite {s['nonfinite_pct']:.2f}%")
    for T, d in s["pooled"].items():
        print(f"   T={T:>3}: {d['mean']:+.4f} nats [{d['ci'][0]:+.4f},{d['ci'][1]:+.4f}] "
              f"= {d['pct_of_step']:+.1f}% of a step (n={d['n']})")
print(f"\nsaved {OUT}")
