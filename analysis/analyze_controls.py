"""Scores the path-control runs (results/path_controls) against the stored core runs (CPU only).

    checks     sighted re-generation and swap-with-own-image must reproduce the stored sighted run
    anatomy    flip rate, directionality (bootstrap CI), anchoring and net cost for gen_ko and for
               each control (vz, mv, swap, band_early/mid/late)
    selective  survival probe (answer unchanged under gen_ko) against self-consistency from
               temperature samples (SC-1, SC-3): accuracy gain at the probe's coverage and area under
               the risk-coverage curve

The paper's numbers for these tables are produced by appendix_numbers.py (section "controls"),
which uses the same definitions; gain_at() is also used by paper_numbers.py.

Usage:
    python analysis/analyze_controls.py
"""
import collections, json, os
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), "..", "results")
CONDS = ("gen_ko", "vz", "mv", "swap", "band_early", "band_mid", "band_late")
NBOOT = 2000


def load():
    d = os.path.join(BASE, "path_controls")
    models = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith("_mmstar.jsonl"):
            continue
        recs = {}
        for line in open(os.path.join(d, f)):
            r = json.loads(line)
            if "error" in r:
                continue
            recs.setdefault(r["index"], {}).update(r)
        m = f[: -len("_mmstar.jsonl")]
        for r in recs.values():
            r["_model"] = m
        models[m] = recs
    return models


def letter(r, c):
    v = r.get(c)
    return v if isinstance(v, str) or v is None else v.get("letter")


def anatomy(rs, c):
    t = collections.Counter()
    for r in rs:
        a, b, y = r["base"], letter(r, c), r["gt"]
        if a is None or b is None:
            continue
        t["nc" if a == y else "nw"] += 1
        if b != a:
            t["brk" if a == y else ("fix" if b == y else "lat")] += 1
    fl = t["brk"] + t["fix"] + t["lat"]
    n = t["nc"] + t["nw"]
    return dict(n=n, flip=fl / max(n, 1), dir=(t["brk"] - t["fix"]) / max(fl, 1),
                cost_pp=100 * (t["brk"] - t["fix"]) / max(n, 1),
                anchor=((t["fix"] + t["lat"]) / max(t["nw"], 1)) / max(t["brk"] / max(t["nc"], 1), 1e-9))


def dir_ci(rs, c, rng):
    idx = np.arange(len(rs))
    v = [anatomy([rs[i] for i in rng.choice(idx, len(idx))], c)["dir"] for _ in range(NBOOT)]
    return np.percentile(v, [2.5, 97.5])


def gain_at(scores, correct, cov):
    """Accuracy gain over keeping everything when retaining the top `cov` fraction by score
    (ties broken uniformly at random, in expectation)."""
    scores, correct = np.asarray(scores, float), np.asarray(correct, float)
    order = np.argsort(-scores, kind="stable")
    k = cov * len(scores)
    acc_all = correct.mean()
    # expected accuracy of the retained set with random tie-breaking at the threshold score
    thr = scores[order][min(int(np.ceil(k)) - 1, len(scores) - 1)]
    above = scores > thr
    at = scores == thr
    need = k - above.sum()
    kept_correct = correct[above].sum() + need * correct[at].mean()
    return 100 * (kept_correct / k - acc_all)


def aurc(scores, correct):
    covs = np.linspace(0.05, 1.0, 96)
    return float(np.mean([gain_at(scores, correct, c) for c in covs]))


def main():
    rng = np.random.RandomState(0)
    models = load()
    out = {"per_model": {}, "pooled": {}}
    allrs = []
    for m, recs in models.items():
        rs = list(recs.values())
        allrs += rs
        chk = [r["base_check"] for r in rs if "base_check" in r]
        sws = [r["swap_self"] for r in rs if "swap_self" in r and r["swap_self"].get("letter")]
        line = (f"{m:32s} base reproduced {sum(c['letter'] == r['base'] for c, r in zip(chk, [r for r in rs if 'base_check' in r]))}/{len(chk)} "
                f"(text {sum(c['text_match'] for c in chk)}/{len(chk)}); swap-self text match "
                f"{sum(s.get('text_match', False) for s in sws)}/{len(sws)}")
        print(line)
        res = {}
        for c in CONDS:
            sub = [r for r in rs if c in r or c == "gen_ko"]
            if c != "gen_ko" and not any(c in r for r in rs):
                continue
            a = anatomy(sub, c)
            res[c] = a
            print(f"   {c:10s} n={a['n']:4d} flip={100*a['flip']:3.0f}% dir={a['dir']:+.3f} cost={a['cost_pp']:+5.1f}pp anchor=x{a['anchor']:.1f}")
        skipped = sum(1 for r in rs if isinstance(r.get("swap"), dict) and r["swap"].get("skipped"))
        if skipped:
            print(f"   swap skipped (token layout differed): {skipped}")
        out["per_model"][m] = res
    print("\nPOOLED")
    for c in CONDS:
        sub = [r for r in allrs if c in r] if c != "gen_ko" else [r for r in allrs if "vz" in r or "band_early" in r]
        if not sub:
            continue
        a = anatomy(sub, c)
        lo, hi = dir_ci(sub, c, rng)
        out["pooled"][c] = dict(**a, dir_ci=[float(lo), float(hi)])
        print(f"   {c:10s} n={a['n']:5d} flip={100*a['flip']:3.0f}% dir={a['dir']:+.3f} [{lo:+.3f},{hi:+.3f}] "
              f"cost={a['cost_pp']:+5.2f}pp anchor=x{a['anchor']:.1f}")

    # ---------------- selective prediction ----------------
    S = [r for r in allrs if all(f"sample{j}" in r for j in (1, 2, 3)) and r.get("gen_ko")]
    if S:
        print(f"\nSELECTIVE PREDICTION on {len(S)} samples with three temperature samples")
        sel = {}
        for m in models:
            rs = [r for r in S if r["_model"] == m]
            if not rs:
                continue
            corr = [r["base"] == r["gt"] for r in rs]
            surv = [float(r["gen_ko"] == r["base"]) for r in rs]
            sc1 = [float(letter(r, "sample1") == r["base"]) for r in rs]
            sc3 = [sum(letter(r, f"sample{j}") == r["base"] for j in (1, 2, 3)) for r in rs]
            both = [s + c for s, c in zip(surv, sc1)]
            cov = float(np.mean(surv))
            row = {k: dict(gain=gain_at(v, corr, cov), aurc=aurc(v, corr)) for k, v in
                   (("survival", surv), ("sc1", sc1), ("sc3", sc3), ("survival+sc1", both))}
            sel[m] = dict(coverage=cov, **row)
            print(f"  {m:32s} cov={100*cov:3.0f}%  gain@cov: surv={row['survival']['gain']:+5.1f} "
                  f"SC-1={row['sc1']['gain']:+5.1f} SC-3={row['sc3']['gain']:+5.1f} surv+SC-1={row['survival+sc1']['gain']:+5.1f}"
                  f"  | AURC-gain: {row['survival']['aurc']:+.1f} / {row['sc1']['aurc']:+.1f} / {row['sc3']['aurc']:+.1f} / {row['survival+sc1']['aurc']:+.1f}")
        out["selective"] = sel
    os.makedirs(os.path.join(BASE, "numbers"), exist_ok=True)
    json.dump(out, open(os.path.join(BASE, "numbers", "path_controls.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
