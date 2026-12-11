"""Flip anatomy of the two knockouts (CPU only), from the stored core runs of the six aligned models.

For each condition: flip rate, directionality (break - fix) / flips with a bootstrap CI,
anchoring (P(flip | sighted answer correct) against P(flip | wrong)) and the landing rate of
flipped wrong answers on the correct option against a permutation null that shuffles the ground
truth within model x dataset x sighted-letter strata.

Paper: Table 2 and the anatomy numbers in the text (paper_numbers.py imports these helpers).

Usage:
    python analysis/flip_anatomy.py
"""
import json, os, sys, collections
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), "..", "results")
CORE = {"qwen25_3b": "Qwen2.5-VL-3B", "qwen25_7b": "Qwen2.5-VL-7B",
        "internvl2b": "InternVL3-2B", "internvl8b": "InternVL3-8B",
        "idefics2_8b": "Idefics2-8B", "onevision": "OneVision-7B"}
DATASETS = ("mmstar", "mathvista", "mmmu")
CONDS = ("gen_ko", "prompt_ko")
NBOOT, NPERM = 1000, 1000


def load():
    rows = []
    for cm in CORE:
        for ds in DATASETS:
            f = os.path.join(BASE, f"core_{cm}_{ds}", "freerun.jsonl")
            if not os.path.exists(f):
                continue
            for line in open(f):
                r = json.loads(line)
                b = r["base"].get("letter")
                if b is None or r["gt"] is None:
                    continue
                row = dict(m=cm, ds=ds, gt=r["gt"], base=b)
                for c in CONDS:
                    row[c] = r[c].get("letter")
                rows.append(row)
    return rows


def stats_for(rows, cond):
    """flip counts + conditional flip rates for one condition (None letters excluded)."""
    t = collections.Counter()
    for r in rows:
        c = r[cond]
        if c is None:
            continue
        bc = r["base"] == r["gt"]
        t["n_corr" if bc else "n_wrong"] += 1
        if c != r["base"]:
            if bc:
                t["break"] += 1
            elif c == r["gt"]:
                t["fix"] += 1
            else:
                t["lateral"] += 1
    flips = t["break"] + t["fix"] + t["lateral"]
    n = t["n_corr"] + t["n_wrong"]
    return dict(flips=flips, flip_pct=100 * flips / max(n, 1),
                brk=t["break"], fix=t["fix"], lat=t["lateral"],
                dir=(t["break"] - t["fix"]) / max(flips, 1),
                p_flip_corr=(t["break"]) / max(t["n_corr"], 1),
                p_flip_wrong=(t["fix"] + t["lateral"]) / max(t["n_wrong"], 1),
                net_pp=100 * (t["fix"] - t["break"]) / max(n, 1))


def bootstrap(rows, cond, rng):
    dirs, ratios = [], []
    idx = np.arange(len(rows))
    for _ in range(NBOOT):
        s = [rows[i] for i in rng.choice(idx, len(idx))]
        st = stats_for(s, cond)
        dirs.append(st["dir"])
        ratios.append(st["p_flip_wrong"] / max(st["p_flip_corr"], 1e-9))
    return (np.percentile(dirs, [2.5, 97.5]), np.percentile(ratios, [2.5, 97.5]))


def landing_perm(rows, cond, rng):
    """Among wrong-base flips: P(land==gt) observed vs permutation null.
    Shuffle gt among events within (model, ds, base-letter) strata -> preserves both the landing-letter
    marginal and the base-letter constraint, so any excess is real gt-alignment, not letter priors."""
    strata = collections.defaultdict(list)   # (m,ds,base) -> [(land, gt)]
    for r in rows:
        c = r[cond]
        if c is None or c == r["base"] or r["base"] == r["gt"]:
            continue
        strata[(r["m"], r["ds"], r["base"])].append((c, r["gt"]))
    obs_hit = sum(1 for ev in strata.values() for l, g in ev if l == g)
    n = sum(len(ev) for ev in strata.values())
    null = []
    for _ in range(NPERM):
        h = 0
        for ev in strata.values():
            gts = [g for _, g in ev]
            rng.shuffle(gts)
            h += sum(1 for (l, _), g in zip(ev, gts) if l == g)
        null.append(h)
    null = np.array(null)
    p = float(np.mean(null >= obs_hit))
    return dict(n=n, obs=obs_hit / max(n, 1), null=float(null.mean()) / max(n, 1),
                p=p if p > 0 else 1.0 / NPERM)


def main():
    rng = np.random.RandomState(0)
    rows = load()
    print(f"loaded {len(rows)} samples ({len(CORE)} models x {len(DATASETS)} datasets)")
    out = {"n": len(rows), "models": list(CORE.values()), "pooled": {}, "per_model": {}, "per_dataset": {}}

    print("\n=== POOLED (claims 1+2) ===")
    for cond in CONDS:
        st = stats_for(rows, cond)
        (dlo, dhi), (rlo, rhi) = bootstrap(rows, cond, rng)
        ratio = st["p_flip_wrong"] / max(st["p_flip_corr"], 1e-9)
        print(f"{cond:10s} flips={st['flips']} ({st['flip_pct']:.0f}%)  break:fix={st['brk']}:{st['fix']}"
              f"  dir={st['dir']:+.3f} [{dlo:+.3f},{dhi:+.3f}]"
              f"  P(flip|corr)={100*st['p_flip_corr']:.1f}%  P(flip|wrong)={100*st['p_flip_wrong']:.1f}%"
              f"  ratio={ratio:.2f} [{rlo:.2f},{rhi:.2f}]   net={st['net_pp']:+.2f}pp")
        out["pooled"][cond] = {**st, "dir_ci": [float(dlo), float(dhi)],
                               "stability_ratio": ratio, "ratio_ci": [float(rlo), float(rhi)]}

    print("\n=== LANDING CONTROL (claim 3): wrong-base flips landing on the correct letter ===")
    for cond in CONDS:
        lp = landing_perm(rows, cond, rng)
        print(f"{cond:10s} n={lp['n']}  observed={100*lp['obs']:.1f}%  letter-marginal null={100*lp['null']:.1f}%"
              f"  excess={100*(lp['obs']-lp['null']):+.1f}pp  perm-p={lp['p']:.3g}")
        out["pooled"][cond]["landing"] = lp

    print("\n=== PER MODEL (directionality) ===")
    for cm, name in CORE.items():
        sub = [r for r in rows if r["m"] == cm]
        line = f"  {name:14s}"
        rec = {}
        for cond in CONDS:
            st = stats_for(sub, cond)
            line += f"  {cond}: dir={st['dir']:+.2f} flips={st['flips']:4d}"
            rec[cond] = st
        print(line)
        out["per_model"][name] = rec

    print("\n=== PER DATASET (directionality) ===")
    for ds in DATASETS:
        sub = [r for r in rows if r["ds"] == ds]
        line = f"  {ds:10s}"
        rec = {}
        for cond in CONDS:
            st = stats_for(sub, cond)
            line += f"  {cond}: dir={st['dir']:+.2f} flips={st['flips']:5d}"
            rec[cond] = st
        print(line)
        out["per_dataset"][ds] = rec

    od = os.path.join(BASE, "flip_anatomy")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "summary.json"), "w"), indent=2, default=float)
    print(f"\nsaved -> {od}/summary.json")


if __name__ == "__main__":
    main()
