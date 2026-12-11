"""Every core-run-derived number quoted in the paper text, recomputed from the per-item records.

CPU only; runs on the full outputs or on the compact results shipped in results/. Blocks:
    core8        Table 1 conventions (8 models x 3 benchmarks), McNemar tests, correlations
    anatomy      flip anatomy (6 aligned models; bootstrap + stratified permutation, seed 0)
    fig3a        per-model directionality CIs (Figure 2)
    landing_pm   per-model landing rate against its own null
    randtext     random-text control joined to the core runs
    delayed      delayed blinding and the risk-coverage operating points
    survival     survival probe (accuracy of answers that survive generation-blinding)
    msp          survival probe versus final-layer confidence at matched coverage
    text         confabulation and divergence (text-derived features, src/text_features.py)
    transition   answer-transition matrices with a chi-square goodness-of-fit test
    boundary     relative damage in question answering (Figure 4, left side)
    categories   pooled MMStar categories
    large        InternVL3-14B / Qwen2.5-VL-32B flip signatures on MMStar

Output: outputs/paper_numbers.json (override with NUMBERS_JSON).

Usage:
    python analysis/paper_numbers.py
"""
import collections, json, math, os, re, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C
import flip_anatomy as FA
from analyze_controls import gain_at

RES = C.RES
CORE8 = ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "idefics2_8b", "onevision", "gemma3_4b", "gemma3_12b"]
A6 = CORE8[:6]
NAME = {"qwen25_3b": "Qwen2.5-VL-3B", "qwen25_7b": "Qwen2.5-VL-7B", "internvl2b": "InternVL3-2B",
        "internvl8b": "InternVL3-8B", "idefics2_8b": "Idefics2-8B", "onevision": "LLaVA-OneVision-7B",
        "gemma3_4b": "Gemma3-4B", "gemma3_12b": "Gemma3-12B"}
HFN = {"qwen25_3b": "Qwen2.5-VL-3B-Instruct", "qwen25_7b": "Qwen2.5-VL-7B-Instruct",
       "internvl2b": "InternVL3-2B-hf", "internvl8b": "InternVL3-8B-hf",
       "idefics2_8b": "idefics2-8b", "onevision": "llava-onevision-qwen2-7b-ov-hf"}
DS = ("mmstar", "mathvista", "mmmu")
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import text_features as TF                    # text-derived features (src/text_features.py)


def mcnemar(pairs):
    b01 = sum(1 for c, ba in pairs if ba and not c)
    b10 = sum(1 for c, ba in pairs if c and not ba)
    if b01 + b10 == 0:
        return 1.0
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return math.erfc(math.sqrt(chi / 2))


def compute(mode):
    V = {}
    rec = {(cm, ds): C.core_records(cm, ds, mode) for cm in CORE8 for ds in DS}

    # ------------------------------------------------------------------ core8 (Table 1 conventions)
    cells = {}
    for (cm, ds), R in rec.items():
        rs = [(r["gt"], r["base"].get("letter"), r["gen_ko"].get("letter"), r["prompt_ko"].get("letter"))
              for r in R if r["base"].get("letter") is not None and r["gt"] is not None]
        b = np.mean([gt == bb for gt, bb, g, p in rs])
        ga = np.mean([gt == g for gt, bb, g, p in rs if g is not None])
        pa = np.mean([gt == p for gt, bb, g, p in rs if p is not None])
        pg = mcnemar([(gt == g, gt == bb) for gt, bb, g, p in rs if g is not None])
        pp = mcnemar([(gt == p, gt == bb) for gt, bb, g, p in rs if p is not None])
        # fixed population: every attempted item, unparseable = incorrect
        n_all = len(R)
        bP = sum(r["base"].get("letter") == r["gt"] for r in R) / n_all
        gP = sum(r["gen_ko"].get("letter") == r["gt"] for r in R) / n_all
        pP = sum(r["prompt_ko"].get("letter") == r["gt"] for r in R) / n_all
        cells[(cm, ds)] = dict(n=len(rs), b=100 * b, dgen=100 * (ga - b), dprm=100 * (pa - b), p_gen=pg, p_prm=pp,
                               dgenP=100 * (gP - bP), dprmP=100 * (pP - bP))
    V["table1_cells"] = {f"{cm}/{ds}": c for (cm, ds), c in cells.items()}
    N = sum(c["n"] for c in cells.values())
    B = sum(c["b"] * c["n"] for c in cells.values()) / N
    G = sum((c["b"] + c["dgen"]) * c["n"] for c in cells.values()) / N
    P = sum((c["b"] + c["dprm"]) * c["n"] for c in cells.values()) / N
    V.update(n_interventions=N, pooled_base=B, pooled_gen=G, pooled_prompt=P, pooled_prompt_drop=B - P,
             pooled_gen_cost=B - G)
    mx = max(cells, key=lambda k: -cells[k]["dprm"])
    mn = min(cells, key=lambda k: -cells[k]["dprm"])
    V["max_prompt_drop"] = (f"{mx[0]}/{mx[1]}", -cells[mx]["dprm"])
    V["min_prompt_drop"] = (f"{mn[0]}/{mn[1]}", -cells[mn]["dprm"])
    V["prompt_sig01"] = sum(c["p_prm"] < 0.01 for c in cells.values())
    V["prompt_nonsig01"] = [f"{k[0]}/{k[1]}" for k, c in cells.items() if c["p_prm"] >= 0.01]
    V["p_prompt_gemma3_4b_mmmu"] = cells[("gemma3_4b", "mmmu")]["p_prm"]
    for ds in DS:
        ks = [k for k in cells if k[1] == ds]
        V[f"gen_sig05_{ds}"] = [k[0] for k in ks if cells[k]["p_gen"] < 0.05]
        V[f"gen_better_{ds}"] = [k[0] for k in ks if cells[k]["dgen"] > 0]
        V[f"n_range_{ds}"] = (min(cells[k]["n"] for k in ks), max(cells[k]["n"] for k in ks))
        n = sum(cells[k]["n"] for k in ks)
        V[f"pooled_dgen_{ds}"] = sum(cells[k]["dgen"] * cells[k]["n"] for k in ks) / n
    for a in (4e-4, 2e-3):
        V[f"bonf_{a:g}"] = sum(c["p_prm"] < a for c in cells.values())
        V[f"bonf_{a:g}_exceptions"] = [f"{k[0]}/{k[1]}" for k, c in cells.items() if c["p_prm"] >= a]
    K = list(cells)
    x = [-cells[k]["dgen"] for k in K]; y = [-cells[k]["dprm"] for k in K]
    V["corr_table1"] = stats.pearsonr(x, y)
    V["corr_table1_spearman"] = stats.spearmanr(x, y)
    xP = [-cells[k]["dgenP"] for k in K]; yP = [-cells[k]["dprmP"] for k in K]
    V["corr_population"] = stats.pearsonr(xP, yP)

    # ------------------------------------------------------------------ anatomy (flip_anatomy.py)
    rows = []
    for cm in A6:
        for ds in DS:
            for r in rec[(cm, ds)]:
                b = r["base"].get("letter")
                if b is None or r["gt"] is None:
                    continue
                row = dict(m=cm, ds=ds, gt=r["gt"], base=b)
                for c in FA.CONDS:
                    row[c] = r[c].get("letter")
                rows.append(row)
    rng = np.random.RandomState(0)
    an = {}
    for cond in FA.CONDS:
        st = FA.stats_for(rows, cond)
        (dlo, dhi), (rlo, rhi) = FA.bootstrap(rows, cond, rng)
        an[cond] = dict(st, dir_ci=(dlo, dhi), ratio=st["p_flip_wrong"] / max(st["p_flip_corr"], 1e-9))
    for cond in FA.CONDS:
        an[cond]["landing"] = FA.landing_perm(rows, cond, rng)
    for cond in FA.CONDS:
        a = an[cond]
        null_fix = a["landing"]["null"] * (a["fix"] + a["lat"])
        a["d_null"] = (a["brk"] - null_fix) / a["flips"]
        a["null_split"] = (100 * a["brk"] / (a["brk"] + null_fix), 100 * null_fix / (a["brk"] + null_fix))
        a["split"] = (100 * a["brk"] / (a["brk"] + a["fix"]), 100 * a["fix"] / (a["brk"] + a["fix"]))
        a["dir_over_null"] = a["dir"] / a["d_null"]
    V["anatomy"] = an
    V["anatomy_n"] = len(rows)
    pm = {}
    for cm in A6:
        sub = [r for r in rows if r["m"] == cm]
        pm[cm] = {c: FA.stats_for(sub, c) for c in FA.CONDS}
        for c in FA.CONDS:
            s = pm[cm][c]
            s["ratio"] = s["p_flip_wrong"] / max(s["p_flip_corr"], 1e-9)
    V["per_model"] = pm

    # ------------------------------------------------------------------ fig3a multinomial CIs
    rng3 = np.random.RandomState(0)
    fr = [dict(m=r["m"], ds=r["ds"], gt=r["gt"], base=r["base"], gen=r["gen_ko"], prm=r["prompt_ko"]) for r in rows]

    def counts(sub, cond):
        c = collections.Counter()
        for r in sub:
            x_ = r[cond]
            if x_ is None:
                continue
            bc = r["base"] == r["gt"]
            c["nc" if bc else "nw"] += 1
            if x_ != r["base"]:
                c["break" if bc else ("fix" if x_ == r["gt"] else "lat")] += 1
        return c

    def dir_ci(c):
        n = c["break"] + c["fix"] + c["lat"]
        p = np.array([c["break"], c["fix"], c["lat"]]) / max(n, 1)
        draws = rng3.multinomial(n, p, size=2000).astype(float)
        d = (draws[:, 0] - draws[:, 1]) / max(n, 1)
        return (c["break"] - c["fix"]) / max(n, 1), tuple(np.percentile(d, [2.5, 97.5]))

    f3 = {}
    for cm in A6 + ["ALL"]:
        sub = fr if cm == "ALL" else [r for r in fr if r["m"] == cm]
        f3[cm] = {cond: dir_ci(counts(sub, cond)) for cond in ("gen", "prm")}
    V["fig3a"] = f3
    V["fig3a_overlap_models"] = [cm for cm in A6 if f3[cm]["gen"][1][1] >= f3[cm]["prm"][1][0]]

    # ------------------------------------------------------------------ landing per model (fig10)
    rngL = np.random.RandomState(0)
    lpm = {}
    for cm in A6:
        strata = collections.defaultdict(list)
        for ds in DS:
            for r in rec[(cm, ds)]:
                b, g = r["base"].get("letter"), r["gen_ko"].get("letter")
                if b is None or g is None or g == b or b == r["gt"]:
                    continue
                strata[(ds, b)].append((g, r["gt"]))
        obs = sum(1 for ev in strata.values() for l, gt in ev if l == gt)
        n = max(sum(len(ev) for ev in strata.values()), 1)
        null = np.zeros(2000)
        for ev in strata.values():
            gts = [gt for _, gt in ev]
            for i in range(2000):
                rngL.shuffle(gts)
                null[i] += sum(1 for (l, _), gt in zip(ev, gts) if l == gt)
        lpm[cm] = dict(n=n, obs=100 * obs / n, null=100 * null.mean() / n, excess=100 * obs / n - 100 * null.mean() / n)
    V["landing_per_model"] = lpm

    # ------------------------------------------------------------------ random-text control
    rt = {}
    acc = dict(gf=0.0, gd=0.0, rf=0.0, rd=0.0, n=0)
    paired = []
    for cm in A6:
        store = {r["index"]: r for r in rec[(cm, "mmstar")]}
        gs = collections.Counter(); rr = collections.Counter()
        for line in open(os.path.join(RES, "randtext_ctrl", f"{HFN[cm]}_mmstar.jsonl")):
            r = json.loads(line)
            if "error" in r or "rand@0.25" not in r:
                continue
            st = store.get(r["index"])
            if st is None or st["base"].get("letter") is None:
                continue
            b, g, gt = st["base"].get("letter"), st["gen_ko"].get("letter"), st["gt"]
            x_ = r["rand@0.25"]["letter"]
            if g is not None:
                gs["n"] += 1
                if g != b:
                    gs["flip"] += 1
                    gs["brk" if (b == gt and g != gt) else ("fix" if (b != gt and g == gt) else "lat")] += 1
            rr["n"] += 1
            if x_ != b:
                rr["flip"] += 1
                rr["brk" if (b == gt and x_ != gt) else ("fix" if (b != gt and x_ == gt) else "lat")] += 1
            if g is not None and x_ is not None:
                paired.append((cm, b, gt, g, x_))
        gd = (gs["brk"] - gs["fix"]) / max(gs["flip"], 1); rd = (rr["brk"] - rr["fix"]) / max(rr["flip"], 1)
        rt[cm] = dict(img_flip=100 * gs["flip"] / gs["n"], img_dir=gd, rnd_flip=100 * rr["flip"] / rr["n"], rnd_dir=rd, n=rr["n"])
        acc["gf"] += gs["flip"] / gs["n"] * rr["n"]; acc["gd"] += gd * rr["n"]
        acc["rf"] += rr["flip"] / rr["n"] * rr["n"]; acc["rd"] += rd * rr["n"]; acc["n"] += rr["n"]
    V["randtext"] = rt
    V["randtext_pooled"] = dict(img_flip=100 * acc["gf"] / acc["n"], img_dir=acc["gd"] / acc["n"],
                                rnd_flip=100 * acc["rf"] / acc["n"], rnd_dir=acc["rd"] / acc["n"])
    V["randtext_rnd_ge_img_2dp"] = [cm for cm in A6 if round(rt[cm]["rnd_dir"], 2) >= round(rt[cm]["img_dir"], 2)]
    # null-normalized directionality on the paired samples (reconstruction: chance = 1/3 of wrong-answer flips)
    for k, idx in (("img", 3), ("rnd", 4)):
        c = collections.Counter()
        for cm, b, gt, g, x_ in paired:
            v = (g, x_)[idx - 3]
            if v != b:
                c["flip"] += 1
                c["brk" if b == gt else ("fix" if v == gt else "lat")] += 1
        d = (c["brk"] - c["fix"]) / c["flip"]; dn = (c["brk"] - (c["fix"] + c["lat"]) / 3) / c["flip"]
        V[f"randtext_null_ratio_{k}"] = d / dn

    # ------------------------------------------------------------------ delayed blinding (fig7) + risk-coverage
    KEEPS = [16, 48, 128]
    per_T = {m: {T: [] for T in [0] + KEEPS} for m in A6 + ["ALL"]}
    flip_T = {T: [0, 0] for T in [0] + KEEPS}
    rc_rows = {}
    for cm in A6:
        ST = {r["index"]: (r["gt"], r["base"].get("letter"), r["gen_ko"].get("letter")) for r in rec[(cm, "mmstar")]}
        rc_rows[cm] = []
        for line in open(os.path.join(RES, "delayed_blind", f"{HFN[cm]}_mmstar.jsonl")):
            r = json.loads(line)
            if "error" in r or r.get("base") is None:
                continue
            if r["index"] not in ST or ST[r["index"]][1] is None:
                continue
            r["gt"], r["base"], r["gen_ko_stored"] = ST[r["index"]]
            rc_rows[cm].append(r)
            gt, b = r["gt"], r["base"]
            g0 = r.get("gen_ko_stored")
            if g0 is not None:
                per_T[cm][0].append((b == gt, g0 == gt)); per_T["ALL"][0].append((b == gt, g0 == gt))
                flip_T[0][0] += 1; flip_T[0][1] += int(g0 != b)
            for T in KEEPS:
                k = r.get(f"keep{T}")
                if k and k.get("letter") is not None:
                    per_T[cm][T].append((b == gt, k["letter"] == gt)); per_T["ALL"][T].append((b == gt, k["letter"] == gt))
                    flip_T[T][0] += 1; flip_T[T][1] += int(k["letter"] != b)
    rngD = np.random.RandomState(0)
    dl = {}
    for T in [0] + KEEPS:
        arr = np.array(per_T["ALL"][T], dtype=float)
        cost = 100 * (arr[:, 0].mean() - arr[:, 1].mean())
        bs = [100 * (s[:, 0].mean() - s[:, 1].mean()) for s in (arr[rngD.randint(0, len(arr), len(arr))] for _ in range(1000))]
        dl[T] = dict(cost=cost, ci=(np.percentile(bs, 2.5), np.percentile(bs, 97.5)), flip=100 * flip_T[T][1] / flip_T[T][0])
    V["delayed"] = dl
    V["delayed_per_model"] = {cm: [100 * (np.mean([a for a, _ in per_T[cm][T]]) - np.mean([c for _, c in per_T[cm][T]]))
                                   for T in [0] + KEEPS] for cm in A6}
    ONS = [("gen_ko_stored", 0), ("keep16", 16), ("keep48", 48), ("keep128", 128)]
    letter = lambda v: v if isinstance(v, str) else (v.get("letter") if isinstance(v, dict) else None)
    pool = {t: [] for _, t in ONS}; pool_base = []; gains = []
    for cm in A6:
        R = [r for r in rc_rows[cm] if r.get("base") and r.get("gt")]
        base = np.mean([r["base"] == r["gt"] for r in R]); pool_base += [r["base"] == r["gt"] for r in R]
        for key, t in ONS:
            keep = [r for r in R if letter(r.get(key)) == r["base"]]
            gains.append(100 * (np.mean([r["base"] == r["gt"] for r in keep]) - base))
            pool[t] += [r["base"] == r["gt"] for r in keep]
    pb = np.mean(pool_base)
    V["riskcov"] = {t: dict(cov=100 * len(pool[t]) / len(pool_base), gain=100 * (np.mean(pool[t]) - pb)) for _, t in ONS}
    V["riskcov_gain_range"] = (min(gains), max(gains), sum(g > 0 for g in gains), len(gains))

    # ------------------------------------------------------------------ survival probe (fig6b) + text corpus
    rows6 = []
    for cm in A6:
        for ds in DS:
            for r in rec[(cm, ds)]:
                b = r["base"].get("letter")
                if b is None or r["gt"] is None:
                    continue
                rows6.append(dict(m=cm, ds=ds, gt=r["gt"], base=b, gen=r["gen_ko"].get("letter"),
                                  prm=r["prompt_ko"].get("letter"), tf=TF.of_record(r)))
    sv = {}
    for cm in A6 + ["ALL"]:
        sub = [r for r in rows6 if (cm == "ALL" or r["m"] == cm) and r["gen"] is not None]
        keep = [r for r in sub if r["gen"] == r["base"]]
        a0 = 100 * np.mean([r["base"] == r["gt"] for r in sub]); a1 = 100 * np.mean([r["base"] == r["gt"] for r in keep])
        sv[cm] = dict(a0=a0, a1=a1, gain=a1 - a0, cov=100 * len(keep) / len(sub))
    V["survival"] = sv
    # confabulation: visual words after the divergence point (both suffixes >= 8 words), and
    # statements of missing image access; features from src/text_features.py
    suf = []
    for r in rows6:
        f = r["tf"]
        if not f["has_b"] or not f["has_g"]:
            continue
        if f["suf8"]:
            suf.append((f["vis_b"], f["vis_g"]))
    V["confab"] = dict(vis_sighted=100 * np.mean([s[0] for s in suf]), vis_gen=100 * np.mean([s[1] for s in suf]),
                       ack_gen=100 * np.mean([r["tf"]["ack_g"] for r in rows6 if r["tf"]["has_g"]]),
                       ack_prm=100 * np.mean([r["tf"]["ack_p"] for r in rows6 if r["tf"]["has_p"]]),
                       n_rows=len(rows6))
    buckets = ["1-4", "5-16", "17-64", "65+"]
    cnt = {b: [0, 0] for b in buckets}
    for r in rows6:
        f = r["tf"]
        if r["gen"] is None or not f["has_b"] or not f["has_g"] or f["same_bg"]:
            continue
        d = f["div"]                       # word index where the blinded chain diverges
        b = "1-4" if d < 5 else "5-16" if d < 17 else "17-64" if d < 65 else "65+"
        cnt[b][1] += 1; cnt[b][0] += int(r["gen"] != r["base"])
    tot = sum(v[1] for v in cnt.values())
    V["divergence"] = dict(diverged=100 * tot / len(rows6), share={b: 100 * cnt[b][1] / tot for b in buckets},
                           flip={b: 100 * cnt[b][0] / max(cnt[b][1], 1) for b in buckets})

    # ------------------------------------------------------------------ survival vs final-layer confidence
    msp = {}
    for cm in A6:
        R_ = []
        for ds in ("mmstar", "mathvista"):
            core = {r["index"]: r for r in rec[(cm, ds)]}
            for line in open(os.path.join(RES, "cot_logitlens", f"{HFN[cm]}_{ds}_per_sample.jsonl")):
                q = json.loads(line); r = core.get(q["index"])
                if r is None or not q.get("lens"):
                    continue
                b, g = r["base"].get("letter"), r["gen_ko"].get("letter")
                if b is None or g is None:
                    continue
                last = str(max(int(k) for k in q["lens"]))
                R_.append((b == r["gt"], float(g == b), q["lens"][last]["lp_committed"]))
        corr = [c for c, _, _ in R_]; s = [x_ for _, x_, _ in R_]; cf = [x_ for _, _, x_ in R_]
        cov = float(np.mean(s))
        msp[cm] = dict(n=len(R_), cov=100 * cov, surv=gain_at(s, corr, cov), conf=gain_at(cf, corr, cov))
    V["msp"] = msp
    V["msp_mean"] = (np.mean([m["surv"] for m in msp.values()]), np.mean([m["conf"] for m in msp.values()]))
    V["msp_n_total"] = sum(m["n"] for m in msp.values())

    # ------------------------------------------------------------------ transition matrices (MMStar, 6 models)
    L = "ABCD"
    tr = {}
    for cond in ("gen_ko", "prompt_ko"):
        M = np.zeros((4, 4))
        for cm in A6:
            for r in rec[(cm, "mmstar")]:
                b, x_ = r["base"].get("letter"), r[cond].get("letter")
                if isinstance(b, str) and isinstance(x_, str) and b in L and x_ in L:
                    M[L.index(b), L.index(x_)] += 1
        Rm = 100 * M / M.sum(axis=1, keepdims=True)
        off = M.copy(); np.fill_diagonal(off, 0)
        cs = off.sum(axis=0)
        chi = stats.chisquare(cs)
        tr[cond] = dict(diag=float(np.diag(Rm).mean()), dest=list(100 * cs / cs.sum()), chi2=chi.statistic, p=chi.pvalue,
                        cells=np.round(Rm).astype(int).tolist())
    V["transition"] = tr

    # ------------------------------------------------------------------ task boundary (VQA side)
    vr = {}
    for cm in A6:
        sub = [r for r in rows6 if r["m"] == cm]
        b = np.mean([r["base"] == r["gt"] for r in sub]); g = np.mean([r["gen"] == r["gt"] for r in sub if r["gen"] is not None])
        vr[cm] = 100 * (b - g) / b
    V["vqa_rel"] = vr

    # ------------------------------------------------------------------ MMStar categories (q4)
    pooled = collections.defaultdict(list)
    for cm in CORE8:
        rows_ = [r for r in rec[(cm, "mmstar")] if "base" in r]
        by = collections.defaultdict(list)
        for r in rows_:
            by[r.get("category", "?")].append(r)
        for cat, rs in by.items():
            if len(rs) >= 25:
                pooled[cat] += rs
    cats = {}
    for cat, allr in pooled.items():
        n = len(allr)
        a = {c: sum(r[c]["correct"] for r in allr) / n for c in ("base", "gen_ko", "prompt_ko")}
        b01 = sum(1 for r in allr if r["base"]["correct"] and not r["gen_ko"]["correct"])
        b10 = sum(1 for r in allr if not r["base"]["correct"] and r["gen_ko"]["correct"])
        chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
        cats[cat] = dict(n=n, gen_drop=100 * (a["base"] - a["gen_ko"]), prm_drop=100 * (a["base"] - a["prompt_ko"]), chi2=chi,
                         p=stats.chi2.sf(chi, 1))
    V["categories"] = cats
    return V


def large_signatures():
    """InternVL3-14B / Qwen2.5-VL-32B (MMStar): accuracy, flip signatures under both blindings."""
    out = {}
    for tag, name in (("internvl14b", "InternVL3-14B"), ("qwen25_32b", "Qwen2.5-VL-32B")):
        R = [json.loads(l) for l in open(os.path.join(RES, f"core_{tag}_mmstar", "freerun.jsonl"))]
        n_rows, n_err = len(R), sum("error" in r for r in R)
        R = [r for r in R if "error" not in r and r["base"].get("letter")]
        o = dict(n_rows=n_rows, n_error=n_err, n_base=len(R))
        for cond in ("gen_ko", "prompt_ko"):
            t = collections.Counter()
            for r in R:
                a, b, y = r["base"]["letter"], r[cond].get("letter"), r["gt"]
                if b is None:
                    continue
                t["nc" if a == y else "nw"] += 1
                if b != a:
                    t["brk" if a == y else ("fix" if b == y else "lat")] += 1
            n = t["nc"] + t["nw"]; fl = t["brk"] + t["fix"] + t["lat"]; dec = t["brk"] + t["fix"]
            pfc = t["brk"] / t["nc"]; pfw = (t["fix"] + t["lat"]) / t["nw"]
            o[cond] = dict(n=n, flips=fl, flip_rate=100 * fl / n, brk=t["brk"], fix=t["fix"], lat=t["lat"],
                           split=(100 * t["brk"] / dec, 100 * t["fix"] / dec), dir=(t["brk"] - t["fix"]) / fl,
                           p_flip_corr=100 * pfc, p_flip_wrong=100 * pfw, anchoring=pfw / pfc,
                           n_correct=t["nc"], n_wrong=t["nw"])
        out[name] = o
    return out


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if hasattr(o, "statistic") and hasattr(o, "pvalue"):
        return {"r": float(o.statistic), "p": float(o.pvalue)}
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


if __name__ == "__main__":
    out = {"numbers": compute("default")}
    out["large"] = large_signatures()
    os.makedirs(C.OUT, exist_ok=True)
    path = os.environ.get("NUMBERS_JSON", os.path.join(C.OUT, "paper_numbers.json"))
    json.dump(jsonable(out), open(path, "w"), indent=1, default=float)
    print("wrote", path)
