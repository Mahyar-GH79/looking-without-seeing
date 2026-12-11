"""Numbers behind the appendix tables and Table 3, recomputed from the per-item records (CPU only).

Writes results/numbers/appendix_numbers.json (plus a log in outputs/); the LaTeX tables are then
built from that file by make_appendix_tables.py. Sections (run all, or name some):

    factorial      A-OKVQA format test (Table 3, format-test tables)            needs full outputs
    controls       path controls, layer bands, survival probe vs self-consistency
    rothalves      option rotation, attention halves
    transplant     cross-image transplant, with and without blocking
    core           length and entropy tertiles, MMStar fine categories, family trend, larger
                   models per benchmark, lateral flips, fixed-population check
    cells          share of the image's gain kept per model and benchmark (bootstrap CIs)
    randtext       random-text survival, item overlap, KV-cache share of image tokens
    caption_onset  caption CIDEr / CHAIR_s by blinding onset                    needs full outputs

The sections marked "needs full outputs" score generated text. When the result files are the
compact ones shipped with this repository (no generated text), those sections are skipped and
their stored values in appendix_numbers.json are kept; every other section is recomputed.

Usage:
    python analysis/appendix_numbers.py              # all sections
    python analysis/appendix_numbers.py core cells   # selected sections
"""
import collections, glob, json, os, sys
import numpy as np

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.join(HERE, "..")
RES = os.path.join(PROJ, "results")
OUT = os.path.join(RES, "numbers")                       # appendix_numbers.json
LOGDIR = os.environ.get("LWS_OUTPUTS", os.path.join(PROJ, "outputs"))   # run logs
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PROJ, "src"))

HF2TAG = {"Qwen2.5-VL-3B-Instruct": "qwen25_3b", "Qwen2.5-VL-7B-Instruct": "qwen25_7b",
          "Qwen2.5-VL-32B-Instruct": "qwen25_32b", "InternVL3-2B-hf": "internvl2b",
          "InternVL3-8B-hf": "internvl8b", "InternVL3-14B-hf": "internvl14b",
          "idefics2-8b": "idefics2_8b", "llava-onevision-qwen2-7b-ov-hf": "onevision"}
DISPLAY = {"qwen25_3b": "Qwen2.5-VL-3B", "qwen25_7b": "Qwen2.5-VL-7B", "qwen25_32b": "Qwen2.5-VL-32B",
           "internvl2b": "InternVL3-2B", "internvl8b": "InternVL3-8B", "internvl14b": "InternVL3-14B",
           "idefics2_8b": "Idefics2-8B", "onevision": "LLaVA-OneVision-7B",
           "gemma3_4b": "Gemma3-4B", "gemma3_12b": "Gemma3-12B"}
CORE6 = ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "idefics2_8b", "onevision"]
DATASETS = ("mmstar", "mathvista", "mmmu")


def lines(f):
    for l in open(f):
        try:
            yield json.loads(l)
        except Exception:
            pass


def core_path(tag, ds):
    for d in (f"core_{tag}_{ds}_fix", f"core_{tag}_{ds}"):
        f = os.path.join(RES, d, "freerun.jsonl")
        if os.path.exists(f):
            return f
    return None


def core_map(tag, ds="mmstar"):
    f = core_path(tag, ds)
    return {r["index"]: r for r in lines(f) if "error" not in r} if f else {}


def L(x, c):
    """letter of a condition in a core record"""
    return (x.get(c) or {}).get("letter")


def anatomy(pairs):
    """pairs: (base_letter, cond_letter, gt). Same definition everywhere."""
    t = collections.Counter()
    for a, b, y in pairs:
        if a is None or b is None:
            continue
        t["nc" if a == y else "nw"] += 1
        if b != a:
            t["brk" if a == y else ("fix" if b == y else "lat")] += 1
    fl = t["brk"] + t["fix"] + t["lat"]
    n = t["nc"] + t["nw"]
    return dict(n=n, nc=t["nc"], nw=t["nw"], brk=t["brk"], fix=t["fix"], lat=t["lat"], flips=fl,
                flip=fl / max(n, 1), dir=(t["brk"] - t["fix"]) / max(fl, 1),
                cost_pp=100 * (t["brk"] - t["fix"]) / max(n, 1),
                anchor=((t["fix"] + t["lat"]) / max(t["nw"], 1)) / max(t["brk"] / max(t["nc"], 1), 1e-9))


LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# =============================================================================================
# 1. A-OKVQA format factorial
# =============================================================================================
def factorial():
    import analyze_format_factorial as F
    from chair import Chair
    ch = Chair()
    d = os.path.join(RES, "format_factorial")
    rows = {f[:-6]: [json.loads(l) for l in open(os.path.join(d, f))] for f in sorted(os.listdir(d))
            if f.endswith(".jsonl")}
    QA = ("mc_direct", "mc_cot", "oe_direct", "oe_cot")
    CONDS = ("base", "gen_ko", "prompt_ko")

    def qa_scores(r, arm):
        if arm.startswith("mc"):
            return [float(r[arm][c]["answer"] == r["gt_letter"]) for c in CONDS]
        return [F.vqa_acc(F.answer(r[arm][c], arm), r["direct_answers"]) for c in CONDS]

    def cap_recs(r, arm):
        return [ch.score_caption(r[arm][c]["answer"] or "", r["image_id"]) for c in CONDS]

    out = {"per_model": {}, "groups": {}}
    S = {}      # (model, arm) -> score matrix or caption records
    for m, R in rows.items():
        R = [r for r in R if "error" not in r]
        res = {"n_rows": len(R)}
        for arm in QA:
            X = np.array([qa_scores(r, arm) for r in R if arm in r])
            S[(m, arm)] = X
            b, g, p = 100 * X.mean(0)
            res[arm] = dict(n=len(X), base=b, gen=g, prompt=p, share_lost=(b - g) / (b - p), kept=1 - (b - g) / (b - p))
        for arm in ("cap_short", "cap_long"):
            recs = [cap_recs(r, arm) for r in R if arm in r]
            if not recs:
                continue
            S[(m, arm)] = recs
            rec = [100 * ch.aggregate([x[i] for x in recs])["recall"] for i in range(3)]
            chs = [100 * ch.aggregate([x[i] for x in recs])["CHAIR_s"] for i in range(3)]
            b, g, p = rec
            res[arm] = dict(n=len(recs), base=b, gen=g, prompt=p, chair_s=chs,
                            share_lost=(b - g) / (b - p), kept=1 - (b - g) / (b - p))
        out["per_model"][HF2TAG[m]] = res

    # pooled size groups, item-pooled, bootstrap CI (own seed)
    rng = np.random.RandomState(0)
    GROUPS = {"2-3B": ["Qwen2.5-VL-3B-Instruct", "InternVL3-2B-hf"],
              "7-8B": ["Qwen2.5-VL-7B-Instruct", "InternVL3-8B-hf", "llava-onevision-qwen2-7b-ov-hf", "idefics2-8b"],
              "all8": list(rows)}
    for g, ms in GROUPS.items():
        gr = {}
        for arm in QA:
            X = np.concatenate([S[(m, arm)] for m in ms])
            sh = lambda Z: 1 - (Z[:, 0].mean() - Z[:, 1].mean()) / max(Z[:, 0].mean() - Z[:, 2].mean(), 1e-9)
            bs = [sh(X[rng.randint(0, len(X), len(X))]) for _ in range(1000)]
            gr[arm] = dict(n=len(X), kept=sh(X), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                           base=100 * X[:, 0].mean())
        for arm in ("cap_short", "cap_long"):
            recs = sum((S[(m, arm)] for m in ms if (m, arm) in S), [])
            b, gg, p = [100 * ch.aggregate([x[i] for x in recs])["recall"] for i in range(3)]
            gr[arm] = dict(n=len(recs), kept=1 - (b - gg) / (b - p), base=b,
                           models=[m for m in ms if (m, arm) in S])
        # unweighted mean of per-model kept (how the caption figures are formed)
        gr["mean_of_models"] = {arm: float(np.mean([out["per_model"][HF2TAG[m]][arm]["kept"] for m in ms
                                                    if arm in out["per_model"][HF2TAG[m]]]))
                                for arm in QA + ("cap_short", "cap_long")}
        out["groups"][g] = gr
    log("== FACTORIAL (kept = 1 - (base-gen)/(base-prompt); captions on object recall)")
    for t, v in out["per_model"].items():
        log(f"  {DISPLAY[t]:20s} n={v['n_rows']} " + " ".join(
            f"{a}={100*v[a]['kept']:.0f}%" for a in QA + ("cap_short", "cap_long") if a in v))
    for g, v in out["groups"].items():
        log(f"  [{g}] " + " ".join(f"{a}={100*v[a]['kept']:.0f}%[{100*v[a].get('lo',np.nan):.0f},{100*v[a].get('hi',np.nan):.0f}]" for a in QA)
            + " " + " ".join(f"{a}={100*v[a]['kept']:.0f}%" for a in ("cap_short", "cap_long"))
            + " | mean of models: " + " ".join(f"{a}={100*x:.0f}%" for a, x in v["mean_of_models"].items()))
    return out


# =============================================================================================
# 2. path_controls: path controls, bands, selective prediction (analyze_controls.py)
# =============================================================================================
def load_controls():
    d = os.path.join(RES, "path_controls")
    models = {}
    for f in sorted(os.listdir(d)):
        if not f.endswith("_mmstar.jsonl"):
            continue
        recs = {}
        for r in lines(os.path.join(d, f)):
            if "error" in r:
                continue
            recs.setdefault(r["index"], {}).update(r)
        m = f[: -len("_mmstar.jsonl")]
        for r in recs.values():
            r["_model"] = m
        models[m] = recs
    return models


def cletter(r, c):
    v = r.get(c)
    return v if isinstance(v, str) or v is None else v.get("letter")


def gain_at(scores, correct, cov):
    scores, correct = np.asarray(scores, float), np.asarray(correct, float)
    order = np.argsort(-scores, kind="stable")
    k = cov * len(scores)
    acc_all = correct.mean()
    thr = scores[order][min(int(np.ceil(k)) - 1, len(scores) - 1)]
    above = scores > thr
    at = scores == thr
    need = k - above.sum()
    kept_correct = correct[above].sum() + need * correct[at].mean()
    return 100 * (kept_correct / k - acc_all)


def aurc(scores, correct):
    return float(np.mean([gain_at(scores, correct, c) for c in np.linspace(0.05, 1.0, 96)]))


def controls():
    models = load_controls()
    out = {"per_model": {}, "pooled": {}, "bands": {}, "selective": {}}
    allrs = []
    for m, recs in models.items():
        tag = HF2TAG[m]
        C = core_map(tag)
        rs = list(recs.values())
        allrs += rs
        res = {}
        for c in ("gen_ko", "mv", "swap", "vz"):
            res[c] = anatomy([(r["base"], cletter(r, c), r["gt"]) for r in rs if c in r or c == "gen_ko"])
        # prompt-blinding on the same items, from the stored core run
        res["prompt_ko"] = anatomy([(r["base"], L(C.get(r["index"], {}), "prompt_ko"), r["gt"]) for r in rs])
        chk = [r for r in rs if "base_check" in r]
        res["base_check"] = f"{sum(r['base_check']['letter'] == r['base'] for r in chk)}/{len(chk)}"
        res["swap_self"] = f"{sum(r['swap_self'].get('text_match', False) for r in rs if 'swap_self' in r)}/{sum(1 for r in rs if 'swap_self' in r)}"
        res["swap_skipped"] = sum(1 for r in rs if isinstance(r.get("swap"), dict) and r["swap"].get("skipped"))
        out["per_model"][tag] = res
        # bands: per band on its own items + gen_ko on the band items
        bands = {}
        if any("band_early" in r for r in rs):
            for c in ("band_early", "band_mid", "band_late"):
                bands[c] = anatomy([(r["base"], cletter(r, c), r["gt"]) for r in rs if c in r])
            bands["gen_ko_same"] = anatomy([(r["base"], cletter(r, "gen_ko"), r["gt"]) for r in rs if "band_early" in r])
            out["bands"][tag] = bands
    # pooled (analyze_controls.py: gen_ko pooled over items with vz or band_early)
    sub = [r for r in allrs if "vz" in r or "band_early" in r]
    out["pooled"]["gen_ko"] = anatomy([(r["base"], cletter(r, "gen_ko"), r["gt"]) for r in sub])
    for c in ("mv", "swap", "vz", "band_early", "band_mid", "band_late"):
        out["pooled"][c] = anatomy([(r["base"], cletter(r, c), r["gt"]) for r in allrs if c in r])
    cores = {m: core_map(HF2TAG[m]) for m in models}
    out["pooled"]["prompt_ko"] = anatomy([(r["base"], L(cores[r["_model"]].get(r["index"], {}), "prompt_ko"), r["gt"]) for r in allrs])
    out["pooled"]["gen_ko_bandsitems"] = anatomy([(r["base"], cletter(r, "gen_ko"), r["gt"]) for r in allrs if "band_early" in r])
    six = [r for r in allrs if HF2TAG[r["_model"]] in CORE6]
    out["pooled"]["gen_ko_core6"] = anatomy([(r["base"], cletter(r, "gen_ko"), r["gt"]) for r in six])
    out["pooled"]["prompt_ko_core6"] = anatomy([(r["base"], L(cores[r["_model"]].get(r["index"], {}), "prompt_ko"), r["gt"]) for r in six])
    log("== PATH CONTROLS (cost pp = 100*(breaks-fixes)/n)")
    for t, v in out["per_model"].items():
        log(f"  {DISPLAY[t]:20s} " + " ".join(f"{c}: n={v[c]['n']} {v[c]['cost_pp']:+.1f}" for c in ("gen_ko", "mv", "swap", "vz", "prompt_ko"))
            + f" | base check {v['base_check']} swap-self {v['swap_self']}")
    log("  POOLED " + " ".join(f"{c}: n={v['n']} {v['cost_pp']:+.2f}" for c, v in out["pooled"].items()))
    log("== BANDS")
    for t, v in out["bands"].items():
        log(f"  {DISPLAY[t]:20s} " + " ".join(f"{c}: n={x['n']} {x['cost_pp']:+.1f}" for c, x in v.items()))

    # selective prediction
    S = [r for r in allrs if all(f"sample{j}" in r for j in (1, 2, 3)) and r.get("gen_ko")]
    for m in models:
        rs = [r for r in S if r["_model"] == m]
        if not rs:
            continue
        corr = [r["base"] == r["gt"] for r in rs]
        surv = [float(r["gen_ko"] == r["base"]) for r in rs]
        sc1 = [float(cletter(r, "sample1") == r["base"]) for r in rs]
        sc3 = [sum(cletter(r, f"sample{j}") == r["base"] for j in (1, 2, 3)) for r in rs]
        both = [s + c for s, c in zip(surv, sc1)]
        cov = float(np.mean(surv))
        row = {k: dict(gain=gain_at(v, corr, cov), aurc=aurc(v, corr)) for k, v in
               (("survival", surv), ("sc1", sc1), ("sc3", sc3), ("survival+sc1", both))}
        out["selective"][HF2TAG[m]] = dict(n=len(rs), coverage=cov, base_acc=100 * float(np.mean(corr)), **row)
        log(f"  SELECTIVE {DISPLAY[HF2TAG[m]]} n={len(rs)} cov={100*cov:.0f}% base={100*np.mean(corr):.1f} " +
            " ".join(f"{k}: gain={v['gain']:+.1f} aurc={v['aurc']:+.1f}" for k, v in row.items()))
    return out


# =============================================================================================
# 3. option rotation and attention halves (analyze_new_controls.py, same RNG order)
# =============================================================================================
def rothalves():
    rng = np.random.RandomState(0)
    out = {"rotation": {}, "halves": {}}

    def secured(X):
        b, g, p = X.mean(0)
        return 1 - (b - g) / (b - p) if b - p > 1e-9 else np.nan

    def boot(X, f, B=1000):
        bs = [f(X[rng.randint(0, len(X), len(X))]) for _ in range(B)]
        return float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

    pr, po = [], []
    K = ("base", "gen_ko", "prompt_ko")
    for f in sorted(glob.glob(os.path.join(RES, "option_rotation", "*.jsonl"))):
        name = os.path.basename(f)[:-13]
        C = core_map(HF2TAG[name])
        R = [r for r in lines(f) if all(r.get(c, {}).get("letter") for c in K) and r["index"] in C
             and all(C[r["index"]].get(c, {}).get("letter") for c in K)]
        Xr = np.array([[r[c]["letter"] == r["gt"] for c in K] for r in R], float)
        Xo = np.array([[C[r["index"]][c]["letter"] == C[r["index"]]["gt"] for c in K] for r in R], float)
        pr.append(Xr); po.append(Xo)
        out["rotation"][HF2TAG[name]] = dict(n=len(R), base=100 * Xr[:, 0].mean(), dgen=100 * (Xr[:, 1] - Xr[:, 0]).mean(),
                                            dprompt=100 * (Xr[:, 2] - Xr[:, 0]).mean(), kept_rot=secured(Xr),
                                            kept_orig=secured(Xo), base_orig=100 * Xo[:, 0].mean(),
                                            dgen_orig=100 * (Xo[:, 1] - Xo[:, 0]).mean(),
                                            dprompt_orig=100 * (Xo[:, 2] - Xo[:, 0]).mean())
    Xr, Xo = np.concatenate(pr), np.concatenate(po)
    ci_r = boot(Xr, secured)
    ci_o = boot(Xo, secured)
    out["rotation"]["pooled"] = dict(n=len(Xr), base=100 * Xr[:, 0].mean(), dgen=100 * (Xr[:, 1] - Xr[:, 0]).mean(),
                                     dprompt=100 * (Xr[:, 2] - Xr[:, 0]).mean(), kept_rot=secured(Xr), ci_rot=ci_r,
                                     kept_orig=secured(Xo), ci_orig=ci_o, base_orig=100 * Xo[:, 0].mean(),
                                     dgen_orig=100 * (Xo[:, 1] - Xo[:, 0]).mean(), dprompt_orig=100 * (Xo[:, 2] - Xo[:, 0]).mean())
    log("== ROTATION")
    for t, v in out["rotation"].items():
        log(f"  {t:12s} n={v['n']} base {v['base']:.1f} dGen {v['dgen']:+.1f} dPrompt {v['dprompt']:+.1f} kept rot {100*v['kept_rot']:.0f}% orig {100*v['kept_orig']:.0f}%"
            + (f" CI rot {tuple(round(100*x) for x in v['ci_rot'])} orig {tuple(round(100*x) for x in v['ci_orig'])}" if t == "pooled" else ""))

    pool = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(RES, "path_controls", "*.jsonl"))):
        R = {}
        for r in lines(f):
            if "error" not in r:
                R.setdefault(r["index"], {}).update(r)
        R = [r for r in R.values() if all(r.get(c, {}).get("letter") if isinstance(r.get(c), dict) else False
                                          for c in ("rel_half", "irr_half")) and r.get("gen_ko") and r.get("base")]
        if not R:
            continue
        name = os.path.basename(f)[:-13]
        C = core_map(HF2TAG[name])
        R = [r for r in R if r["index"] in C and C[r["index"]].get("prompt_ko", {}).get("letter")]
        acc = lambda c: np.array([(r[c]["letter"] if isinstance(r[c], dict) else r[c]) == r["gt"] for r in R], float)
        pk = np.array([C[r["index"]]["prompt_ko"]["letter"] == r["gt"] for r in R], float)
        b = acc("base")
        row = {c: 100 * (b - acc(c)).mean() for c in ("gen_ko", "rel_half", "irr_half")}
        row["prompt_ko"] = 100 * (b - pk).mean()
        for c in row:
            pool[c].append(b - (acc(c) if c != "prompt_ko" else pk))
        out["halves"][HF2TAG[name]] = dict(n=len(R), base=100 * b.mean(), **row)
    out["halves"]["pooled"] = dict(n=int(sum(len(v) for v in pool["gen_ko"])),
                                   **{c: 100 * float(np.concatenate(v).mean()) for c, v in pool.items()})
    log("== HALVES (cost pp)")
    for t, v in out["halves"].items():
        log(f"  {t:12s} n={v['n']} gen {v['gen_ko']:+.1f} rel {v['rel_half']:+.1f} irr {v['irr_half']:+.1f} prompt {v['prompt_ko']:+.1f}")
    return out


# =============================================================================================
# 4. transplant
# =============================================================================================
def transplant():
    out = {"depth": {}, "block": {}, "block_pooled": {}}
    d = os.path.join(RES, "transplant")
    for f in sorted(os.listdir(d)):
        R = [json.loads(l) for l in open(os.path.join(d, f))]
        R = [r for r in R if "error" not in r and "skipped" not in r and r.get("donor_answer")]
        tag = HF2TAG[f[:-13]]
        out["depth"][tag] = {}
        for Lf in ("50", "75"):
            k = f"transplant@{Lf}"
            diff = [r for r in R if r.get(k) and r["donor_answer"] != r["base"]]
            follow = float(np.mean([r[k] == r["donor_answer"] for r in diff]))
            keep = float(np.mean([r[k] == r["base"] for r in diff]))
            out["depth"][tag][Lf] = dict(n=len(diff), follow=follow, keep=keep, chance=(1 - keep) / 3,
                                         attempted=len(R))
    models = list(out["depth"])
    for Lf in ("50", "75"):
        # pooled over models, item-weighted
        fo = ke = n = 0
        for t in models:
            v = out["depth"][t]
            fo += v[Lf]["follow"] * v[Lf]["n"]; ke += v[Lf]["keep"] * v[Lf]["n"]; n += v[Lf]["n"]
        out["depth"].setdefault("pooled", {})[Lf] = dict(n=n, follow=fo / n, keep=ke / n, chance=(1 - ke / n) / 3)

    d = os.path.join(RES, "transplant_block")
    conds = ("tp", "tp_blockq", "tp_blockall", "blockq")
    pool = collections.defaultdict(list)
    for f in sorted(os.listdir(d)):
        R = [json.loads(l) for l in open(os.path.join(d, f))]
        allR = R
        R = [r for r in R if all(r.get(c) for c in conds)]
        tag = HF2TAG[f[:-17]]
        res = dict(n=len(R), layer=R[0]["layer"], n_layers=R[0]["n_layers"], attempted=len(allR),
                   same_answer=sum(1 for r in allR if r.get("same_answer")),
                   skipped=sum(1 for r in allR if r.get("skipped")), errors=sum(1 for r in allR if r.get("error")))
        for c in conds:
            follow = [r[c] == r["donor_answer"] for r in R]
            keep = [r[c] == r["base"] for r in R]
            pool[c].append((follow, keep))
            res[c] = dict(follow=float(np.mean(follow)), keep=float(np.mean(keep)), chance=(1 - float(np.mean(keep))) / 3)
        out["block"][tag] = res
    for c in conds:
        follow = sum((a for a, _ in pool[c]), []); keep = sum((b for _, b in pool[c]), [])
        out["block_pooled"][c] = dict(n=len(follow), follow=float(np.mean(follow)), keep=float(np.mean(keep)),
                                      chance=(1 - float(np.mean(keep))) / 3)
    log("== TRANSPLANT depth")
    for t, v in out["depth"].items():
        log(f"  {t:12s} " + " ".join(f"@{k}: n={x['n']} follow {100*x['follow']:.1f} keep {100*x['keep']:.1f} chance {100*x['chance']:.1f}" for k, x in v.items()))
    log("== TRANSPLANT block @50%")
    for t, v in out["block"].items():
        log(f"  {t:12s} n={v['n']} L={v['layer']}/{v['n_layers']} attempted={v['attempted']} same_answer={v['same_answer']} errors={v['errors']} "
            + " ".join(f"{c} {100*v[c]['follow']:.1f}/{100*v[c]['chance']:.1f}" for c in conds))
    for c, v in out["block_pooled"].items():
        log(f"  pooled {c} n={v['n']} follow {100*v['follow']:.2f} keep {100*v['keep']:.2f} chance {100*v['chance']:.2f}")
    return out


# =============================================================================================
# 5. core-run analyses
# =============================================================================================
def load_rows(tags):
    rows = []
    for tag in tags:
        for ds in DATASETS:
            f = core_path(tag, ds)
            if not f:
                continue
            for r in lines(f):
                if "error" in r:
                    continue
                rows.append(dict(m=tag, ds=ds, idx=r["index"], gt=r["gt"], cat=r.get("category", ""),
                                 base=L(r, "base"), gen=L(r, "gen_ko"), prm=L(r, "prompt_ko"),
                                 blen=r["base"].get("gen_len")))
    return rows


def core_analyses():
    from scipy import stats
    out = {}
    rows6 = load_rows(CORE6)
    rows8 = rows6 + load_rows(["gemma3_4b", "gemma3_12b"])
    an = lambda rs, c: anatomy([(r["base"], r[c], r["gt"]) for r in rs])

    # ---- length tertiles (within model, 6 models x 3 benchmarks)
    tert = collections.defaultdict(list)
    for tag in CORE6:
        rs = [r for r in rows6 if r["m"] == tag and r["blen"] is not None]
        q = np.quantile([r["blen"] for r in rs], [1 / 3, 2 / 3])
        for r in rs:
            tert[int(np.searchsorted(q, r["blen"], side="right"))].append(r)
    out["length"] = {}
    for k in sorted(tert):
        g, p = an(tert[k], "gen"), an(tert[k], "prm")
        out["length"][k] = dict(median_len=float(np.median([r["blen"] for r in tert[k]])), n_items=len(tert[k]),
                                gen=g, prm=p, kept=1 - g["cost_pp"] / p["cost_pp"])
    log("== LENGTH tertiles")
    for k, v in out["length"].items():
        log(f"  t{k} median {v['median_len']:.0f} n={v['gen']['n']} flip {100*v['gen']['flip']:.0f}% d {v['gen']['dir']:+.3f} cost {v['gen']['cost_pp']:+.2f} prompt {v['prm']['cost_pp']:+.1f} kept {100*v['kept']:.0f}%")

    # ---- entropy tertiles (MMStar)
    T = collections.defaultdict(list)
    out["entropy_n"] = {}
    for f in sorted(glob.glob(os.path.join(RES, "entropy_vqa", "*.jsonl"))):
        name = os.path.basename(f)[:-13]
        C = core_map(HF2TAG[name])
        rr = []
        for r in lines(f):
            c = C.get(r["index"])
            if not c or not r.get("base", {}).get("ent") or not all(L(c, k) for k in ("base", "gen_ko", "prompt_ko")):
                continue
            rr.append(dict(ent=float(np.mean(r["base"]["ent"])), gt=c["gt"], base=L(c, "base"), gen=L(c, "gen_ko"),
                           prm=L(c, "prompt_ko")))
        e = np.array([x["ent"] for x in rr]); q = np.quantile(e, [1 / 3, 2 / 3])
        for x in rr:
            T[int(x["ent"] > q[0]) + int(x["ent"] > q[1])].append(x)
        out["entropy_n"][HF2TAG[name]] = len(rr)
    out["entropy"] = {}
    for t in range(3):
        X = np.array([[x["base"] == x["gt"], x["gen"] == x["gt"], x["prm"] == x["gt"]] for x in T[t]], float)
        b, g, p = X.mean(0)
        ga = an(T[t], "gen")
        out["entropy"][t] = dict(n=len(X), mean_ent=float(np.mean([x["ent"] for x in T[t]])),
                                 flip=float(np.mean([x["gen"] != x["base"] for x in T[t]])), dir=ga["dir"],
                                 cost=100 * (b - g), prompt_cost=100 * (b - p), kept=1 - (b - g) / (b - p))
    log("== ENTROPY tertiles (MMStar)", out["entropy_n"])
    for t, v in out["entropy"].items():
        log(f"  t{t} n={v['n']} ent {v['mean_ent']:.2f} flip {100*v['flip']:.0f}% d {v['dir']:+.3f} cost {v['cost']:+.1f} prompt {v['prompt_cost']:+.1f} kept {100*v['kept']:.0f}%")

    # ---- MMStar L2 categories (6 models)
    from datasets import load_dataset
    ms = load_dataset("Lin-Chen/MMStar", split="val")
    l2 = {f"mmstar-{e['index']}": e["l2_category"] for e in ms}
    l1 = {f"mmstar-{e['index']}": e["category"] for e in ms}
    by = collections.defaultdict(list)
    for r in rows6:
        if r["ds"] == "mmstar":
            by[(l1[r["idx"]], l2[r["idx"]])].append(r)
    out["l2"] = {}
    for (c1, c2), rs in sorted(by.items()):
        g, p = an(rs, "gen"), an(rs, "prm")
        b01 = sum(1 for r in rs if r["base"] == r["gt"] and r["gen"] != r["gt"])
        b10 = sum(1 for r in rs if r["base"] != r["gt"] and r["gen"] == r["gt"])
        pmc = stats.binomtest(min(b01, b10), b01 + b10, 0.5).pvalue if b01 + b10 else 1.0
        out["l2"][c2] = dict(l1=c1, n=len(rs), gen=g, prm=p, mcnemar_p=float(pmc), b01=b01, b10=b10)
    log("== L2")
    for c2, v in out["l2"].items():
        log(f"  {v['l1'][:20]:20s} {c2[:38]:38s} n={v['n']} gen {v['gen']['cost_pp']:+.2f} (brk {v['gen']['brk']} fix {v['gen']['fix']}; p={v['mcnemar_p']:.4f}) prompt {v['prm']['cost_pp']:+.1f}")

    # ---- within-family size trend (pooled over the 3 benchmarks)
    out["family"] = {}
    for tag in ("qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "gemma3_4b", "gemma3_12b"):
        rs = [r for r in rows8 if r["m"] == tag]
        out["family"][tag] = dict(base_acc=100 * float(np.mean([r["base"] == r["gt"] for r in rs])), **an(rs, "gen"))
    # same pooled anatomy for the two larger models (MMStar first 600 + full MathVista, MMMU)
    rows_large = load_rows(["internvl14b", "qwen25_32b"])
    out["family_large"] = {}
    for tag in ("internvl14b", "qwen25_32b"):
        rs = [r for r in rows_large if r["m"] == tag]
        out["family_large"][tag] = dict(base_acc=100 * float(np.mean([r["base"] == r["gt"] for r in rs])), **an(rs, "gen"))
    log("== FAMILY trend")
    for t, v in list(out["family"].items()) + list(out["family_large"].items()):
        log(f"  {t:12s} acc {v['base_acc']:.1f} flip {100*v['flip']:.1f}% d {v['dir']:+.3f} cost {v['cost_pp']:+.1f} anchor x{v['anchor']:.2f} n={v['n']}")

    # ---- lateral flips by MMStar category (6 models; inline analysis 2026-10-28)
    cat = collections.defaultdict(lambda: [0, 0, 0])
    for tag in CORE6:
        for r in core_map(tag).values():
            if not (L(r, "base") and L(r, "gen_ko")):
                continue
            c = cat[r["category"]]; c[0] += 1
            b, g, y = L(r, "base"), L(r, "gen_ko"), r["gt"]
            if b != y and g != b and g != y:
                c[1] += 1
            if g != b:
                c[2] += 1
    out["lateral"] = {k: dict(n=v[0], lateral=v[1], flips=v[2]) for k, v in cat.items()}
    tot = [sum(v[i] for v in cat.values()) for i in range(3)]
    out["lateral"]["all"] = dict(n=tot[0], lateral=tot[1], flips=tot[2])
    log("== LATERAL")
    for k, v in sorted(out["lateral"].items(), key=lambda kv: -kv[1]["lateral"] / kv[1]["n"]):
        log(f"  {k:24s} n={v['n']} lateral {100*v['lateral']/v['n']:.1f}% of items {100*v['lateral']/v['flips']:.0f}% of flips")

    # ---- fixed population (invalid = incorrect) vs the Table 1 protocol
    out["population"] = {}
    T1 = ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "idefics2_8b", "onevision", "gemma3_4b", "gemma3_12b"]
    for variant in ("fixed",):
        res = {}
        for ds in DATASETS:
            agg = dict(t1=[0, 0.0, 0.0, 0.0], fp=[0, 0.0, 0.0, 0.0], fp_mean=[], t1_mean=[])
            for tag in T1:
                f = core_path(tag, ds)
                if not f or not os.path.exists(f):
                    continue
                R = list(lines(f))
                # Table 1 protocol (make_tables.py): items with a base letter; each condition over its own valid letters
                V = [r for r in R if "error" not in r and L(r, "base") is not None and r["gt"] is not None]
                b = np.mean([L(r, "base") == r["gt"] for r in V])
                ga = np.mean([L(r, "gen_ko") == r["gt"] for r in V if L(r, "gen_ko") is not None])
                pa = np.mean([L(r, "prompt_ko") == r["gt"] for r in V if L(r, "prompt_ko") is not None])
                n = len(V)
                agg["t1"][0] += n; agg["t1"][1] += b * n; agg["t1"][2] += ga * n; agg["t1"][3] += pa * n
                agg["t1_mean"].append((b, ga, pa))
                # fixed population: every attempted sample, unparseable or errored = incorrect
                N = len(R)
                cr = lambda c: sum(1 for r in R if "error" not in r and L(r, c) == r["gt"]) / N
                fb, fg, fpp = cr("base"), cr("gen_ko"), cr("prompt_ko")
                agg["fp"][0] += N; agg["fp"][1] += fb * N; agg["fp"][2] += fg * N; agg["fp"][3] += fpp * N
                agg["fp_mean"].append((fb, fg, fpp))
                agg.setdefault("cells", {})[tag] = dict(t1=(100 * b, 100 * (ga - b), 100 * (pa - b)),
                                                        fp=(100 * fb, 100 * (fg - fb), 100 * (fpp - fb)), n_t1=n, n_fp=N)
            t1 = [100 * x / agg["t1"][0] for x in agg["t1"][1:]]
            fp = [100 * x / agg["fp"][0] for x in agg["fp"][1:]]
            fpm = list(100 * np.mean(agg["fp_mean"], 0))
            res[ds] = dict(models=len(agg["t1_mean"]), table1=dict(n=agg["t1"][0], base=t1[0], dgen=t1[1] - t1[0], dprompt=t1[2] - t1[0]),
                           fixedpop=dict(n=agg["fp"][0], base=fp[0], dgen=fp[1] - fp[0], dprompt=fp[2] - fp[0]),
                           fixedpop_modelmean=dict(base=fpm[0], dgen=fpm[1] - fpm[0], dprompt=fpm[2] - fpm[0]),
                           cells=agg["cells"],
                           max_abs_change=[float(max(abs(c["fp"][i] - c["t1"][i]) for c in agg["cells"].values())) for i in range(3)])
        out["population"][variant] = res
    log("== POPULATION")
    for v, res in out["population"].items():
        for ds, x in res.items():
            log(f"  {v:8s} {ds:9s} T1: {x['table1']['base']:.1f} {x['table1']['dgen']:+.1f} {x['table1']['dprompt']:+.1f} | fixed pop: "
                f"{x['fixedpop']['base']:.1f} {x['fixedpop']['dgen']:+.1f} {x['fixedpop']['dprompt']:+.1f} | fixed pop (model mean): "
                f"{x['fixedpop_modelmean']['base']:.1f} {x['fixedpop_modelmean']['dgen']:+.1f} {x['fixedpop_modelmean']['dprompt']:+.1f}"
                f" | max per-cell |change| base/dGen/dPrompt: " + "/".join(f"{y:.1f}" for y in x["max_abs_change"]))
    # ---- 14B / 32B vs pooled six
    out["scale"] = {}

    def scale_block(tags, ds="mmstar"):
        R = []
        for tag in tags:
            f = core_path(tag, ds)
            R += [r for r in lines(f) if "error" not in r and L(r, "base")]
        acc = lambda c: 100 * np.mean([L(r, c) == r["gt"] for r in R if L(r, c)])
        ga = anatomy([(L(r, "base"), L(r, "gen_ko"), r["gt"]) for r in R])
        pa = anatomy([(L(r, "base"), L(r, "prompt_ko"), r["gt"]) for r in R])
        # common-item variant (all three letters present), story_strength protocol
        X = np.array([[L(r, c) == r["gt"] for c in ("base", "gen_ko", "prompt_ko")] for r in R
                      if all(L(r, c) for c in ("base", "gen_ko", "prompt_ko"))], float)
        b, g, p = 100 * X.mean(0)
        return dict(n=len(R), base=acc("base"), dgen=acc("gen_ko") - acc("base"), dprompt=acc("prompt_ko") - acc("base"),
                    gen=ga, prm=pa, flip_rate_allitems=ga["flips"] / len(R),
                    common=dict(n=len(X), base=b, dgen=g - b, dprompt=p - b, kept=1 - (b - g) / (b - p)))
    for tag in ("internvl14b", "qwen25_32b"):
        out["scale"][tag] = scale_block([tag])
    out["scale"]["six"] = scale_block(CORE6)
    # the two larger models on all three benchmarks (MMStar = first 600 items;
    # MathVista and MMMU = full sets). Same protocol as above, one block per benchmark.
    out["scale_bench"] = {}
    for ds in DATASETS:
        out["scale_bench"][ds] = {tag: scale_block([tag], ds) for tag in ("internvl14b", "qwen25_32b")}
        out["scale_bench"][ds]["six"] = scale_block(CORE6, ds)
    # McNemar (exact, two-sided) on the Table 1 population for the larger models
    from scipy.stats import binomtest
    out["scale_mcnemar"] = {}
    for ds in DATASETS:
        for tag in ("internvl14b", "qwen25_32b"):
            R = [r for r in lines(core_path(tag, ds)) if "error" not in r and L(r, "base")]
            res = {}
            for c in ("gen_ko", "prompt_ko"):
                Q = [r for r in R if L(r, c)]
                b10 = sum(L(r, "base") == r["gt"] and L(r, c) != r["gt"] for r in Q)
                b01 = sum(L(r, "base") != r["gt"] and L(r, c) == r["gt"] for r in Q)
                res[c] = dict(b10=b10, b01=b01, p=binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 else 1.0)
            out["scale_mcnemar"][f"{tag}/{ds}"] = res
    log("== SCALE (per benchmark)")
    for ds, blk in out["scale_bench"].items():
        for t, v in blk.items():
            kept = 1 - v["dgen"] / v["dprompt"]
            log(f"  {ds:9s} {t:12s} n={v['n']} base {v['base']:.1f} dGen {v['dgen']:+.1f} dPrompt {v['dprompt']:+.1f} kept {100*kept:.0f}% "
                f"flip {100*v['gen']['flip']:.0f}% gen brk:fix {v['gen']['brk']}:{v['gen']['fix']} prm {v['prm']['brk']}:{v['prm']['fix']} "
                f"anchor x{v['gen']['anchor']:.2f}/x{v['prm']['anchor']:.2f}")
    for k, v in out["scale_mcnemar"].items():
        log(f"  McNemar {k:22s} gen p={v['gen_ko']['p']:.3g} ({v['gen_ko']['b10']}:{v['gen_ko']['b01']})  prompt p={v['prompt_ko']['p']:.3g}")
    log("== SCALE")
    for t, v in out["scale"].items():
        kept = 1 - v["dgen"] / v["dprompt"]
        log(f"  {t:12s} n={v['n']} base {v['base']:.1f} dGen {v['dgen']:+.1f} dPrompt {v['dprompt']:+.1f} kept {100*kept:.0f}% "
            f"gen brk:fix {v['gen']['brk']}:{v['gen']['fix']} prm {v['prm']['brk']}:{v['prm']['fix']} anchor x{v['gen']['anchor']:.2f}/x{v['prm']['anchor']:.2f} "
            f"flip {100*v['gen']['flip']:.0f}% | common n={v['common']['n']} {v['common']['base']:.1f} {v['common']['dgen']:+.1f} {v['common']['dprompt']:+.1f} kept {100*v['common']['kept']:.0f}%")
    return out


# =============================================================================================
# 6. story_strength cells (same RNG order as story_strength.py)
# =============================================================================================
def cells():
    rng = np.random.RandomState(0)
    MODELS = {"internvl2b": "InternVL3", "internvl8b": "InternVL3", "internvl14b": "InternVL3",
              "qwen25_3b": "Qwen2.5-VL", "qwen25_7b": "Qwen2.5-VL", "qwen25_32b": "Qwen2.5-VL",
              "gemma3_4b": "Gemma3", "gemma3_12b": "Gemma3", "idefics2_8b": "Idefics2", "onevision": "OneVision"}
    BENCH = ("mmstar", "mmmu", "mathvista")

    def load(tag, b):
        f = core_path(tag, b)
        if not f:
            return None
        return [r for r in lines(f) if "error" not in r and all(L(r, c) for c in ("base", "gen_ko", "prompt_ko"))]

    def share(X):
        b, g, p = X.mean(0)
        return (b - g) / (b - p) if b - p > 1e-9 else np.nan

    # The 14B/32B MathVista and MMMU cells draw their bootstrap from a separate generator (seed 1),
    # so the CIs of the other 26 cells do not depend on them.
    rng_cr = np.random.RandomState(1)
    CR_CELLS = {("internvl14b", "mathvista"), ("internvl14b", "mmmu"), ("qwen25_32b", "mathvista"), ("qwen25_32b", "mmmu")}

    def ci(X, B=1000, g=None):
        g = rng if g is None else g
        bs = [share(X[g.randint(0, len(X), len(X))]) for _ in range(B)]
        return float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))

    corr = lambda r, c: float(L(r, c) == r["gt"])
    out = {"cells": {}, "pooled": {}}
    pooled = collections.defaultdict(list)
    for tag, fam in MODELS.items():
        for b in BENCH:
            R = load(tag, b)
            if not R:
                continue
            X = np.array([[corr(r, c) for c in ("base", "gen_ko", "prompt_ko")] for r in R])
            sh = share(X); lo, hi = ci(X, g=rng_cr if (tag, b) in CR_CELLS else None)
            out["cells"][f"{tag}/{b}"] = dict(n=len(R), base=100 * X[:, 0].mean(), dgen=100 * (X[:, 1].mean() - X[:, 0].mean()),
                                              dprompt=100 * (X[:, 2].mean() - X[:, 0].mean()), kept=1 - sh, lo=1 - hi, hi=1 - lo)
            for r in R:
                pooled[(fam, b)].append(r); pooled[("ALL", b)].append(r); pooled[(fam, "all")].append(r); pooled[("ALL", "all")].append(r)
    for key in sorted(pooled, key=lambda k: (k[0] == "ALL", k[0], k[1])):
        R = pooled[key]
        X = np.array([[corr(r, c) for c in ("base", "gen_ko", "prompt_ko")] for r in R])
        lo, hi = ci(X, 500)
        out["pooled"][f"{key[0]}/{key[1]}"] = dict(n=len(R), dgen=100 * (X[:, 1].mean() - X[:, 0].mean()),
                                                   dprompt=100 * (X[:, 2].mean() - X[:, 0].mean()),
                                                   kept=1 - share(X), lo=1 - hi, hi=1 - lo)
    log("== CELLS (kept [CI])")
    for k, v in out["cells"].items():
        log(f"  {k:24s} n={v['n']} base {v['base']:.1f} dGen {v['dgen']:+.1f} dPrompt {v['dprompt']:+.1f} kept {100*v['kept']:.0f} [{100*v['lo']:.0f}, {100*v['hi']:.0f}]")
    for k, v in out["pooled"].items():
        log(f"  {k:24s} n={v['n']} kept {100*v['kept']:.0f} [{100*v['lo']:.0f}, {100*v['hi']:.0f}]")
    return out


# =============================================================================================
# 7. needs-image vs random text; item overlap; KV share
# =============================================================================================
NAMES6 = {"Qwen2.5-VL-3B-Instruct": "qwen25_3b", "Qwen2.5-VL-7B-Instruct": "qwen25_7b", "InternVL3-2B-hf": "internvl2b",
          "InternVL3-8B-hf": "internvl8b", "llava-onevision-qwen2-7b-ov-hf": "onevision", "idefics2-8b": "idefics2_8b"}


def randtext():
    rng = np.random.RandomState(0)
    rows = []
    for name, tag in NAMES6.items():
        C = core_map(tag)
        for r in lines(os.path.join(RES, "randtext_ctrl", f"{name}_mmstar.jsonl")):
            k = [k for k in r if k.startswith("rand@")]
            c = C.get(r["index"])
            if not k or c is None or not r[k[0]].get("letter"):
                continue
            if not all(L(c, x) for x in ("base", "gen_ko", "prompt_ko")):
                continue
            y = c["gt"]; b = L(c, "base")
            if b != y:
                continue
            rows.append(dict(model=tag, need=L(c, "prompt_ko") != y, gen=L(c, "gen_ko") == y, rnd=r[k[0]]["letter"] == y))
    out = {"survival": {}}

    def summ(R):
        need = [r for r in R if r["need"]]; free = [r for r in R if not r["need"]]
        s = lambda S, k: 100 * np.mean([r[k] for r in S])
        gg = s(free, "gen") - s(need, "gen"); gr = s(free, "rnd") - s(need, "rnd")
        A = np.array([[r["need"], r["gen"], r["rnd"]] for r in R], float); bs = []
        for _ in range(1000):
            X = A[rng.randint(0, len(A), len(A))]; n = X[:, 0] == 1; f = ~n
            bs.append((X[f, 1].mean() - X[n, 1].mean()) - (X[f, 2].mean() - X[n, 2].mean()))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return dict(n_need=len(need), need_gen=s(need, "gen"), need_rnd=s(need, "rnd"), n_free=len(free),
                    free_gen=s(free, "gen"), free_rnd=s(free, "rnd"), gap_gen=gg, gap_rnd=gr, did=gg - gr,
                    lo=100 * lo, hi=100 * hi)
    for name, tag in NAMES6.items():
        out["survival"][tag] = summ([r for r in rows if r["model"] == tag])
    out["survival"]["pooled"] = summ(rows)
    log("== NEEDS-IMAGE vs RANDOM TEXT")
    for t, v in out["survival"].items():
        log(f"  {t:12s} need n={v['n_need']} gen {v['need_gen']:.1f} rnd {v['need_rnd']:.1f} | free n={v['n_free']} gen {v['free_gen']:.1f} rnd {v['free_rnd']:.1f} | gap {v['gap_gen']:+.1f} vs {v['gap_rnd']:+.1f} DiD {v['did']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]")

    # item overlap (2026-10-24 inline analysis): stored gen_ko letter of the random-text run vs rand@0.25
    out["overlap"] = {}
    tot = collections.Counter()
    for name, tag in NAMES6.items():
        R = [r for r in lines(os.path.join(RES, "randtext_ctrl", f"{name}_mmstar.jsonl"))
             if "error" not in r and r.get("gen_ko_stored") and r.get("rand@0.25", {}).get("letter")]
        c = collections.Counter()
        for r in R:
            fi = r["gen_ko_stored"] != r["base"]; fr = r["rand@0.25"]["letter"] != r["base"]
            c[(fi, fr)] += 1
            if fi and fr:
                c["same_dest"] += r["gen_ko_stored"] == r["rand@0.25"]["letter"]
        tot += c
        out["overlap"][tag] = dict(n=len(R), p_img=(c[(True, True)] + c[(True, False)]) / len(R),
                                   p_rnd=(c[(True, True)] + c[(False, True)]) / len(R),
                                   p_r_given_i=c[(True, True)] / max(1, c[(True, True)] + c[(True, False)]),
                                   p_r_given_noti=c[(False, True)] / max(1, c[(False, True)] + c[(False, False)]),
                                   same_dest=c["same_dest"] / max(1, c[(True, True)]), both=c[(True, True)])
    n = sum(v for k, v in tot.items() if k != "same_dest")
    out["overlap"]["pooled"] = dict(n=n, p_img=(tot[(True, True)] + tot[(True, False)]) / n, p_rnd=(tot[(True, True)] + tot[(False, True)]) / n,
                                    p_r_given_i=tot[(True, True)] / (tot[(True, True)] + tot[(True, False)]),
                                    p_r_given_noti=tot[(False, True)] / (tot[(False, True)] + tot[(False, False)]),
                                    same_dest=tot["same_dest"] / tot[(True, True)], both=tot[(True, True)])
    log("== OVERLAP (same destination: chance 1/3 under uniform destinations)")
    for t, v in out["overlap"].items():
        log(f"  {t:12s} n={v['n']} P(img)={v['p_img']:.3f} P(rnd)={v['p_rnd']:.3f} P(r|i)={v['p_r_given_i']:.3f} P(r|~i)={v['p_r_given_noti']:.3f} same={v['same_dest']:.3f} (both={v['both']})")

    # KV-cache share (2026-10-26 inline analysis) + eviction cost on the same items
    out["kv"] = {}
    allf = []
    allpairs = []
    for name, tag in NAMES6.items():
        C = core_map(tag); fr = []; im = []; pairs = []
        for r in lines(os.path.join(RES, "randtext_ctrl", f"{name}_mmstar.jsonl")):
            c = C.get(r["index"])
            if c is None or "gen_len" not in c["base"]:
                continue
            tot_ = r["n_img"] + r["n_cand"] + 1 + c["base"]["gen_len"]   # prompt length + generated tokens
            fr.append(r["n_img"] / tot_); im.append(r["n_img"])
            pairs.append((L(c, "base"), L(c, "gen_ko"), c["gt"]))
        allf += fr; allpairs += pairs
        out["kv"][tag] = dict(n=len(fr), img_median=float(np.median(im)), share_mean=float(np.mean(fr)),
                              share_median=float(np.median(fr)), cost_core=anatomy(pairs))
    out["kv"]["pooled"] = dict(n=len(allf), share_mean=float(np.mean(allf)), share_median=float(np.median(allf)),
                               cost_core=anatomy(allpairs))
    log("== KV share")
    for t, v in out["kv"].items():
        log(f"  {t:12s} n={v['n']} share mean {100*v['share_mean']:.1f}% median {100*v['share_median']:.1f}% cost(core, same items) {v['cost_core']['cost_pp']:+.2f} (n={v['cost_core']['n']})")
    return out


# =============================================================================================
# 8. caption quality by blinding onset (2026-10-24 inline analysis, verbatim logic)
# =============================================================================================
def caption_onset():
    from caption_metrics import cider
    from chair import Chair
    from datasets import load_dataset
    ds = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval", split="test")
    refs = {r["cocoid"]: r["caption"] for r in ds}
    ch = Chair()
    conds = ("base", "keep8", "keep4", "keep2", "gen_ko")
    out = {}
    for f in sorted(glob.glob(os.path.join(RES, "caption_entropy", "*_cocotest.jsonl"))):
        m = os.path.basename(f).replace("_cocotest.jsonl", "")
        R = [r for r in lines(f) if "error" not in r and r["cocoid"] in refs and all(r.get(c, {}).get("text") for c in conds)]
        res = {"n": len(R)}
        for c in conds:
            cands = [r[c]["text"] for r in R]; ids = [r["cocoid"] for r in R]
            agg = ch.aggregate([ch.score_caption(x, i) for x, i in zip(cands, ids)])
            res[c] = dict(cider=cider(cands, [refs[i] for i in ids]), chair_s=100 * agg["CHAIR_s"], chair_i=100 * agg["CHAIR_i"],
                          words=float(np.mean([len(x.split()) for x in cands])))
        ci_ = [res[c]["cider"] for c in conds]; cs = [res[c]["chair_s"] for c in conds]
        res["cider_monotone"] = bool(all(a >= b for a, b in zip(ci_, ci_[1:])))
        res["chair_monotone"] = bool(all(a <= b for a, b in zip(cs, cs[1:])))
        out[HF2TAG[m]] = res
        log(f"  CAPTION ONSET {DISPLAY[HF2TAG[m]]:20s} n={len(R)} " + " ".join(f"{c}: {res[c]['cider']:.2f}/{res[c]['chair_s']:.1f}" for c in conds)
            + f" monotone CIDEr={res['cider_monotone']} CHAIRs={res['chair_monotone']}")
    return out


SECTIONS = {"factorial": factorial, "controls": controls, "rothalves": rothalves, "transplant": transplant,
            "core": core_analyses, "cells": cells, "randtext": randtext, "caption_onset": caption_onset}


def _jsonable(o):
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


def _available(s):
    """Sections that score generated text (format test, caption onset) run only on full outputs."""
    if s == "factorial":
        return os.path.isdir(os.path.join(RES, "format_factorial"))
    if s == "caption_onset":
        fs = glob.glob(os.path.join(RES, "caption_entropy", "*_cocotest.jsonl"))
        return bool(fs) and '"text"' in open(fs[0]).readline()
    return True


def main():
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "appendix_numbers.json")
    data = json.load(open(path)) if os.path.exists(path) else {}
    which = sys.argv[1:] or list(SECTIONS)
    for s in which:
        log(f"\n######## {s}")
        if not _available(s):
            log(f"  skipped: section {s} scores generated text, which the compact result files do not"
                " contain; its stored values are kept")
            continue
        data[s] = SECTIONS[s]()
    json.dump(data, open(path, "w"), indent=1, default=_jsonable)
    tag = "all" if not sys.argv[1:] else "_".join(which)
    os.makedirs(LOGDIR, exist_ok=True)
    with open(os.path.join(LOGDIR, f"appendix_numbers_log_{tag}.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
