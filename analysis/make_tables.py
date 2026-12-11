"""Main-paper Tables 1 and 2 and several appendix tables, as LaTeX, from the per-item records.

CPU only; runs on full outputs or on the compact results. Writes to outputs/tables/:
    main_tab1_accuracy.tex               Table 1 (8 models x 3 benchmarks, pooled row, larger models)
    main_tab2_flip_anatomy.tex           Table 2 (flip-level anatomy)
    appendix_tab1_randomtext_control.tex image vs random-text knockout
    appendix_tab2_per_model_flips.tex    per-model flip counts and anchoring
    appendix_tab3_corruption_sites.tex   corruption sites x depths
    appendix_tab4_mmstar_categories.tex  MMStar categories
    appendix_tab5_captioning.tex         caption metrics, COCO and Flickr30k
    appendix_tab6_entropy_response.tex   onset-locked entropy response
The tables in the paper were typeset from these files (column layout adjusted by hand).

Usage:
    python analysis/make_tables.py
"""
import json, os, re, collections, math, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

BASE = os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.environ.get("TABLES_OUT", os.path.join(C.OUT, "tables"))
os.makedirs(OUT, exist_ok=True)
print(f"CORE_MODE={C.MODE}  ->  {OUT}")
# larger models (4-bit NF4 language model; MMStar: first 600 items, MathVista and MMMU: full sets)
LARGE = {"internvl14b": "InternVL3-14B", "qwen25_32b": "Qwen2.5-VL-32B"}

CORE = {"qwen25_3b": "Qwen2.5-VL-3B", "qwen25_7b": "Qwen2.5-VL-7B",
        "internvl2b": "InternVL3-2B", "internvl8b": "InternVL3-8B",
        "idefics2_8b": "Idefics2-8B", "onevision": "LLaVA-OneVision-7B",
        "gemma3_4b": "Gemma3-4B", "gemma3_12b": "Gemma3-12B"}
ALIGNED6 = ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "idefics2_8b", "onevision"]
HFN = {"qwen25_3b": "Qwen2.5-VL-3B-Instruct", "qwen25_7b": "Qwen2.5-VL-7B-Instruct",
       "internvl2b": "InternVL3-2B-hf", "internvl8b": "InternVL3-8B-hf",
       "idefics2_8b": "idefics2-8b", "onevision": "llava-onevision-qwen2-7b-ov-hf"}
DATASETS = ("mmstar", "mathvista", "mmmu")
DSN = {"mmstar": "MMStar", "mathvista": "MathVista", "mmmu": "MMMU"}
rng = np.random.RandomState(0)


MC = re.compile(r"^\\multicolumn\{(\d+)\}\{([^}]*)\}\{(.*)\}$")


def bold_header(tex):
    """bold every header cell: the rows between \\toprule and the first \\midrule."""
    out, in_head = [], False
    for line in tex.split("\n"):
        st = line.strip()
        if st == r"\toprule":
            in_head = True; out.append(line); continue
        if in_head and st.startswith(r"\midrule"):
            in_head = False; out.append(line); continue
        if in_head and st and not st.startswith(r"\cmidrule"):
            body, term = st, ""
            if body.endswith(r"\\"):
                body, term = body[:-2].rstrip(), r" \\"
            cells = []
            for c in body.split("&"):
                c2 = c.strip()
                if not c2 or r"\textbf" in c2:
                    cells.append(c2); continue
                m = MC.match(c2)
                cells.append(f"\\multicolumn{{{m.group(1)}}}{{{m.group(2)}}}{{\\textbf{{{m.group(3)}}}}}"
                             if m else f"\\textbf{{{c2}}}")
            out.append(" & ".join(cells) + term); continue
        out.append(line)
    return "\n".join(out)


def w(name, s):
    s = bold_header(s)
    open(os.path.join(OUT, name), "w").write(s)
    print(f"wrote {name}  ({len(s.splitlines())} lines)")


def esc(t):
    """escape LaTeX specials in data-derived strings (e.g. 'science & technology')."""
    for a, b in (("\\", r"\textbackslash "), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"),
                 ("#", r"\#"), ("$", r"\$")):
        t = t.replace(a, b)
    return t


def block(title, ncol):
    return [r"\midrule",
            f"\\multicolumn{{{ncol}}}{{l}}{{\\textbf{{{title}}}}} \\\\",
            r"\midrule"]


# ============================================================ load core corpus
def load_core():
    rows = collections.defaultdict(list)
    for cm in CORE:
        for ds in DATASETS:
            recs = C.core_records(cm, ds)
            if not recs:
                continue
            print(f"  core {cm:12s} {ds:9s} <- {C.core_source(cm, ds)} ({len(recs)} rows)")
            for r in recs:
                b = r["base"].get("letter")
                if b is None or r["gt"] is None:
                    continue
                rows[(cm, ds)].append((r["gt"], b, r["gen_ko"].get("letter"),
                                       r["prompt_ko"].get("letter")))
    return rows


def mcnemar(pairs):
    b01 = sum(1 for c, ba in pairs if ba and not c)
    b10 = sum(1 for c, ba in pairs if c and not ba)
    if b01 + b10 == 0:
        return 1.0
    chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10)
    return math.erfc(math.sqrt(chi / 2))


def sg(x, d=1, plus=True):
    """signed number with a real LaTeX minus sign; unsigned when plus=False."""
    if x != x:
        return "--"
    if x < 0:
        return "$-$" + f"{abs(x):.{d}f}"
    return ("$+$" if plus else "") + f"{x:.{d}f}"


def stars(p):
    return "$^{**}$" if p < 0.01 else ("$^{*}$" if p < 0.05 else "")


core = load_core()


def flipstats(rows, ci):
    c = collections.Counter()
    for gt, b, g, p in rows:
        x = (g, p)[ci]
        if x is None:
            continue
        c["nc" if b == gt else "nw"] += 1
        if x != b:
            c["break" if b == gt else ("fix" if x == gt else "lat")] += 1
    fl = c["break"] + c["fix"] + c["lat"]
    n = max(c["nc"] + c["nw"], 1)
    dec = max(c["break"] + c["fix"], 1)
    return dict(fl=fl, pct=100 * fl / n, brk=c["break"], fx=c["fix"],
                d=(c["break"] - c["fix"]) / max(fl, 1),
                bf=f"{100*c['break']/dec:.0f}:{100*c['fix']/dec:.0f}",
                pfc=100 * c["break"] / max(c["nc"], 1),
                pfw=100 * (c["fix"] + c["lat"]) / max(c["nw"], 1))


def landing(subset, ci, nperm=2000):
    strata = collections.defaultdict(list)
    for (cm, ds), rs in subset.items():
        for gt, b, g, p in rs:
            x = (g, p)[ci]
            if x is None or x == b or b == gt:
                continue
            strata[(cm, ds, b)].append((x, gt))
    obs = sum(1 for ev in strata.values() for l, g in ev if l == g)
    n = max(sum(len(ev) for ev in strata.values()), 1)
    null = np.zeros(nperm)
    for ev in strata.values():
        gts = [g for _, g in ev]
        for i in range(nperm):
            rng.shuffle(gts)
            null[i] += sum(1 for (l, _), g in zip(ev, gts) if l == g)
    return 100 * obs / n, 100 * null.mean() / n


# ==================================================== MAIN 1: flip anatomy
rows6 = {k: v for k, v in core.items() if k[0] in ALIGNED6}
lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llrrrrrrr@{}}", r"\toprule",
         r"\shortstack[l]{Blinding\\phase} & Dataset & \shortstack{Flip\\rate (\%)} & "
         r"\shortstack{Break:Fix\\(\% of decisive)} & \shortstack{Direction-\\ality} & "
         r"P(flip $\mid$ correct) & P(flip $\mid$ wrong) & Landing (\%) & Chance (\%) \\",
         r"\midrule"]
for ci, cname in ((0, "Generation"), (1, "Prompt")):
    for ds in DATASETS + ("all",):
        rs = [x for (cm, d2), v in rows6.items() for x in v if ds == "all" or d2 == ds]
        st = flipstats(rs, ci)
        sub = rows6 if ds == "all" else {k: v for k, v in rows6.items() if k[1] == ds}
        lo, nu = landing(sub, ci)
        f = (lambda s: f"\\textbf{{{s}}}") if ds == "all" else (lambda s: s)
        tag = "\\textbf{pooled}" if ds == "all" else DSN[ds]
        pct, dd = f"{st['pct']:.0f}", sg(st["d"], 2)
        pfc, pfw = f"{st['pfc']:.0f}", f"{st['pfw']:.0f}"
        lnd, chc = f"{lo:.0f}", f"{nu:.0f}"
        lead = cname if ds == "mmstar" else ""
        lines.append(f"{lead} & {tag} & {f(pct)} & {f(st['bf'])} & {f(dd)} & "
                     f"{f(pfc)} & {f(pfw)} & {f(lnd)} & {f(chc)} \\\\")
    if ci == 0:
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular*}"]
w("main_tab2_flip_anatomy.tex", "\n".join(lines))

# ============ MAIN 1: accuracy, models x (dataset x condition)  [replaces the tall figure]
cols = "l" + "rrr" * len(DATASETS)
lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}" + cols + r"@{}}", r"\toprule",
         " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{DSN[d]}}}" for d in DATASETS) + r" \\",
         " ".join(f"\\cmidrule(lr){{{2+3*i}-{4+3*i}}}" for i in range(len(DATASETS))),
         "Model & " + " & ".join([r"Base & $\Delta$Gen. & $\Delta$Prompt"] * len(DATASETS)) + r" \\",
         r"\midrule"]
agg = {ds: {"n": 0, "b": 0.0, "g": 0.0, "p": 0.0} for ds in DATASETS}
ROWS = {}
for cm, name in CORE.items():
    cells = []
    for ds in DATASETS:
        rs = core.get((cm, ds), [])
        if not rs:
            cells += ["--", "--", "--"]
            continue
        b = np.mean([gt == bb for gt, bb, g, p in rs])
        ga = np.mean([gt == g for gt, bb, g, p in rs if g is not None])
        pa = np.mean([gt == p for gt, bb, g, p in rs if p is not None])
        pg = mcnemar([(gt == g, gt == bb) for gt, bb, g, p in rs if g is not None])
        cells += [f"{100*b:.1f}", sg(100*(ga-b)), sg(100*(pa-b))]
        n = len(rs)
        agg[ds]["n"] += n; agg[ds]["b"] += b * n
        agg[ds]["g"] += ga * n; agg[ds]["p"] += pa * n
    ROWS[name] = f"{name} & " + " & ".join(cells) + r" \\"
cells = []
for ds in DATASETS:
    a = agg[ds]
    b, g, p = a["b"] / a["n"], a["g"] / a["n"], a["p"] / a["n"]
    cells += [f"\\textbf{{{100*b:.1f}}}", f"\\textbf{{{sg(100*(g-b))}}}",
              f"\\textbf{{{sg(100*(p-b))}}}"]
# the pooled row covers the eight small (2B-12B) models only; it closes their group (see below)
POOLED = r"\textbf{All small models} & " + " & ".join(cells) + r" \\"

# ---- the two large models (InternVL3-14B, Qwen2.5-VL-32B); listed in their own group, not pooled ----
# MMStar: first 600 items; MathVista and MMMU: full sets (4-bit NF4 language model).
# Same scoring as the rows above (base over parsed base letters; each condition over its parsed
# letters), same rounding, and, like every other row of this table, no significance marks in the
# cells (significance is stated in the caption). McNemar p-values are printed for the caption.
LARGE_STATS = {}
for cm, name in LARGE.items():
    cells = []
    for ds in DATASETS:
        f = os.path.join(BASE, f"core_{cm}_{ds}", "freerun.jsonl")
        if not os.path.exists(f):
            cells += ["--"] * 3
            continue
        R = [json.loads(l) for l in open(f)]
        rs = [(r["gt"], r["base"].get("letter"), r["gen_ko"].get("letter"), r["prompt_ko"].get("letter"))
              for r in R if "error" not in r and r["base"].get("letter") is not None and r["gt"] is not None]
        b = np.mean([gt == bb for gt, bb, g, p in rs])
        ga = np.mean([gt == g for gt, bb, g, p in rs if g is not None])
        pa = np.mean([gt == p for gt, bb, g, p in rs if p is not None])
        pg = mcnemar([(gt == g, gt == bb) for gt, bb, g, p in rs if g is not None])
        pp = mcnemar([(gt == p, gt == bb) for gt, bb, g, p in rs if p is not None])
        LARGE_STATS[f"{name}/{ds}"] = dict(n_rows=len(R), n=len(rs), errors=sum("error" in r for r in R),
                                           base=100 * b, dgen=100 * (ga - b), dprompt=100 * (pa - b),
                                           p_gen=pg, p_prompt=pp,
                                           n_gen=sum(g is not None for _, _, g, _ in rs),
                                           n_prompt=sum(p is not None for _, _, _, p in rs))
        cells += [f"{100*b:.1f}", sg(100*(ga-b)), sg(100*(pa-b))]
    ROWS[name] = f"{name} & " + " & ".join(cells) + r" \\"
# two labelled groups: the eight small models and their pooled row, then the two large models
def group(label):
    """group label spanning the table: bold navy text"""
    return (r"\multicolumn{%d}{@{}l}{\textcolor{lwsnavy}{\textbf{%s}}} \\"
            % (1 + 3 * len(DATASETS), label))
SMALL = ["Qwen2.5-VL-3B", "Qwen2.5-VL-7B", "InternVL3-2B", "InternVL3-8B",
         "Idefics2-8B", "LLaVA-OneVision-7B", "Gemma3-4B", "Gemma3-12B"]
lines += [group(r"Small models (2B--12B)")] + [ROWS[nm] for nm in SMALL]
lines += [r"\midrule", POOLED]
lines += [r"\addlinespace[4pt]\midrule\addlinespace[5pt]"]          # rule closing the small-model group
lines += [group(r"Large models (14B--32B)")] + [ROWS[nm] for nm in LARGE.values() if nm in ROWS]
lines += [r"\bottomrule", r"\end{tabular*}"]
w("main_tab1_accuracy.tex", "\n".join(lines))
print("larger models:", json.dumps(LARGE_STATS, indent=1))

# ============================== APPENDIX 2: random-text control
NF = {v: k for k, v in HFN.items()}
lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrr@{}}", r"\toprule",
         r" & \multicolumn{2}{c}{Image knockout} & \multicolumn{2}{c}{Random-text knockout} \\",
         r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
         r"Model & Flip rate (\%) & Directionality & Flip rate (\%) & Directionality \\",
         r"\midrule"]
def randtext_summary(cm):
    """Recompute random_text_control.py's summary from its per-sample file, with the base and
    generation-blind letters re-joined from the core run in results/ (the run-time summary
    stores the letters of the core file present at run time). Same counting as random_text_control.py: the image
    reference over rows with a parsed generation-blind letter; the random-text knockout over every
    processed row (an unparsed random-text letter counts as a flip, as at run time)."""
    fj = os.path.join(BASE, "randtext_ctrl", f"{HFN[cm]}_mmstar.json")
    fl = os.path.join(BASE, "randtext_ctrl", f"{HFN[cm]}_mmstar.jsonl")
    if not os.path.exists(fj):
        return None
    rk = [k for k in json.load(open(fj)) if k.startswith("rand@")][0]
    store = {r["index"]: r for r in C.core_records(cm, "mmstar")}
    gs = {"flip": 0, "brk": 0, "fix": 0, "n": 0}
    rs_ = {"flip": 0, "brk": 0, "fix": 0, "n": 0}
    for line in open(fl):
        r = json.loads(line)
        if "error" in r or rk not in r:
            continue
        st = store.get(r["index"])
        if st is None or st["base"].get("letter") is None:
            continue
        b, g, gt = st["base"].get("letter"), st["gen_ko"].get("letter"), st["gt"]
        if g is not None:
            gs["n"] += 1
            if g != b:
                gs["flip"] += 1
                if b == gt and g != gt:
                    gs["brk"] += 1
                elif b != gt and g == gt:
                    gs["fix"] += 1
        let = r[rk]["letter"]
        rs_["n"] += 1
        if let != b:
            rs_["flip"] += 1
            if b == gt and let != gt:
                rs_["brk"] += 1
            elif b != gt and let == gt:
                rs_["fix"] += 1
    mk = lambda s: {"n": s["n"], "flip_rate": s["flip"] / max(s["n"], 1),
                    "dir": (s["brk"] - s["fix"]) / max(s["flip"], 1),
                    "brk": s["brk"], "fix": s["fix"], "flip": s["flip"]}
    return {"gen_ko_ref": mk(gs), rk: mk(rs_), "_rk": rk}


acc = {"gf": 0.0, "gd": 0.0, "rf": 0.0, "rd": 0.0, "n": 0}
RANDTEXT = {}
for cm in ALIGNED6:
    d = randtext_summary(cm)
    if d is None:
        continue
    rk = d["_rk"]
    gg, rr = d["gen_ko_ref"], d[rk]
    RANDTEXT[cm] = d
    lines.append(f"{CORE[cm]} & {100*gg['flip_rate']:.0f} & {gg['dir']:+.2f} & "
                 f"{100*rr['flip_rate']:.0f} & {rr['dir']:+.2f} \\\\")
    n = rr["n"]
    acc["gf"] += gg["flip_rate"] * n; acc["gd"] += gg["dir"] * n
    acc["rf"] += rr["flip_rate"] * n; acc["rd"] += rr["dir"] * n; acc["n"] += n
N = max(acc["n"], 1)
lines += [r"\midrule",
          f"\\textbf{{Pooled}} & \\textbf{{{100*acc['gf']/N:.0f}}} & \\textbf{{{acc['gd']/N:+.2f}}} & "
          f"\\textbf{{{100*acc['rf']/N:.0f}}} & \\textbf{{{acc['rd']/N:+.2f}}} \\\\",
          r"\bottomrule", r"\end{tabular*}"]
w("appendix_tab1_randomtext_control.tex", "\n".join(lines))

# ============================== APPENDIX 3: per-model flips
lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrrrrrr@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{Blinded during generation} & \multicolumn{3}{c}{Blinded at the prompt} \\",
         r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
         r"Model & Flips & \shortstack{P(flip $\mid$ correct)\\ / P(flip $\mid$ wrong)} & "
         r"\shortstack{Anchoring\\ratio} & Flips & "
         r"\shortstack{P(flip $\mid$ correct)\\ / P(flip $\mid$ wrong)} & "
         r"\shortstack{Anchoring\\ratio} \\", r"\midrule"]
for cm in ALIGNED6:
    rs = [x for ds in DATASETS for x in core.get((cm, ds), [])]
    fg, fp = flipstats(rs, 0), flipstats(rs, 1)
    rg = fg["pfw"] / max(fg["pfc"], 1e-9)
    rp = fp["pfw"] / max(fp["pfc"], 1e-9)
    lines.append(f"{CORE[cm]} & {fg['fl']} & {fg['pfc']:.0f} / {fg['pfw']:.0f} & "
                 f"$\\times${rg:.1f} & {fp['fl']} & {fp['pfc']:.0f} / {fp['pfw']:.0f} & "
                 f"$\\times${rp:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular*}"]
w("appendix_tab2_per_model_flips.tex", "\n".join(lines))

# ============================== APPENDIX 4: corruption sites, both datasets
SITES = ["image", "text_all", "text_last16", "text_first16", "text_rand16"]
SITEN = {"image": "Image tokens", "text_all": "All text tokens",
         "text_last16": "Last 16 text", "text_first16": "First 16 text",
         "text_rand16": "Random 16 text"}
DEPN = {"L25": "25\\%", "L50": "50\\%", "L75": "75\\%"}
NCOL = 3 + len(SITES)
lines = [r"\begin{tabular}{cll" + "r" * len(SITES) + r"}",
         r"\toprule",
         r"Dataset & Model & \shortstack[l]{Corruption\\depth} & " +
         " & ".join(SITEN[s_] for s_ in SITES) + r" \\"]
def wii_file(cm, ds):
    """Corruption-site summary file of one model and benchmark (results/where_is_image)."""
    fx = os.path.join(BASE, "where_is_image", f"{HFN[cm]}_{ds}.json")
    return fx


for di, ds in enumerate(("mmstar", "mathvista")):
    avail = [cm for cm in ALIGNED6 if os.path.exists(wii_file(cm, ds))]
    lines.append(r"\midrule")
    spine = (f"\\multirow{{{3*len(avail)}}}{{*}}"
             f"{{\\rotatebox[origin=c]{{90}}{{\\textbf{{{DSN[ds]}}}}}}}")
    for mi, cm in enumerate(avail):
        print(f"  tracing {cm:12s} {ds:9s} <- {os.path.relpath(wii_file(cm, ds), C.ROOT)}")
        d = json.load(open(wii_file(cm, ds)))["destruction"]
        for li, L in enumerate(("L25", "L50", "L75")):
            vals = " & ".join(sg(100 * d.get(f"corrupt@{L}_{s_}", float("nan")), 0, plus=False) for s_ in SITES)
            c1 = spine if (mi == 0 and li == 0) else ""
            c2 = CORE[cm] if li == 0 else ""
            lines.append(f"{c1} & {c2} & {DEPN[L]} & {vals} \\\\")
        if mi < len(avail) - 1:
            lines.append(f"\\cmidrule(l){{2-{NCOL}}}")
lines += [r"\bottomrule", r"\end{tabular}"]
w("appendix_tab3_corruption_sites.tex", "\n".join(lines))

# ============================== APPENDIX 5: MMStar categories
def pooled_categories(ds="mmstar"):
    """Pooled (dataset, category) rows over the eight core models (the 24 core runs). Filters: (rows with a 'base' entry; files >= 100 rows;
    categories >= 25 rows per model), same 'correct' flags, same McNemar statistic."""
    pooled = collections.defaultdict(list)
    for cm in CORE:
        rows = [r for r in C.core_records(cm, ds) if "base" in r]
        if len(rows) < 100:
            continue
        by_cat = collections.defaultdict(list)
        for r in rows:
            by_cat[r.get("category", "?")].append(r)
        for cat, rs in by_cat.items():
            if len(rs) >= 25:
                pooled[cat] += rs
    out = []
    for cat, allr in pooled.items():
        n = len(allr)
        acc = {c: sum(r[c]["correct"] for r in allr) / n for c in ("base", "gen_ko", "prompt_ko")}
        b01 = sum(1 for r in allr if r["base"]["correct"] and not r["gen_ko"]["correct"])
        b10 = sum(1 for r in allr if not r["base"]["correct"] and r["gen_ko"]["correct"])
        chi = (abs(b01 - b10) - 1) ** 2 / (b01 + b10) if (b01 + b10) > 0 else 0.0
        out.append(dict(dataset=ds, category=cat, n=n, gen_drop=round(acc["base"] - acc["gen_ko"], 4),
                        prompt_drop=round(acc["base"] - acc["prompt_ko"], 4), gen_chi2=round(chi, 2),
                        b01=b01, b10=b10))
    return out


cats = pooled_categories("mmstar")
CATS = cats
lines = [r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lrccc@{}}", r"\toprule",
         r"MMStar category & $n$ & \shortstack{Generation-blinded\\$\Delta$ (pp)} & "
         r"\shortstack{Prompt-blinded\\$\Delta$ (pp)} & $\chi^2$ \\", r"\midrule"]
for c in sorted(cats, key=lambda x: -x["gen_drop"]):
    # sg(-drop) prints exactly '$-$x.x' for a positive drop, as before, and stays correct if a
    # drop were ever negative (the original hard-coded the minus sign)
    lines.append(f"{esc(c['category'])} & {c['n']} & {sg(-100*c['gen_drop'])} & "
                 f"{sg(-100*c['prompt_drop'])} & {c['gen_chi2']:.1f} \\\\")
lines += [r"\bottomrule", r"\end{tabular*}"]
w("appendix_tab4_mmstar_categories.tex", "\n".join(lines))

# ============================== APPENDIX 6: lock-in depths
def lockin(dirname, cm):
    hits = collections.defaultdict(list)
    for ds in ("mmstar", "mathvista"):
        f = os.path.join(BASE, dirname, f"{HFN[cm]}_{ds}_per_sample.jsonl")
        if not os.path.exists(f):
            continue
        for line in open(f):
            r = json.loads(line)
            lens = r.get("lens", {})
            nL = len(lens)
            if nL < 10:
                continue
            for L in range(nL):
                v = lens.get(str(L))
                if v is None:
                    continue
                h = v if isinstance(v, int) else v.get("hit")
                if h is not None:
                    hits[round(L / (nL - 1), 2)].append(h)
    xs = sorted(hits)
    ys = np.array([np.mean(hits[x]) for x in xs])
    return 100 * xs[int(np.argmax(ys >= 0.9 * ys.max()))]


lines = [r"\begin{tabular}{lcc}", r"\toprule",
         r"Model & \shortstack{Lock-in depth without\\chain of thought (\%)} & "
         r"\shortstack{Lock-in depth with\\chain of thought (\%)} \\", r"\midrule"]
for cm in ALIGNED6:
    lines.append(f"{CORE[cm]} & {lockin('cot_precommit', cm):.0f} & {lockin('cot_logitlens', cm):.0f} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
# RETIRED (duplicates appendix_fig2_lockin_curves; per-model depths go in its caption)
print("lock-in depths (for the figure caption):",
      {CORE[cm]: (round(lockin("cot_precommit", cm)), round(lockin("cot_logitlens", cm)))
       for cm in ALIGNED6})

# ============================== APPENDIX 7: captioning, COCO + Flickr merged
CAPKEY = {"Qwen2.5-VL-3B": "Qwen2.5-VL-3B-Instruct", "Qwen2.5-VL-7B": "Qwen2.5-VL-7B-Instruct",
          "InternVL3-2B": "InternVL3-2B-hf", "InternVL3-8B": "InternVL3-8B-hf",
          "Idefics2-8B": "idefics2-8b", "LLaVA-OneVision-7B": "llava-onevision-qwen2-7b-ov-hf"}
CONDN = {"base": "With image", "gen_ko": "Blinded during generation",
         "prompt_ko": "Blinded at the prompt"}
# metrics: (key, higher_is_better or None for no highlight)
CAPM = [("BLEU-1", True), ("BLEU-4", True),
        ("ROUGE-L", True), ("CIDEr", True), ("CHAIR_s", False), ("CHAIR_i", False),
        ("len", None)]
CAPH = {"BLEU-1": "BLEU-1", "BLEU-4": "BLEU-4",
        "ROUGE-L": "ROUGE-L", "CIDEr": "CIDEr", "CHAIR_s": r"CHAIR$_s$",
        "CHAIR_i": r"CHAIR$_i$", "len": "Length"}
CONDS = ("base", "gen_ko", "prompt_ko")
CONDN = {"base": "With image", "gen_ko": "Generation-blinded",
         "prompt_ko": "Prompt-blinded"}
lines = [r"\begin{tabular}{cll" + "r" * len(CAPM) + r"}",
         r"\toprule",
         r"Dataset & Model & Condition & " + " & ".join(CAPH[k] for k, _ in CAPM) + r" \\"]
for dsname, fname, label in (("coco", "metrics_coco.json", "MS-COCO"),
                             ("flickr", "metrics_flickr.json", "Flickr30k")):
    path = os.path.join(BASE, "caption_pilot", fname)
    if not os.path.exists(path):
        continue
    M = json.load(open(path))
    avail = [(disp, key) for disp, key in CAPKEY.items() if key in M]
    lines.append(r"\midrule")
    spine = (f"\\multirow{{{3*len(avail)}}}{{*}}"
             f"{{\\rotatebox[origin=c]{{90}}{{\\textbf{{{label}}}}}}}")
    for mi, (disp, key) in enumerate(avail):
        # best condition per metric, within this model
        best = {}
        # the paper's table carries a dagger on a
        # CHAIR value whose condition names almost no objects (CIDEr <= 0.01) and would otherwise win
        # the bold; such values are excluded from the bold comparison (see the table caption).
        degen = {c for c in CONDS if M[key][c].get("CIDEr") is not None and M[key][c]["CIDEr"] <= 0.01}
        dagger = set()
        for k, hib in CAPM:
            if hib is None:
                continue
            vals = [(M[key][c].get(k), c) for c in CONDS if M[key][c].get(k) is not None]
            if len(vals) == len(CONDS):
                if k.startswith("CHAIR"):
                    ok = [(v, c) for v, c in vals if c not in degen]
                    best[k] = (max if hib else min)(ok)[1]
                    bv = M[key][best[k]][k]
                    dagger |= {(k, c) for v, c in vals if c in degen and (v > bv if hib else v < bv)}
                else:
                    best[k] = (max if hib else min)(vals)[1]
        for ci, cond in enumerate(CONDS):
            r = M[key][cond]
            cells = []
            for k, _ in CAPM:
                v = r.get(k)
                if v is None:
                    cells.append("--"); continue
                txt = f"{v:.2f}" if k == "CIDEr" else f"{v:.1f}"
                if (k, cond) in dagger:
                    txt += "$^\\dagger$"
                cells.append(f"\\textbf{{{txt}}}" if best.get(k) == cond else txt)
            c1 = spine if (mi == 0 and ci == 0) else ""
            c2 = disp if ci == 0 else ""
            lines.append(f"{c1} & {c2} & {CONDN[cond]} & " + " & ".join(cells) + r" \\")
        if mi < len(avail) - 1:
            lines.append(f"\\cmidrule(l){{2-{3+len(CAPM)}}}")
lines += [r"\bottomrule", r"\end{tabular}"]
w("appendix_tab5_captioning.tex", "\n".join(lines))

# ============================== APPENDIX 8: entropy response
ep = os.path.join(BASE, "entropy_summary.json")
if os.path.exists(ep):
    E = json.load(open(ep))
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Question answering (MMStar)} & "
             r"\multicolumn{3}{c}{Captioning (MS-COCO)} \\",
             r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
             r"Model & $T{=}16$ & $T{=}48$ & $T{=}128$ & $T{=}2$ & $T{=}4$ & $T{=}8$ \\",
             r"\midrule"]
    for disp in CAPKEY:
        cells = []
        for task, keys in (("mmstar", ("16", "48", "128")), ("caption", ("2", "4", "8"))):
            pm = E[task]["per_model"].get(disp, {})
            for k in keys:
                d = pm.get(k) or {}
                cells.append(sg(d["mean"], 3) if d.get("mean") is not None else "--")
        lines.append(f"{disp} & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    for label, fmt in (("Pooled", lambda d: f"\\textbf{{{sg(d['mean'], 3)}}}"),
                       (r"\quad as \% of a typical step", lambda d: f"{d['pct_of_step']:.0f}\\%")):
        cells = []
        for task, keys in (("mmstar", ("16", "48", "128")), ("caption", ("2", "4", "8"))):
            for k in keys:
                cells.append(fmt(E[task]["pooled"][k]))
        pre = r"\textbf{Pooled}" if label == "Pooled" else label
        lines.append(pre + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    w("appendix_tab6_entropy_response.tex", "\n".join(lines))

print("\nALL TABLES DONE")
