"""Appendix tables (booktabs LaTeX) from results/numbers/appendix_numbers.json. No GPU.

One function per table (format test, path controls, halves, rotation, transplant, bands, length
and entropy tertiles, random-text survival and overlap, caption onset, fine categories, larger
models, self-consistency, KV cache, share kept per cell, family trend, lateral flips, fixed
population). Writes to outputs/tables/. The paper's tables were typeset from these files with
hand-adjusted column layout. The script prints an estimated natural width per table (one AAAI
column is 238.5 pt).

Usage:
    python analysis/make_appendix_tables.py
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("TABLES_OUT", os.path.join(HERE, "..", "outputs", "tables"))
os.makedirs(OUT, exist_ok=True)
D = json.load(open(os.path.join(HERE, "..", "results", "numbers", "appendix_numbers.json")))

DISPLAY = {"qwen25_3b": "Qwen2.5-VL-3B", "qwen25_7b": "Qwen2.5-VL-7B", "qwen25_32b": "Qwen2.5-VL-32B",
           "internvl2b": "InternVL3-2B", "internvl8b": "InternVL3-8B", "internvl14b": "InternVL3-14B",
           "idefics2_8b": "Idefics2-8B", "onevision": "LLaVA-OneVision-7B",
           "gemma3_4b": "Gemma3-4B", "gemma3_12b": "Gemma3-12B"}
ORDER8 = ["qwen25_3b", "qwen25_7b", "qwen25_32b", "internvl2b", "internvl8b", "internvl14b", "idefics2_8b", "onevision"]
ORDER6 = ["qwen25_3b", "qwen25_7b", "internvl2b", "internvl8b", "idefics2_8b", "onevision"]
ORDER10 = ["qwen25_3b", "qwen25_7b", "qwen25_32b", "internvl2b", "internvl8b", "internvl14b", "idefics2_8b",
           "onevision", "gemma3_4b", "gemma3_12b"]


# ------------------------------------------------------------------ number formatting
def sg(x, d=1):
    """signed, LaTeX minus; a value that rounds to zero prints unsigned"""
    s = f"{abs(x):.{d}f}"
    if float(s) == 0:
        return s
    return ("$-$" if x < 0 else "$+$") + s


def us(x, d=0):
    """unsigned unless negative"""
    s = f"{abs(x):.{d}f}"
    if float(s) == 0:
        return s
    return ("$-$" if x < 0 else "") + s


def pc(x, d=0):
    return us(100 * x, d)


def b(s):
    return r"\textbf{" + s + "}"


def th(*lines):
    """bold (possibly stacked) header"""
    if len(lines) == 1:
        return b(lines[0])
    return b(r"\shortstack{" + r"\\ ".join(lines) + "}")


def thousands(n):
    return f"{n:,}"


# ------------------------------------------------------------------ width estimate (Times, 8 pt)
W = dict(zip("0123456789", [500] * 10))
W.update({" ": 250, ".": 250, ",": 250, "%": 833, "+": 564, "-": 333, "[": 333, "]": 333, "(": 333, ")": 333,
          "/": 278, ":": 278, "=": 564, "<": 564, "x": 500, "−": 600, "×": 564, "&": 778, "'": 333, "|": 200,
          "–": 500, "≈": 549, "∆": 612, "$": 0, "*": 500, "~": 541, "_": 500, "^": 469, ";": 278})
UP = dict(zip("ABCDEFGHIJKLMNOPQRSTUVWXYZ", [722, 667, 667, 722, 611, 556, 722, 722, 333, 389, 722, 611, 889, 722,
                                               722, 556, 722, 667, 556, 611, 722, 722, 944, 722, 722, 611]))
LO = dict(zip("abcdefghijklmnopqrstuvwxyz", [444, 500, 444, 500, 444, 333, 500, 500, 278, 278, 500, 278, 778, 500,
                                               500, 500, 500, 333, 389, 278, 500, 500, 722, 500, 500, 444]))
W.update(UP); W.update(LO)


def text_width(s, pt=8.0):
    scale = 1.0
    if r"\textbf" in s:
        scale = 1.06
    small = 0
    m = re.search(r"\{\\scriptsize(.*?)\}", s)
    if m:
        small = text_width(m.group(1), pt * 0.75)
        s = s.replace(m.group(0), "")
    s = s.replace("$-$", "−").replace("$+$", "+").replace(r"$\times$", "×").replace(r"\%", "%").replace(r"\&", "&")
    s = s.replace(r"$\Delta$", "∆").replace("--", "–").replace(r"\,", " ")
    s = re.sub(r"\\multirow\{\d+\}\{\*\}", "", s)
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    s = s.replace("{", "").replace("}", "").replace("$", "")
    return scale * sum(W.get(ch, 550) for ch in s) * pt / 1000 + small


def cell_width(c):
    m = re.match(r"^\s*\\textbf\{\\shortstack\{(.*)\}\}\s*$", c)
    if m:
        return max(text_width(r"\textbf{" + x + "}") for x in m.group(1).split(r"\\"))
    return text_width(c)


def estimate(rows, ncol, sep):
    """rows: list of lists of cell strings (multicolumn cells skipped); sep: total gap between columns (pt)"""
    w = [0.0] * ncol
    for r in rows:
        if len(r) != ncol:
            continue
        for i, c in enumerate(r):
            if r"\multicolumn" in c:
                continue
            w[i] = max(w[i], cell_width(c))
    return sum(w) + sep * (ncol - 1)


REPORT = []


def write(name, spec_kind, ncol, header_rows, body, sep=None, width=r"\columnwidth", colspec=None, wide=False,
          notes=""):
    """spec_kind 'star' -> tabular*{width}, 'plain' -> tabular. body: list of row-lists, or str lines."""
    if sep is None:
        sep = 12.0
    gap = "" if sep == 12.0 else rf"@{{\hspace{{{sep:g}pt}}}}"
    if colspec is None:
        colspec = "l" + "".join(gap + "r" for _ in range(ncol - 1))
    if spec_kind == "star":
        head = rf"\begin{{tabular*}}{{{width}}}{{@{{\extracolsep{{\fill}}}}{colspec}@{{}}}}"
        tail = r"\end{tabular*}"
    else:
        head = rf"\begin{{tabular}}{{@{{}}{colspec}@{{}}}}"
        tail = r"\end{tabular}"
    lines = [head, r"\toprule"]
    rows_for_width = []
    for h in header_rows:
        if isinstance(h, str):
            lines.append(h)
        else:
            lines.append(" & ".join(h) + r" \\")
            rows_for_width.append(h)
    lines.append(r"\midrule")
    for r in body:
        if isinstance(r, str):
            lines.append(r)
        else:
            lines.append(" & ".join(r) + r" \\")
            rows_for_width.append(r)
    lines += [r"\bottomrule", tail]
    with open(os.path.join(OUT, name), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    est = estimate(rows_for_width, ncol, sep)
    REPORT.append((name, est, wide))
    print(f"{name:32s} est. width {est:6.1f} pt @8pt{'  (WIDE)' if wide else ''}")


def bold_row(r):
    return [b(c) if c else c for c in r]


# =============================================================== 1. factorial
def t_factorial():
    F = D["factorial"]
    arms = ("mc_direct", "mc_cot", "oe_direct", "oe_cot", "cap_short", "cap_long")
    hdr = [r" & \multicolumn{2}{c}{\textbf{Multiple choice}} & \multicolumn{2}{c}{\textbf{Option-free}} & \multicolumn{2}{c}{\textbf{Caption}} \\",
           r"\cmidrule(lr){2-3} \cmidrule(lr){4-5} \cmidrule(lr){6-7}",
           [th("Model"), th("Direct"), th("CoT"), th("Direct"), th("CoT"), th("1 sent."), th("Detail")]]
    body = []
    for t in ORDER8:
        v = F["per_model"][t]
        body.append([DISPLAY[t]] + [pc(v[a]["kept"]) if a in v else "--" for a in arms])
    body.append(r"\midrule")
    g = F["groups"]
    body.append(bold_row(["2--3B (pooled)"] + [pc(g["2-3B"][a]["kept"]) for a in arms]))
    body.append(bold_row(["7--8B (pooled)"] + [pc(g["7-8B"][a]["kept"]) for a in arms]))
    body.append(bold_row(["Mean over models"] + [pc(g["all8"]["mean_of_models"][a]) for a in arms]))
    write("tab_factorial.tex", "plain", 7, hdr, body, sep=6)

    hdr = [r" & & \multicolumn{2}{c}{\textbf{MC acc.}} & \multicolumn{2}{c}{\textbf{VQA acc.}} & \multicolumn{2}{c}{\textbf{Obj.\ recall}} \\",
           r"\cmidrule(lr){3-4} \cmidrule(lr){5-6} \cmidrule(lr){7-8}",
           [th("Model"), th("$n$"), th("Direct"), th("CoT"), th("Direct"), th("CoT"), th("1 sent."), th("Detail")]]
    body = []
    for t in ORDER8:
        v = F["per_model"][t]
        body.append([DISPLAY[t], str(v["mc_direct"]["n"])] + [f"{v[a]['base']:.1f}" for a in ("mc_direct", "mc_cot", "oe_direct", "oe_cot", "cap_short")]
                    + ([f"{v['cap_long']['base']:.1f}"] if "cap_long" in v else ["--"]))
    write("tab_factorial_base.tex", "plain", 8, hdr, body, sep=4)


# =============================================================== 2. path controls
def t_pathcontrols():
    C = D["controls"]
    hdr = [[th("Model"), th("$n$"), th("Evic-", "tion"), th("Mean", "value"), th("Other", "image", "K/V"), th("Value", "zero"), th("Prompt", "blind")]]
    body = []
    for t in ORDER8:
        v = C["per_model"][t]
        body.append([DISPLAY[t], str(v["gen_ko"]["n"])] + [sg(v[c]["cost_pp"]) for c in ("gen_ko", "mv", "swap", "vz", "prompt_ko")])
    body.append(r"\midrule")
    p = C["pooled"]
    body.append(bold_row(["Pooled (8 models)", thousands(p["gen_ko"]["n"])] + [sg(p[c]["cost_pp"]) for c in ("gen_ko", "mv", "swap", "vz", "prompt_ko")]))
    write("tab_pathcontrols.tex", "star", 7, hdr, body, sep=4)


# =============================================================== 3. halves
def t_halves():
    H = D["rothalves"]["halves"]
    hdr = [[th("Model"), th("$n$"), th("All", "image", "tokens"), th("Most", "att.", "half"), th("Least", "att.", "half"), th("Prompt", "blind")]]
    body = []
    for t in ORDER6:
        v = H[t]
        body.append([DISPLAY[t], str(v["n"])] + [sg(v[c]) for c in ("gen_ko", "rel_half", "irr_half", "prompt_ko")])
    body.append(r"\midrule")
    v = H["pooled"]
    body.append(bold_row(["Pooled", thousands(v["n"])] + [sg(v[c]) for c in ("gen_ko", "rel_half", "irr_half", "prompt_ko")]))
    write("tab_halves.tex", "star", 6, hdr, body, sep=6)


# =============================================================== 4. rotation
def t_rotation():
    R = D["rothalves"]["rotation"]
    hdr = [r" & & \multicolumn{4}{c}{\textbf{Options rotated}} & \textbf{Original} \\",
           r"\cmidrule(lr){3-6} \cmidrule(lr){7-7}",
           [th("Model"), th("$n$"), th("Base"), th(r"$\Delta$Gen."), th(r"$\Delta$Prompt"), th("Kept"), th("Kept")]]
    body = []
    for t in ORDER6:
        v = R[t]
        body.append([DISPLAY[t], str(v["n"]), f"{v['base']:.1f}", sg(v["dgen"]), sg(v["dprompt"]), pc(v["kept_rot"]), pc(v["kept_orig"])])
    body.append(r"\midrule")
    v = R["pooled"]
    body.append(bold_row(["Pooled", thousands(v["n"]), f"{v['base']:.1f}", sg(v["dgen"]), sg(v["dprompt"]), pc(v["kept_rot"]), pc(v["kept_orig"])]))
    body.append(["\\quad 95\\% CI", "", "", "", "", f"{{\\scriptsize[{pc(v['ci_rot'][0])}, {pc(v['ci_rot'][1])}]}}", f"{{\\scriptsize[{pc(v['ci_orig'][0])}, {pc(v['ci_orig'][1])}]}}"])
    write("tab_rotation.tex", "plain", 7, hdr, body, sep=4)


# =============================================================== 5. transplant
def t_transplant():
    T = D["transplant"]
    fc = lambda x: f"{100*x['follow']:.0f}/{100*x['chance']:.0f}"
    hdr = [r" & & \multicolumn{4}{c}{\textbf{Answer follows donor / chance (\%)}} & \textbf{Keep} \\",
           r"\cmidrule(lr){3-6} \cmidrule(lr){7-7}",
           [th("Model"), th("$n$"), th("Trans-", "plant"), th("+ Q", "block"), th("+ all", "block"), th("Q block", "only"), th(r"(\%)")]]
    body = []
    for t in ORDER8:
        v = T["block"][t]
        body.append([DISPLAY[t], str(v["n"]), fc(v["tp"]), fc(v["tp_blockq"]), fc(v["tp_blockall"]), fc(v["blockq"]),
                     f"{100*v['tp']['keep']:.0f}"])
    body.append(r"\midrule")
    p = T["block_pooled"]
    body.append(bold_row(["Pooled", thousands(p["tp"]["n"]), fc(p["tp"]), fc(p["tp_blockq"]), fc(p["tp_blockall"]), fc(p["blockq"]),
                          f"{100*p['tp']['keep']:.0f}"]))
    write("tab_transplant.tex", "plain", 7, hdr, body, sep=4)

    # depth comparison from the original transplant run (no blocking)
    hdr = [r" & \multicolumn{3}{c}{\textbf{50\% depth}} & \multicolumn{3}{c}{\textbf{75\% depth}} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
           [th("Model"), th("$n$"), th("Follow /", "chance"), th("Keep"), th("$n$"), th("Follow /", "chance"), th("Keep")]]
    body = []
    for t in ORDER8:
        v = T["depth"][t]
        body.append([DISPLAY[t]] + sum(([str(v[k]["n"]), fc(v[k]), f"{100*v[k]['keep']:.0f}"] for k in ("50", "75")), []))
    body.append(r"\midrule")
    v = T["depth"]["pooled"]
    body.append(bold_row(["Pooled"] + sum(([thousands(v[k]["n"]), fc(v[k]), f"{100*v[k]['keep']:.0f}"] for k in ("50", "75")), [])))
    write("tab_transplant_depth.tex", "plain", 7, hdr, body, sep=4)


# =============================================================== 6. bands
def t_bands():
    B = D["controls"]["bands"]
    hdr = [r" & & \multicolumn{3}{c}{\textbf{Generation-blind, layers}} & \\",
           r"\cmidrule(lr){3-5}",
           [th("Model"), th("$n$"), th("Early", "third"), th("Middle", "third"), th("Late", "third"), th("All", "layers")]]
    body = []
    for t in ORDER6:
        v = B[t]
        body.append([DISPLAY[t], str(v["band_early"]["n"])] + [sg(v[c]["cost_pp"]) for c in ("band_early", "band_mid", "band_late", "gen_ko_same")])
    body.append(r"\midrule")
    p = D["controls"]["pooled"]
    body.append(bold_row(["Pooled", thousands(p["band_early"]["n"])] + [sg(p[c]["cost_pp"]) for c in ("band_early", "band_mid", "band_late", "gen_ko_bandsitems")]))
    write("tab_bands.tex", "plain", 6, hdr, body, sep=6)


# =============================================================== 7. length / entropy
def t_length_entropy():
    Lg = D["core"]["length"]
    E = D["core"]["entropy"]
    hdr = [[th("Tertile"), th("Length /", "entropy"), th("$n$"), th("Flips", r"(\%)"), th("$d$"), th("Gen.", "cost"), th("Prompt", "cost"), th("Kept", r"(\%)")]]
    body = [r"\multicolumn{8}{@{}l}{\textit{(a) Base chain-of-thought length (median tokens); 6 models $\times$ 3 benchmarks}} \\"]
    for k, lab in zip(("0", "1", "2"), ("Short", "Medium", "Long")):
        v = Lg[k]
        body.append([lab, f"{v['median_len']:.0f}", thousands(v["gen"]["n"]), f"{100*v['gen']['flip']:.0f}", sg(v["gen"]["dir"], 2),
                     sg(v["gen"]["cost_pp"]), sg(v["prm"]["cost_pp"]), pc(v["kept"])])
    body.append(r"\midrule")
    body.append(r"\multicolumn{8}{@{}l}{\textit{(b) Mean per-step generation entropy (nats); MMStar, 6 models}} \\")
    for k, lab in zip(("0", "1", "2"), ("Low", "Middle", "High")):
        v = E[k]
        body.append([lab, f"{v['mean_ent']:.2f}", thousands(v["n"]), f"{100*v['flip']:.0f}", sg(v["dir"], 2),
                     sg(v["cost"]), sg(v["prompt_cost"]), pc(v["kept"])])
    write("tab_length_entropy.tex", "star", 8, hdr, body, sep=5)


# =============================================================== 8. needs-image vs random text
def t_randtext():
    S = D["randtext"]["survival"]
    hdr = [r" & \multicolumn{3}{c}{\textbf{Needs the image}} & \multicolumn{3}{c}{\textbf{Does not need it}} & \multicolumn{3}{c}{\textbf{Excess loss of image-dependent answers (pp)}} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
           [th("Model"), th("$n$"), th("Gen.-blind"), th("Random text"), th("$n$"), th("Gen.-blind"), th("Random text"),
            th("Gen.-blind"), th("Random text"), th("Difference [95\\% CI]")]]
    body = []
    row = lambda v: [str(v["n_need"]) if v["n_need"] < 1000 else thousands(v["n_need"]), f"{v['need_gen']:.0f}", f"{v['need_rnd']:.0f}",
                     thousands(v["n_free"]), f"{v['free_gen']:.0f}", f"{v['free_rnd']:.0f}", sg(v["gap_gen"]), sg(v["gap_rnd"]),
                     f"{sg(v['did'])} [{sg(v['lo'])}, {sg(v['hi'])}]"]
    for t in ORDER6:
        body.append([DISPLAY[t]] + row(S[t]))
    body.append(r"\midrule")
    body.append(bold_row(["Pooled (6 models)"] + row(S["pooled"])))
    write("tab_randtext_survival.tex", "plain", 10, hdr, body, sep=8, wide=True)

    O = D["randtext"]["overlap"]
    hdr = [r" & & \multicolumn{2}{c}{\textbf{Flip rate}} & \multicolumn{2}{c}{\textbf{P(rand.\ flip)}} & \\",
           r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
           [th("Model"), th("$n$"), th("Image"), th("Rand.", "text"), th(r"$\mid$~image", "flip"), th(r"$\mid$~no", "image", "flip"), th("Same", "option")]]
    body = []
    for t in ORDER6:
        v = O[t]
        body.append([DISPLAY[t], thousands(v["n"]), pc(v["p_img"]), pc(v["p_rnd"]), pc(v["p_r_given_i"]), pc(v["p_r_given_noti"]), pc(v["same_dest"])])
    body.append(r"\midrule")
    v = O["pooled"]
    body.append(bold_row(["Pooled", thousands(v["n"]), pc(v["p_img"]), pc(v["p_rnd"]), pc(v["p_r_given_i"]), pc(v["p_r_given_noti"]), pc(v["same_dest"])]))
    write("tab_randtext_overlap.tex", "plain", 7, hdr, body, sep=4)


# =============================================================== 9. caption onset
def t_caption_onset():
    C = D["caption_onset"]
    conds = ("base", "keep8", "keep4", "keep2", "gen_ko")
    hdr = [r" & & & \multicolumn{4}{c}{\textbf{Caption tokens seen before blinding}} \\",
           r"\cmidrule(lr){4-7}",
           [th("Model"), th("Metric"), th("Sighted"), th("$T{=}8$"), th("$T{=}4$"), th("$T{=}2$"), th("$T{=}0$")]]
    body = []
    for i, t in enumerate(ORDER6):
        v = C[t]
        body.append([r"\multirow{2}{*}{" + DISPLAY[t] + "}", "CIDEr"] + [f"{v[c]['cider']:.2f}" for c in conds])
        body.append(["", r"CHAIR$_s$ (\%)"] + [f"{v[c]['chair_s']:.1f}" for c in conds])
        if i < len(ORDER6) - 1:
            body.append(r"\addlinespace[2pt]")
    write("tab_caption_onset.tex", "plain", 7, hdr, body, sep=5)


# =============================================================== 10. MMStar fine categories
L2NAME = {"geography & earth science & agriculture": "geography, earth sci., agric.",
          "electronics & energy & mechanical eng.": "electronics, energy, mech.\\ eng.",
          "biology & chemistry & physics": "biology, chemistry, physics",
          "numeric commonsense and calculation": "numeric commonsense \\& calc.",
          "cross-instance attribute reasoning": "cross-instance attribute reas.",
          "cross-instance relation reasoning": "cross-instance relation reas."}


def pfmt(p):
    if p < 0.001:
        return "$<$0.001"
    if p < 0.01:
        return f"{p:.3f}"
    return f"{p:.2f}"


def t_finecats():
    L2 = D["core"]["l2"]
    hdr = [[th("MMStar category"), th("$n$"), th("Gen.", "blind", "cost"), th("$p$"), th("Prompt", "blind", "cost")]]
    body = []
    by = {}
    for k, v in L2.items():
        by.setdefault(v["l1"], []).append((k, v))
    first = True
    for l1 in sorted(by):
        if not first:
            body.append(r"\addlinespace[2pt]")
        first = False
        # category rows: bold navy on a light navy band (colors defined in the appendix preamble)
        body.append(r"\rowcolor{catrow}[0pt][0pt]\multicolumn{5}{@{}l@{}}{\textcolor{catnavy}{\textbf{" + l1.replace("&", r"\&").capitalize() + r"}}} \\")
        for k, v in by[l1]:
            name = L2NAME.get(k, k.replace("&", r"\&"))
            body.append([r"\quad " + name, str(v["n"]), sg(v["gen"]["cost_pp"]), pfmt(v["mcnemar_p"]), sg(v["prm"]["cost_pp"])])
    write("tab_finecats.tex", "star", 5, hdr, body, sep=6)


# =============================================================== 11. larger models
def t_larger():
    """App. F: the two larger models on all three benchmarks, next to the six 2B-8B models pooled.
    MMStar uses the first 600 items for the larger models; MathVista and MMMU use the full sets."""
    S = D["core"]["scale_bench"]
    bench = (("mmstar", "MMStar"), ("mathvista", "MathVista"), ("mmmu", "MMMU"))
    cols = [(ds, c) for ds, _ in bench for c in ("internvl14b", "qwen25_32b", "six")]
    bf = lambda a: f"{100*a['brk']/(a['brk']+a['fix']):.0f}:{100*a['fix']/(a['brk']+a['fix']):.0f}"
    kept = lambda v: 1 - v["dgen"] / v["dprompt"]
    hdr = [" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{\textbf{{{nm}}}}}" for _, nm in bench) + r" \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-10}",
           [""] + [th("14B"), th("32B"), th("2B--8B")] * 3]
    rows = [("Items", [thousands(S[d][c]["n"]) for d, c in cols]),
            (r"Sighted accuracy (\%)", [f"{S[d][c]['base']:.1f}" for d, c in cols]),
            ("Gen.-blind cost (pp)", [us(-S[d][c]["dgen"], 1) for d, c in cols]),
            ("Prompt-blind cost (pp)", [us(-S[d][c]["dprompt"], 1) for d, c in cols]),
            (r"Gain kept at the prompt (\%)", [pc(kept(S[d][c])) for d, c in cols]),
            (r"Gen.-blind flip rate (\%)", [f"{100*S[d][c]['gen']['flip']:.0f}" for d, c in cols]),
            ("Break:fix, gen.-blind", [bf(S[d][c]["gen"]) for d, c in cols]),
            ("Break:fix, prompt-blind", [bf(S[d][c]["prm"]) for d, c in cols]),
            ("Anchoring, gen.-blind", [r"$\times$" + f"{S[d][c]['gen']['anchor']:.1f}" for d, c in cols]),
            ("Anchoring, prompt-blind", [r"$\times$" + f"{S[d][c]['prm']['anchor']:.1f}" for d, c in cols])]
    body = [[lab] + v for lab, v in rows]
    write("tab_larger.tex", "star", 10, hdr, body, sep=6, width=r"\textwidth", wide=True)


# =============================================================== 12. self-consistency
def t_selfconsistency():
    S = D["controls"]["selective"]
    ms = ("internvl2b", "qwen25_3b")
    hdr = [r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{DISPLAY[m]}}}}}" for m in ms) + r" \\",
           r" & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\footnotesize $n$={S[m]['n']}, coverage {100*S[m]['coverage']:.0f}\%}}" for m in ms) + r" \\",
           r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
           [th("Selection score"), th("Extra", "passes"), th("Gain at", "coverage"), th("AURC", "gain"), th("Gain at", "coverage"), th("AURC", "gain")]]
    rows = [("Survival probe", "1", "survival"), ("SC, 1 sample", "1", "sc1"),
            ("SC, 3 samples", "3", "sc3"), ("Survival + SC-1", "2", "survival+sc1")]
    body = []
    for lab, k, key in rows:
        body.append([lab, k] + sum(([sg(S[m][key]["gain"]), sg(S[m][key]["aurc"])] for m in ms), []))
    write("tab_selfconsistency.tex", "plain", 6, hdr, body, sep=5)


# =============================================================== 13. KV cache
def t_kvcache():
    K = D["randtext"]["kv"]
    C = D["controls"]
    hdr = [r" & & & \multicolumn{2}{c}{\textbf{Image share of KV (\%)}} & \multicolumn{2}{c}{\textbf{Eviction cost (pp)}} \\",
           r"\cmidrule(lr){4-5} \cmidrule(lr){6-7}",
           [th("Model"), th("$n$"), th("Image", "tokens"), th("Mean"), th("Med."), th("Same", "items"), th("Ctrl.", "subset")]]
    body = []
    for t in ORDER6:
        v = K[t]
        body.append([DISPLAY[t], thousands(v["n"]), thousands(int(v["img_median"])), pc(v["share_mean"]), pc(v["share_median"]),
                     sg(v["cost_core"]["cost_pp"]), sg(C["per_model"][t]["gen_ko"]["cost_pp"])])
    body.append(r"\midrule")
    v = K["pooled"]
    body.append(bold_row(["Pooled", thousands(v["n"]), "", pc(v["share_mean"]), pc(v["share_median"]),
                          sg(v["cost_core"]["cost_pp"]), sg(C["pooled"]["gen_ko_core6"]["cost_pp"])]))
    write("tab_kvcache.tex", "plain", 7, hdr, body, sep=5)


# =============================================================== 14. share kept per cell + family trend
def t_cells():
    C = D["cells"]["cells"]
    P = D["cells"]["pooled"]
    bench = ("mmstar", "mmmu", "mathvista")
    cell = lambda v: f"{pc(v['kept'])}\\,{{\\scriptsize[{pc(v['lo'])}, {pc(v['hi'])}]}}"
    hdr = [[th("Model"), th("MMStar"), th("MMMU"), th("MathVista")]]
    body = []
    for t in ORDER10:
        body.append([DISPLAY[t]] + [cell(C[f"{t}/{bb}"]) if f"{t}/{bb}" in C else "--" for bb in bench])
    body.append(r"\midrule")
    body.append(bold_row(["All models"] + [cell(P[f"ALL/{bb}"]) for bb in bench]))
    v = P["ALL/all"]
    body.append(r"\textbf{All, 3 benchmarks} & \multicolumn{3}{c}{\textbf{" + cell(v) + rf" ($n$ = {thousands(v['n'])})" + r"}} \\")
    write("tab_sharekept_cells.tex", "star", 4, hdr, body, sep=6)

    Fm = D["core"]["family"]
    hdr = [[th("Model"), th("$n$"), th("Sighted", r"acc. (\%)"), th("Flip", r"rate (\%)"), th("$d$"), th("Cost", "(pp)"), th("Anchor-", "ing")]]
    body = []
    for i, (s, l) in enumerate((("qwen25_3b", "qwen25_7b"), ("internvl2b", "internvl8b"), ("gemma3_4b", "gemma3_12b"))):
        if i:
            body.append(r"\addlinespace[2pt]")
        for t in (s, l):
            v = Fm[t]
            body.append([DISPLAY[t], thousands(v["n"]), f"{v['base_acc']:.1f}", f"{100*v['flip']:.0f}", sg(v["dir"], 2), sg(v["cost_pp"]),
                         r"$\times$" + f"{v['anchor']:.1f}"])
    write("tab_family_trend.tex", "star", 7, hdr, body, sep=5)


# =============================================================== 15. lateral flips + fixed population
def t_lateral():
    Lt = D["core"]["lateral"]
    hdr = [r" & & \multicolumn{2}{c}{\textbf{Lateral flips (\%)}} \\",
           r"\cmidrule(lr){3-4}",
           [th("MMStar category"), th("$n$"), th("of items"), th("of flips")]]
    body = []
    for k, v in sorted(((k, v) for k, v in Lt.items() if k != "all"), key=lambda kv: -kv[1]["lateral"] / kv[1]["n"]):
        body.append([k.replace("&", r"\&").capitalize(), thousands(v["n"]), f"{100*v['lateral']/v['n']:.1f}", f"{100*v['lateral']/v['flips']:.0f}"])
    body.append(r"\midrule")
    v = Lt["all"]
    body.append(bold_row(["All", thousands(v["n"]), f"{100*v['lateral']/v['n']:.1f}", f"{100*v['lateral']/v['flips']:.0f}"]))
    write("tab_lateral.tex", "plain", 4, hdr, body, sep=10)

    Pp = D["core"]["population"]["fixed"]   # corrected runs, as in Table 1 (camera-ready)
    DSN = {"mmstar": "MMStar", "mathvista": "MathVista", "mmmu": "MMMU"}
    hdr = [r" & \multicolumn{3}{c}{\textbf{Valid outputs (Table 1)}} & \multicolumn{3}{c}{\textbf{Fixed population}} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7}",
           [th("Benchmark"), th("Base"), th(r"$\Delta$Gen."), th(r"$\Delta$Prompt"), th("Base"), th(r"$\Delta$Gen."), th(r"$\Delta$Prompt")]]
    body = []
    for ds in ("mmstar", "mathvista", "mmmu"):
        x = Pp[ds]
        body.append([DSN[ds], f"{x['table1']['base']:.1f}", sg(x["table1"]["dgen"]), sg(x["table1"]["dprompt"]),
                     f"{x['fixedpop']['base']:.1f}", sg(x["fixedpop"]["dgen"]), sg(x["fixedpop"]["dprompt"])])
    body.append(r"\midrule")
    mx = [max(Pp[ds]["max_abs_change"][i] for ds in Pp) for i in range(3)]
    body.append([r"Largest cell change", "", "", "", f"{mx[0]:.1f}", f"{mx[1]:.1f}", f"{mx[2]:.1f}"])
    write("tab_population.tex", "plain", 7, hdr, body, sep=6)


if __name__ == "__main__":
    for f in (t_factorial, t_pathcontrols, t_halves, t_rotation, t_transplant, t_bands, t_length_entropy, t_randtext,
              t_caption_onset, t_finecats, t_larger, t_selfconsistency, t_kvcache, t_cells, t_lateral):
        f()
    over = [(n, w) for n, w, wide in REPORT if not wide and w > 236]
    print("over one column:", over or "none")
