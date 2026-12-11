"""Caption metrics, pure Python (CPU only, needs full caption outputs; no external scorer).

Per model and condition (base / gen_ko / prompt_ko), against the five Karpathy references:
BLEU-1..4 (corpus level, brevity penalty), ROUGE-L (F), CIDEr (TF-IDF n-gram cosine, n = 1..4),
CHAIR_s / CHAIR_i (src/chair.py), the rate of statements of missing image access, and mean
caption length.

Output: results/caption_pilot/metrics_coco.json and metrics_flickr.json (shipped in this
repository), read by make_tables.py and the task-boundary figure.

Usage:
    python analysis/caption_metrics.py --dataset coco
    python analysis/caption_metrics.py --dataset flickr
"""
import argparse, collections, json, math, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from blindness import acknowledges_blindness
TOK = re.compile(r"[a-z0-9]+")


def toks(s):
    return TOK.findall(s.lower())


def ngrams(t, n):
    return collections.Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def corpus_bleu(cands, refs_list, N=4):
    """returns [BLEU-1, ..., BLEU-N] corpus-level with brevity penalty."""
    p_num = [0] * N; p_den = [0] * N; c_len = 0; r_len = 0
    for c, refs in zip(cands, refs_list):
        ct = toks(c); rts = [toks(r) for r in refs]
        c_len += len(ct)
        r_len += min((abs(len(rt) - len(ct)), len(rt)) for rt in rts)[1]
        for n in range(1, N + 1):
            cn = ngrams(ct, n)
            maxr = collections.Counter()
            for rt in rts:
                rn = ngrams(rt, n)
                for g, v in rn.items():
                    maxr[g] = max(maxr[g], v)
            p_num[n - 1] += sum(min(v, maxr[g]) for g, v in cn.items())
            p_den[n - 1] += max(sum(cn.values()), 1)
    bp = 1.0 if c_len > r_len else math.exp(1 - r_len / max(c_len, 1))
    out = []
    for n in range(1, N + 1):
        ps = [p_num[i] / p_den[i] if p_den[i] else 0 for i in range(n)]
        if min(ps) > 0:
            out.append(bp * math.exp(sum(math.log(p) for p in ps) / n))
        else:
            out.append(0.0)
    return out


def rouge_l(cands, refs_list):
    def lcs(a, b):
        dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
        for i in range(len(a)):
            for j in range(len(b)):
                dp[i + 1][j + 1] = dp[i][j] + 1 if a[i] == b[j] else max(dp[i][j + 1], dp[i + 1][j])
        return dp[-1][-1]
    fs = []
    for c, refs in zip(cands, refs_list):
        ct = toks(c)
        best = 0
        for r in refs:
            rt = toks(r)
            l = lcs(ct, rt)
            p = l / max(len(ct), 1); rc = l / max(len(rt), 1)
            f = 2 * p * rc / max(p + rc, 1e-9)
            best = max(best, f)
        fs.append(best)
    return sum(fs) / max(len(fs), 1)


def cider(cands, refs_list, N=4):
    """standard CIDEr: TF-IDF weighted n-gram cosine, averaged over n=1..4, x10."""
    df = collections.Counter()
    for refs in refs_list:
        seen = set()
        for r in refs:
            for n in range(1, N + 1):
                seen |= set(ngrams(toks(r), n))
        df.update(seen)
    M = len(refs_list)
    def tfidf(t, n):
        cn = ngrams(t, n); L = max(sum(cn.values()), 1)
        return {g: (v / L) * math.log(M / max(df[g], 1)) for g, v in cn.items()}
    def cos(a, b):
        num = sum(v * b.get(g, 0) for g, v in a.items())
        na = math.sqrt(sum(v * v for v in a.values())); nb = math.sqrt(sum(v * v for v in b.values()))
        return num / max(na * nb, 1e-9)
    scores = []
    for c, refs in zip(cands, refs_list):
        ct = toks(c)
        s = 0
        for n in range(1, N + 1):
            vc = tfidf(ct, n)
            s += sum(cos(vc, tfidf(toks(r), n)) for r in refs) / len(refs)
        scores.append(10.0 * s / N)
    return sum(scores) / max(len(scores), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/caption_pilot")
    ap.add_argument("--dataset", default="coco", choices=["coco", "flickr"])
    args = ap.parse_args()
    from datasets import load_dataset
    if args.dataset == "coco":
        ds = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval", split="test")
        refs_by_id = {r["cocoid"]: r["caption"] for r in ds}
        TAG, USE_CHAIR = "cocotest", True
    else:
        ds = load_dataset("nlphuji/flickr30k", split="test")
        ds = ds.filter(lambda r: r["split"] == "test")
        refs_by_id = {r["img_id"]: r["caption"] for r in ds}
        TAG, USE_CHAIR = "flickrtest", False

    chair = None
    if USE_CHAIR:
        try:
            from chair import Chair
            chair = Chair()
        except Exception as e:
            print(f"[warn] CHAIR unavailable: {e}")

    import glob
    summary = {}
    for f in sorted(glob.glob(os.path.join(args.dir, f"*_{TAG}.jsonl"))):
        model = os.path.basename(f).replace(f"_{TAG}.jsonl", "")
        rows = [json.loads(l) for l in open(f)]
        rows = [r for r in rows if "error" not in r and r["cocoid"] in refs_by_id]
        summary[model] = {}
        for cond in ("base", "gen_ko", "prompt_ko"):
            def _cap(v):
                return v.get("caption") if isinstance(v, dict) else v
            cands = [_cap(r[cond]) for r in rows if _cap(r.get(cond))]
            ids = [r["cocoid"] for r in rows if _cap(r.get(cond))]
            refs = [refs_by_id[i] for i in ids]
            bleu = corpus_bleu(cands, refs)
            rec = {"n": len(cands),
                   **{f"BLEU-{i+1}": round(100 * b, 2) for i, b in enumerate(bleu)},
                   "ROUGE-L": round(100 * rouge_l(cands, refs), 2),
                   "CIDEr": round(cider(cands, refs), 2),
                   "len": round(sum(len(toks(c)) for c in cands) / max(len(cands), 1), 1),
                   "blind_ack": round(100 * sum(acknowledges_blindness(c)
                                                for c in cands) / max(len(cands), 1), 2)}
            if chair is not None:
                recs = [chair.score_caption(c, i) for c, i in zip(cands, ids)]
                agg = chair.aggregate(recs)
                rec["CHAIR_s"] = round(100 * agg.get("chair_s", agg.get("CHAIR_s", 0)), 2)
                rec["CHAIR_i"] = round(100 * agg.get("chair_i", agg.get("CHAIR_i", 0)), 2)
            summary[model][cond] = rec
            print(model, cond, rec)
    out = os.path.join(args.dir, f"metrics_{args.dataset}.json")
    json.dump(summary, open(out, "w"), indent=2)
    print("saved", out)


if __name__ == "__main__":
    main()
