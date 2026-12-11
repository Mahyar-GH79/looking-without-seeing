"""Make the compact result files shipped in results/ from a directory of full experiment outputs.

Full runs store every generated text (chains of thought, captions), which makes them large. Every
table and figure of the paper except the format test (Table 3), the caption-quality numbers and the
qualitative examples can be recomputed from much smaller per-sample records, and this script writes
exactly those:

  * core runs (core_<tag>_<dataset>/freerun.jsonl): generated texts are dropped and replaced by the
    few text-derived features the text-corpus analyses need (src/text_features.py), so the
    confabulation and divergence results still regenerate;
  * every other per-sample file: long text fields (text, text_tail, raw, caption, answer) are
    dropped; letters, correctness flags, per-step entropies and logit-lens readouts are kept as is;
  * attention trajectories: the per-run summaries are kept, the per-step attention maps are reduced
    to the image-token count each figure needs;
  * captioning: only the aggregated metric files (metrics_*.json, from analysis/caption_metrics.py);
  * aggregated JSON files (entropy_summary.json, numbers/*.json) are copied unchanged.

Usage:
    python analysis/compact_results.py --src results_full --dst results
"""
import argparse, glob, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

TEXT_KEYS = {"text", "text_tail", "raw", "caption"}     # always free text
LONG_KEYS = {"answer"}                                    # free text when longer than a letter or word


def _is_text(k, v):
    return k in TEXT_KEYS or (k in LONG_KEYS and isinstance(v, str) and len(v) > 8)


def strip_text(o):
    """Recursively drop long free-text fields from a record."""
    if isinstance(o, dict):
        return {k: strip_text(v) for k, v in o.items() if not _is_text(k, v)}
    if isinstance(o, list):
        return [strip_text(v) for v in o]
    return o


def compact_core(r):
    """Core record without texts, with the text-derived features precomputed."""
    import text_features as TF
    if "base" in r and "gen_ko" in r and "prompt_ko" in r and isinstance(r["base"], dict):
        tf = TF.of_record(r)
        r = strip_text(r)
        r["text_features"] = tf
        return r
    return strip_text(r)


def lens_compact(r):
    """Logit-lens record without generated text and without the per-layer argmax letter, which no
    analysis reads (the agreement flag "hit" and the committed-letter log-probability are kept)."""
    r = strip_text(r)
    for v in (r.get("lens") or {}).values():
        if isinstance(v, dict):
            v.pop("argmax", None)
    return r


def steps_nimg(r):
    """Per-step attention record reduced to what the figures read (sample index, image-token count)."""
    return {k: r[k] for k in ("index", "n_img") if k in r}


def write_jsonl(src, dst, fn):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    n = 0
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            fo.write(json.dumps(fn(r), separators=(",", ":")) + "\n")
            n += 1
    return n


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)


def compact_dir(src_dir, dst_dir, kind):
    """Compact one experiment directory. kind: core | generic | lens | attn | caption_metrics | copy."""
    for f in sorted(glob.glob(os.path.join(src_dir, "*"))):
        b = os.path.basename(f)
        if os.path.isdir(f) or b.startswith("_") or b.endswith((".log", ".bak")) or ".bak" in b:
            continue
        out = os.path.join(dst_dir, b)
        if kind == "caption_metrics":
            if b.startswith("metrics_") and b.endswith(".json"):
                copy(f, out)
        elif b.endswith(".json"):
            copy(f, out)
        elif b.endswith(".jsonl"):
            if kind == "core":
                write_jsonl(f, out, compact_core)
            elif kind == "attn" and b.endswith("_steps.jsonl"):
                write_jsonl(f, out, steps_nimg)
            elif kind == "lens":
                write_jsonl(f, out, lens_compact)
            else:
                write_jsonl(f, out, strip_text)


# experiment directory -> how it is compacted (the names experiments/*.py write to by default)
LAYOUT = {
    "randtext_ctrl": "generic", "delayed_blind": "generic",
    "path_controls": "generic", "option_rotation": "generic", "where_is_image": "generic",
    "layer_profile": "generic", "transplant": "generic", "transplant_block": "generic",
    "cot_logitlens": "lens", "cot_precommit": "lens", "entropy_vqa": "generic",
    "caption_entropy": "generic", "attn_traj": "attn", "caption_pilot": "caption_metrics",
    "numbers": "copy",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with full experiment outputs")
    ap.add_argument("--dst", required=True, help="directory for the compact files")
    a = ap.parse_args()
    for d in sorted(os.listdir(a.src)):
        s = os.path.join(a.src, d)
        if os.path.isdir(s) and d.startswith("core_"):
            compact_dir(s, os.path.join(a.dst, d), "core")
        elif os.path.isdir(s) and d in LAYOUT:
            compact_dir(s, os.path.join(a.dst, d), LAYOUT[d])
        elif os.path.isfile(s) and d.endswith(".json"):
            copy(s, os.path.join(a.dst, d))
    print("compact results written to", a.dst)


if __name__ == "__main__":
    main()
