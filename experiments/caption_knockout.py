"""Captioning under the three conditions (the task boundary).

A plain one-sentence captioning prompt, no reasoning instruction, conditions base / gen_ko /
prompt_ko as in the core experiment. The COCO image id is stored per item so CHAIR and the
reference-overlap metrics run offline (analysis/caption_metrics.py).

Data: Karpathy test splits, MS-COCO 5k ("nlphuji/mscoco_2014_5k_test_image_text_retrieval") and
Flickr30k 1k ("nlphuji/flickr30k").

Paper: Figure 4 (task boundary), appendix caption-metric table and qualitative captions.

Example:
    python experiments/caption_knockout.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset coco --n 5000
    python experiments/caption_knockout.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset flickr --n 1000
"""
import argparse, json, os, re, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R

BIG = 10 ** 9
PROMPT = "Provide a one-sentence caption for this image."

# Mirrors runner.COT_INSTRUCTION exactly -- describe relevant parts, reason step by step,
# then commit in a fixed form -- but commits to a CAPTION instead of an option letter.
# The previous version reused COT_INSTRUCTION verbatim, so models were told to answer a
# multiple-choice question that did not exist and many emitted a bare "Answer: X".
CAPTION_INSTRUCTION = (
    "First describe the parts of the image that are relevant to the caption, "
    "then reason step by step about what the image shows, and only at the very end "
    "state your final caption on its own line in the form 'Caption: <one sentence>'."
)

CAP_RE = re.compile(r"caption\s*:\s*(.+)", re.I)


def extract_caption(text):
    """Rule-based extraction: text after the LAST 'Caption:' marker, first line only.
    No model-based judging anywhere in this pipeline."""
    hits = list(CAP_RE.finditer(text or ""))
    if not hits:
        return None
    cap = hits[-1].group(1).split("\n")[0]
    cap = cap.strip().strip('"').strip("*").strip()
    return cap or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--dataset", default="coco", choices=["coco", "flickr"])
    ap.add_argument("--mode", default="plain", choices=["plain", "cot"],
                    help="plain: bare caption prompt (paper default). cot: reason then commit.")
    ap.add_argument("--max-new", type=int, default=0, help="0 = 60 for plain, 384 for cot")
    ap.add_argument("--out", default="results/caption_pilot")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sanity", type=int, default=0,
                    help="print N raw generations and exit without writing")
    args = ap.parse_args()
    if not args.max_new:
        args.max_new = 60 if args.mode == "plain" else 384
    INSTR = None if args.mode == "plain" else CAPTION_INSTRUCTION
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]
    tag = "cocotest" if args.dataset == "coco" else "flickrtest"
    fpath = os.path.join(args.out, f"{name}_{tag}.jsonl")
    done = set()
    if os.path.exists(fpath) and not args.sanity:
        for line in open(fpath):
            try:
                done.add(json.loads(line)["cocoid"])
            except Exception:
                pass

    from datasets import load_dataset
    if args.dataset == "coco":
        ds = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval", split="test")
        idkey = "cocoid"
    else:
        ds = load_dataset("nlphuji/flickr30k", split="test")
        ds = ds.filter(lambda r: r["split"] == "test")
        idkey = "img_id"
    ds = ds.shuffle(seed=0)

    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))
    tok = processor.tokenizer

    fout = open(fpath, "a")
    t0 = time.time()
    n_done = 0
    for i in range(min(args.n, len(ds))):
        ex = ds[i]
        cid = ex[idkey]
        if cid in done:
            n_done += 1
            continue
        rec = {"cocoid": cid, "filename": ex.get("filename", str(cid))}
        try:
            inputs = R.build_inputs(processor, ex["image"], PROMPT, args.device, dtype,
                                    instruction=INSTR)
            plen = inputs["input_ids"].shape[1]
            vis = (inputs["input_ids"][0] == itk).nonzero(as_tuple=True)[0]
            last_vis = int(vis.max().item())
            vp = vis.to(args.device)
            extra = R.vision_kwargs(inputs)
            conds = {"base": None, "gen_ko": (plen, BIG), "prompt_ko": (last_vis + 1, BIG)}
            for cname, win in conds.items():
                if win:
                    ko.set(all_layers, win[0], win[1], vp)
                try:
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=args.max_new,
                                             do_sample=False, **R.GEN_KWARGS)
                    seq = out[0]
                    n_new = int(seq.shape[0] - plen)
                    raw = tok.decode(seq[plen:], skip_special_tokens=True)
                    if args.mode == "plain":
                        cap, forced = (raw.strip() or None), False
                    else:
                        cap, forced = extract_caption(raw), False
                    if cap is None and args.mode == "cot":
                        # force the commitment, exactly as the VQA arm forces "\nAnswer:"
                        fid = tok("\nCaption:", return_tensors="pt",
                                  add_special_tokens=False)["input_ids"].to(args.device)
                        cat = torch.cat([seq.unsqueeze(0), fid], dim=1)
                        with torch.no_grad():
                            out2 = model.generate(input_ids=cat,
                                                  attention_mask=torch.ones_like(cat),
                                                  **R.vision_kwargs(inputs, cat.shape[1]),
                                                  max_new_tokens=48,
                                                  do_sample=False, **R.GEN_KWARGS)
                        raw = tok.decode(out2[0][plen:], skip_special_tokens=True)
                        cap, forced = extract_caption(raw), True
                finally:
                    ko.clear()
                rec[cname] = {"caption": cap, "raw": raw.strip(), "forced": forced,
                              "n_new": n_new, "truncated": n_new >= args.max_new}
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:140]}"
        if args.sanity:
            print(f"\n----- {name} | image {cid} -----", flush=True)
            for c in ("base", "gen_ko", "prompt_ko"):
                d = rec.get(c, {})
                if not isinstance(d, dict):
                    print(f"  {c}: {rec.get('error', d)}"); continue
                print(f"  [{c}] n_new={d['n_new']} trunc={d['truncated']} forced={d['forced']}")
                print(f"     RAW: {d['raw'][:400]!r}")
                print(f"     CAP: {d['caption']!r}")
            if n_done + 1 >= args.sanity:
                print(f"\nSANITY DONE {name}  ({(time.time()-t0)/max(n_done+1,1):.1f}s per image, 3 conditions)")
                return
            n_done += 1
            continue
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        n_done += 1
        if n_done % 25 == 0:
            print(f"[{n_done}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print(f"DONE {name}: {n_done} samples -> {fpath}")


if __name__ == "__main__":
    main()
