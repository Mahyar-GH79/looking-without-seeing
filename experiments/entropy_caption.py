"""Predictive entropy when image access is severed mid-caption (captioning side of Figure 5).

The captioning counterpart of entropy_vqa.py, in the regime where generation-time image access
demonstrably matters. Captions are short, so onsets are T in {2, 4, 8}. Entropy is computed
NaN-safely (suppressed tokens have log-probability -inf; their 0 * log 0 terms are set to 0).
The captions are also stored, which gives the caption-quality-by-onset table.

Data: 500 MS-COCO Karpathy-test images per model.

Paper: Figure 5 (captioning side), appendix entropy table, onset trajectory figure, and the
caption quality by blinding onset table.

Example:
    python experiments/entropy_caption.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 500
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R

BIG = 10 ** 9
PROMPT = "Provide a one-sentence caption for this image."
KEEPS = (2, 4, 8)


def step_entropies(scores):
    """per-step entropy in nats; terms with p=0 contribute 0 (no NaN from -inf logits)."""
    out = []
    for s in scores:
        logp = F.log_softmax(s[0].float(), dim=-1)
        p = logp.exp()
        term = torch.where(p > 0, p * logp, torch.zeros_like(p))
        out.append(round(float(-term.sum()), 4))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=60)
    ap.add_argument("--out", default="results/caption_entropy")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]
    fpath = os.path.join(args.out, f"{name}_cocotest.jsonl")
    done = set()
    if os.path.exists(fpath):
        for line in open(fpath):
            try:
                done.add(json.loads(line)["cocoid"])
            except Exception:
                pass

    from datasets import load_dataset
    ds = load_dataset("nlphuji/mscoco_2014_5k_test_image_text_retrieval", split="test")
    ds = ds.shuffle(seed=0)   # same seed/order as the caption pilot

    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))
    tok = processor.tokenizer

    fout = open(fpath, "a")
    t0 = time.time()
    for i in range(min(args.n, len(ds))):
        ex = ds[i]
        cid = ex["cocoid"]
        if cid in done:
            continue
        rec = {"cocoid": cid}
        try:
            inputs = R.build_inputs(processor, ex["image"], PROMPT, args.device, dtype,
                                    instruction=None)   # plain caption prompt, no CoT
            plen = inputs["input_ids"].shape[1]
            vis = (inputs["input_ids"][0] == itk).nonzero(as_tuple=True)[0]
            vp = vis.to(args.device)

            def run():
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=args.max_new, do_sample=False,
                                         return_dict_in_generate=True, output_scores=True,
                                         **R.GEN_KWARGS)
                return {"ent": step_entropies(out.scores),
                        "text": tok.decode(out.sequences[0][plen:], skip_special_tokens=True)}

            rec["base"] = run()
            ko.set(all_layers, plen, BIG, vp)
            try:
                rec["gen_ko"] = run()
            finally:
                ko.clear()
            for T in KEEPS:
                with ko.scheduled((lambda step, T=T: step < T), vp):
                    rec[f"keep{T}"] = run()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:140]}"
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        if (i + 1) % 50 == 0:
            print(f"[{i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print(f"DONE {name}")


if __name__ == "__main__":
    main()
