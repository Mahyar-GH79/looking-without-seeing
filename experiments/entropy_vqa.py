"""Predictive entropy when image access is severed mid-generation (question answering).

Conditions per item: base, gen_ko (blind from the first step) and keep16 / keep48 / keep128
(delayed blinding at T = 16, 48, 128). Greedy generation with output scores; the per-step entropy
of the next-token distribution (nats, full vocabulary, 0 log 0 = 0) is stored for each
condition, so trajectories can be aligned to the blinding onset (analysis/entropy_summary.py).

Paper: Figure 5 (question-answering side), appendix entropy table and onset trajectory figure,
and the entropy tertiles of the length/entropy table.

Example:
    python experiments/entropy_vqa.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar --n 600
"""
import argparse, json, os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R
import data as D

BIG = 10 ** 9


def step_entropies(scores):
    """Per-step entropy in nats. Tokens with p=0 have logp=-inf and would give
    0*(-inf)=NaN; those terms are explicitly zeroed, which is their limit value.
    The earlier version of this function lacked the guard and produced non-finite
    entropies on ~23% of steps for hard-suppressed vocabularies."""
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
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/entropy_vqa")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]
    fpath = os.path.join(args.out, f"{name}_{args.dataset}.jsonl")
    done = set()
    if os.path.exists(fpath):
        for line in open(fpath):
            try:
                done.add(json.loads(line)["index"])
            except Exception:
                pass

    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))
    tok = processor.tokenizer
    data_iter = D.load(args.dataset, seed=0)

    fout = open(fpath, "a")
    t0 = time.time()
    for i in range(args.n):
        ex = next(data_iter, None)
        if ex is None:
            break
        if ex["index"] in done:
            continue
        rec = {"index": ex["index"], "gt": ex["answer"]}
        try:
            inputs = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            plen = inputs["input_ids"].shape[1]
            vis = (inputs["input_ids"][0] == itk).nonzero(as_tuple=True)[0]
            vp = vis.to(args.device)

            def run():
                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=args.max_new,
                                         do_sample=False, return_dict_in_generate=True,
                                         output_scores=True, **R.GEN_KWARGS)
                text = tok.decode(out.sequences[0][plen:], skip_special_tokens=True)
                return {"ent": step_entropies(out.scores), "text_tail": text[-60:]}

            rec["base"] = run()
            ko.set(all_layers, plen, BIG, vp)
            try:
                rec["gen_ko"] = run()
            finally:
                ko.clear()
            for T in (16, 48, 128):
                with ko.scheduled((lambda step, T=T: step < T), vp):
                    rec[f"keep{T}"] = run()
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {str(e)[:140]}"
        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fout.flush()
        if (i + 1) % 25 == 0:
            print(f"[{i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print(f"DONE {name}")


if __name__ == "__main__":
    main()
