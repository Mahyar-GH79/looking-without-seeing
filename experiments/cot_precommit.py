r"""Lock-in depth without chain of thought (the comparison arm of cot_logitlens.py).

"\nAnswer:" is forced and the model generates a few tokens; the position of the answer letter is
located exactly as in the chain-of-thought arm and the token right before it is read with the
logit lens at every layer. Because the answer position lies inside the generated continuation,
early layers read at chance and no letter-prior artifact enters. A clean-format flag marks items
whose letter is emitted immediately after "Answer:".

Paper: appendix figure "Layer-wise agreement with the final answer" (without chain of thought).

Example:
    python experiments/cot_precommit.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar --n 400
"""
import argparse, json, os, sys, time, statistics
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import runner as R
import data as D
from fusion_knockout import _find_language_model
from cot_logitlens import get_norm_and_head

FORCE = "\nAnswer:"


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-new", type=int, default=12)   # short: just enough to emit the letter
    ap.add_argument("--out", default="results/cot_precommit")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, processor, itk = R.load_model(args.model, args.device)
    dtype = next(model.parameters()).dtype
    tok = processor.tokenizer
    norm, head = get_norm_and_head(model)
    nL = len(_find_language_model(model).layers)
    Ls = list(range(nL + 1))

    lens_hit = {L: 0 for L in Ls}
    per_sample = []
    n = 0; t0 = time.time()
    it = D.load(args.dataset)
    for _ in range(args.n):
        ex = next(it, None)
        if ex is None:
            break
        try:
            inp = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            plen = inp["input_ids"].shape[1]
            fids = tok(FORCE, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
            cat_ids = torch.cat([inp["input_ids"], fids], dim=1)
            extra = R.vision_kwargs(inp, cat_ids.shape[1])
            out = model.generate(input_ids=cat_ids, attention_mask=torch.ones_like(cat_ids),
                                 **extra, max_new_tokens=args.max_new, do_sample=False, **R.GEN_KWARGS)
            full_ids = out[0]
            ans_pos, letter = R.find_answer_letter_pos(tok, full_ids, plen)
            if letter is None or ans_pos is None:
                continue
            letter_ids = R.letter_token_ids(tok, full_ids[ans_pos], letters=ex.get("letters", "ABCD"))
            if letter not in letter_ids or len(letter_ids) < 2:
                continue
            # clean-format flag: is the letter the very FIRST generated token after "Answer:"?
            clean = int(ans_pos == cat_ids.shape[1])
            # logit lens at the token BEFORE the answer letter (identical to with-CoT Q5)
            kw = dict(input_ids=full_ids[:ans_pos].unsqueeze(0),
                      attention_mask=torch.ones_like(full_ids[:ans_pos].unsqueeze(0)),
                      output_hidden_states=True, use_cache=False)
            kw.update(R.vision_kwargs(inp, ans_pos))
            hs = model(**kw).hidden_states
            rec = {"index": ex.get("index", n), "committed": letter, "clean": clean,
                   "correct": int(letter == ex["answer"]), "lens": {}}
            for Li, h in enumerate(hs):
                v = h[0, -1]
                logits = head(norm(v)) if norm is not None else head(v)
                lp = torch.log_softmax(logits.float(), -1)
                opt = {L: lp[tid].item() for L, tid in letter_ids.items()}
                top = max(opt, key=opt.get)
                hit = int(top == letter)
                lens_hit[Li] += hit
                rec["lens"][Li] = hit
            per_sample.append(rec); n += 1
        except Exception as e:
            print(f"skip {type(e).__name__}: {str(e)[:70]}", flush=True); continue
        if n % 25 == 0:
            print(f"[{n}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
            try:
                json.dump({"model": args.model.split('/')[-1], "done": n, "total": args.n,
                           "elapsed_min": round((time.time()-t0)/60, 1)},
                          open(os.path.join(args.out, "_progress.json"), "w"), indent=2)
            except Exception:
                pass

    curve = [lens_hit[L]/n for L in Ls]
    fin = curve[-1]; peak = max(curve)
    depth_final = next((L for L in Ls if curve[L] >= 0.9*fin), Ls[-1])
    depth_peak = next((L for L in Ls if curve[L] >= 0.9*peak), Ls[-1])
    # per-sample lock-in (headline, robust)
    locks = []
    for r in per_sample:
        h = {int(k): v for k, v in r["lens"].items()}
        last_miss = max([L for L in Ls if h[L] == 0], default=-1)
        locks.append((last_miss + 1) / nL)
    lockin_med = statistics.median(locks) * 100 if locks else float("nan")
    lockin_mean = statistics.mean(locks) * 100 if locks else float("nan")
    clean_rate = sum(r["clean"] for r in per_sample) / max(1, len(per_sample))

    print(f"\n=== Q5-PRECOMMIT (gen-based) {args.model.split('/')[-1]} / {args.dataset}  n={n} ===")
    print(f"  clean-format (letter first token): {clean_rate:.0%}   final decodability = {fin:.3f}")
    print(f"  decision depth  final-rel={100*depth_final/nL:.0f}%  peak-rel={100*depth_peak/nL:.0f}%"
          f"  LOCK-IN med={lockin_med:.0f}% mean={lockin_mean:.0f}%")
    print(f"  curve: " + " ".join(f"{c:.2f}" for i, c in enumerate(curve) if i % max(1, nL//10) == 0))
    tag = f"{args.model.split('/')[-1]}_{args.dataset}"
    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset, "n": n, "n_layers": nL,
               "final": round(fin, 4), "peak": round(peak, 4), "clean_rate": round(clean_rate, 3),
               "depth_final_pct": round(100*depth_final/nL, 1),
               "depth_peak_pct": round(100*depth_peak/nL, 1),
               "lockin_median_pct": round(lockin_med, 1), "lockin_mean_pct": round(lockin_mean, 1),
               "lens_by_layer": {str(L): round(lens_hit[L]/n, 4) for L in Ls}},
              open(os.path.join(args.out, tag + ".json"), "w"), indent=2)
    with open(os.path.join(args.out, tag + "_per_sample.jsonl"), "w") as fh:
        for r in per_sample:
            fh.write(json.dumps(r) + "\n")
    print(f"  saved -> {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
