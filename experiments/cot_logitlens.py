r"""Chain-of-thought effect and lock-in depth, from one generation per item.

    Post-hoc test. The letter the model commits to when "\nAnswer:" is forced immediately (no
    reasoning) is compared with the letter it gives after a full chain of thought.
    Lock-in depth. At the answer position, each layer's hidden state is passed through the model's
    own final norm and unembedding (untuned logit lens, nothing is fit) and the readout over the
    option letters is recorded per layer.

Output: <out>/<model>_<dataset>.json (summary) and <model>_<dataset>_per_sample.jsonl.

Paper: appendix figures "Accuracy change from chain-of-thought prompting" and "Layer-wise
agreement with the final answer" (with chain of thought), and the confidence baseline of the
survival probe.

Example:
    python experiments/cot_logitlens.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
        --n 400 --max-new 512 --out results/cot_logitlens
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import runner as R
import data as D
from fusion_knockout import _find_language_model


def get_norm_and_head(model):
    """Return (final_norm, lm_head) for the logit lens, across HF VLM layouts."""
    lm = None
    for path in ("model.language_model", "language_model", "model.text_model", "model"):
        obj = model; ok = True
        for p in path.split("."):
            if not hasattr(obj, p):
                ok = False; break
            obj = getattr(obj, p)
        if ok and hasattr(obj, "norm"):
            lm = obj; break
    norm = getattr(lm, "norm", None) if lm is not None else None
    head = getattr(model, "lm_head", None)
    if head is None:
        for path in ("language_model.lm_head", "model.lm_head"):
            obj = model; ok = True
            for p in path.split("."):
                if not hasattr(obj, p):
                    ok = False; break
                obj = getattr(obj, p)
            if ok:
                head = obj; break
    return norm, head


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--out", default="results/cot_logitlens")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, processor, itk = R.load_model(args.model, args.device)
    dtype = next(model.parameters()).dtype
    tok = processor.tokenizer
    norm, head = get_norm_and_head(model)
    lm = _find_language_model(model)
    nL = len(lm.layers)
    Ls = list(range(nL + 1))          # 0 = embeddings, 1..nL = after each layer

    per_sample = []
    q1_match = 0; q1_precommit_correct = 0; q1_postcot_correct = 0
    lens_hit = {L: 0 for L in Ls}      # logit-lens: was the committed letter the argmax-letter at L?
    n = 0; t0 = time.time()
    it = D.load(args.dataset)
    FORCE = "\nAnswer:"
    for _ in range(args.n):
        ex = next(it, None)
        if ex is None:
            break
        try:
            inp = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            plen = inp["input_ids"].shape[1]

            # ---- Q1a: PRECOMMIT -- force "\nAnswer:" with NO reasoning ----
            fids = tok(FORCE, return_tensors="pt", add_special_tokens=False)["input_ids"].to(args.device)
            cat_ids = torch.cat([inp["input_ids"], fids], dim=1)
            extra = R.vision_kwargs(inp, cat_ids.shape[1])
            out = model.generate(input_ids=cat_ids, attention_mask=torch.ones_like(cat_ids),
                                 **extra, max_new_tokens=4, do_sample=False, **R.GEN_KWARGS)
            _, pre_letter = R.find_answer_letter_pos(tok, out[0], plen)

            # ---- Q1b + Q5: FULL CoT ----
            g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
            post_letter = g["letter"]; ans_pos = g["ans_pos"]; full_ids = g["full_ids"]
            if post_letter is None or ans_pos is None:
                continue

            gt = ex["answer"]
            match = int(pre_letter is not None and pre_letter == post_letter)
            q1_match += match
            q1_precommit_correct += int(pre_letter == gt)
            q1_postcot_correct += int(post_letter == gt)

            # ---- Q5: logit lens at the answer position, every layer ----
            letter_ids = R.letter_token_ids(tok, full_ids[ans_pos], letters=ex.get("letters", "ABCD"))
            rec = {"index": ex.get("index", n), "gt": gt, "category": ex.get("category", "?"),
                   "precommit": pre_letter, "postcot": post_letter, "match": match,
                   "pre_correct": int(pre_letter == gt), "post_correct": int(post_letter == gt),
                   "lens": {}}
            if letter_ids and len(letter_ids) >= 2:
                kw = dict(input_ids=full_ids[:ans_pos].unsqueeze(0),
                          attention_mask=torch.ones_like(full_ids[:ans_pos].unsqueeze(0)),
                          output_hidden_states=True, use_cache=False)
                kw.update(R.vision_kwargs(inp, ans_pos))
                hs = model(**kw).hidden_states     # tuple len nL+1, each [1, seq, d]
                lids = {L: tid for L, tid in letter_ids.items()}
                for Li, h in enumerate(hs):
                    v = h[0, -1]                    # last position = the answer token's input state
                    logits = head(norm(v)) if norm is not None else head(v)
                    lp = torch.log_softmax(logits.float(), -1)
                    letter_lp = {L: lp[tid].item() for L, tid in lids.items()}
                    argmax_letter = max(letter_lp, key=letter_lp.get)
                    hit = int(argmax_letter == post_letter)     # does layer L already "know" the answer?
                    lens_hit[Li] += hit
                    rec["lens"][Li] = {"argmax": argmax_letter,
                                       "lp_committed": round(letter_lp.get(post_letter, -99), 3),
                                       "hit": hit}
            per_sample.append(rec); n += 1
        except Exception as e:
            print(f"skip {type(e).__name__}: {str(e)[:70]}", flush=True); continue
        if n % 20 == 0:
            print(f"[{n}/{args.n}] {(time.time()-t0)/60:.1f} min  match={q1_match/n:.3f}", flush=True)
            try:
                json.dump({"model": args.model.split('/')[-1], "done": n, "total": args.n,
                           "elapsed_min": round((time.time()-t0)/60, 1),
                           "q1_match_rate": round(q1_match/n, 3)},
                          open(os.path.join(args.out, "_progress.json"), "w"), indent=2)
            except Exception:
                pass

    print(f"\n=== Q1 (post-hoc CoT?) {args.model.split('/')[-1]} / {args.dataset}  n={n} ===")
    print(f"  precommit acc (no CoT) = {q1_precommit_correct/n:.3f}")
    print(f"  post-CoT  acc          = {q1_postcot_correct/n:.3f}")
    print(f"  MATCH RATE (answer fixed pre-CoT) = {q1_match/n:.3f}")
    print(f"    -> high match => CoT is post-hoc; low match => CoT changes the answer")
    print(f"\n=== Q5 (logit lens: answer decodable by layer, {nL} layers) ===")
    print(f"  {'depth%':>7} {'answer-decodable':>17}")
    for Li in Ls:
        if Li % max(1, nL // 12) == 0 or Li == nL:
            print(f"  {100*Li/nL:6.0f}% {lens_hit[Li]/n:16.3f}")
    tag = f"{args.model.split('/')[-1]}_{args.dataset}"
    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset, "n": n, "n_layers": nL,
               "q1": {"precommit_acc": round(q1_precommit_correct/n, 4),
                      "postcot_acc": round(q1_postcot_correct/n, 4),
                      "match_rate": round(q1_match/n, 4)},
               "q5_lens_by_layer": {str(L): round(lens_hit[L]/n, 4) for L in Ls}},
              open(os.path.join(args.out, tag + ".json"), "w"), indent=2)
    with open(os.path.join(args.out, tag + "_per_sample.jsonl"), "w") as fh:
        for r in per_sample:
            fh.write(json.dumps(r) + "\n")
    print(f"\n  saved -> {args.out}/{tag}.json (+ per_sample.jsonl)")


if __name__ == "__main__":
    main()
