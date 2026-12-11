r"""Core experiment: free-running generation under the two attention knockouts.

Three conditions per item, all greedy:
    base       normal generation (the "sighted" run)
    gen_ko     generation-blinding: the generated tokens cannot attend to the image tokens, at
               every decoder layer and every decode step; the prompt is encoded normally
    prompt_ko  prompt-blinding: image attention is severed from the first text token after the
               image onward, so neither the question tokens nor the generated tokens read it

The intervention shapes the whole generated chain of thought, which is what makes answer flips
observable. The per-item records written here feed every flip-level analysis of the paper.

Paper: Table 1, Table 2, Figure 2, the survival probe, the text-corpus analyses and most
appendix tables (see README for the full map).

Output: <out>/freerun.jsonl, one record per item with gt, category, and for each condition the
extracted letter, correctness, whether the letter was forced, truncation and generation length.
The run resumes from an existing file.

Example (one model, one benchmark; the paper uses the full splits, --n 99999):
    python experiments/core_knockout.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
        --n 99999 --max-new 768 --out results/core_qwen25_7b_mmstar
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R
import data as D

BIG = 10 ** 9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="llava-hf/llava-1.5-7b-hf")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dataset", default="mmstar", choices=list(D.LOADERS))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data_iter = D.load(args.dataset, seed=args.seed)

    model, processor, image_token_id = R.load_model(args.model, args.device)
    tok = processor.tokenizer
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))

    out_path = os.path.join(args.out, "freerun.jsonl")
    done = set()
    if os.path.exists(out_path):          # resume: skip samples already written
        for line in open(out_path):
            try:
                done.add(json.loads(line)["index"])
            except Exception:
                pass
    fout = open(out_path, "a")
    t0 = time.time()
    for i in range(args.n):
        ex = next(data_iter, None)
        if ex is None:
            break
        if ex["index"] in done:
            continue
        rec = {"index": ex["index"], "gt": ex["answer"], "category": ex.get("category", "")}
        try:
            inputs = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            prompt_len = inputs["input_ids"].shape[1]
            vis_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
            last_vis = int(vis_pos.max().item())
            vp = vis_pos.to(args.device)

            conds = {
                "base": None,
                "gen_ko": (prompt_len, BIG),
                "prompt_ko": (last_vis + 1, BIG),
            }
            for cname, win in conds.items():
                if win:
                    ko.set(all_layers, win[0], win[1], vp)
                try:
                    # CoT + forced-commit both run UNDER the knockout condition
                    g = R.generate_and_extract(model, processor, inputs, args.max_new)
                finally:
                    ko.clear()
                rec[cname] = {"text": g["text"], "letter": g["letter"],
                              "correct": g["letter"] == ex["answer"], "forced": g["forced"],
                              "truncated": g["truncated"],
                              "gen_len": int(g["full_ids"].shape[0] - prompt_len)}
            rec["cot_changed"] = rec["base"]["text"] != rec["gen_ko"]["text"]
            rec["ans_changed"] = rec["base"]["letter"] != rec["gen_ko"]["letter"]
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 10 == 0:
            print(f"[{i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print("DONE")


if __name__ == "__main__":
    main()
