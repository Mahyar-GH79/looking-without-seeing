"""Option rotation: is the prompt-secured advantage tied to where the options sit?

Each MMStar question is re-posed with its four options rotated by one slot (A->B, B->C, C->D,
D->A), so every answer moves to a different letter and position, and the three core conditions
are run on the rotated question exactly as in core_knockout.py. If the advantage were secured by
answer precomputation tied to option position, the share kept at the prompt would change.

Paper: appendix table "MMStar with options rotated by one slot".

Example:
    python experiments/option_rotation.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 300
"""
import argparse, json, os, re, sys, time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R
import data as D

BIG = 10 ** 9
LETTERS = "ABCD"
INLINE = re.compile(r"^(.*?Options:\s*)A:\s*(.*?),\s*B:\s*(.*?),\s*C:\s*(.*?),\s*D:\s*(.*?)\s*$", re.S)
LISTED = re.compile(r"^(.*?Choices:\n)\(A\) (.*?)\n\(B\) (.*?)\n\(C\) (.*?)\n\(D\) (.*?)\s*$", re.S)


def rotate(question, answer):
    """options shifted one slot down (the last wraps to A); returns (question, answer) or None"""
    for pat, fmt in ((INLINE, "{}A: {}, B: {}, C: {}, D: {}"), (LISTED, "{}(A) {}\n(B) {}\n(C) {}\n(D) {}")):
        m = pat.match(question)
        if m:
            head, opts = m.group(1), list(m.groups()[1:])
            rot = opts[-1:] + opts[:-1]
            return fmt.format(head, *rot), LETTERS[(LETTERS.index(answer) + 1) % 4]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/option_rotation")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))
    name = args.model.split("/")[-1]
    path = os.path.join(args.out, f"{name}_mmstar.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(json.loads(line)["index"])
            except Exception:
                pass
    fout = open(path, "a")
    t0 = time.time()
    for i, ex in enumerate(D.load("mmstar", seed=0)):
        if i >= args.n:
            break
        if ex["index"] in done:
            continue
        rec = {"index": ex["index"], "gt_orig": ex["answer"], "category": ex.get("category", "")}
        rq = rotate(ex["question"], ex["answer"]) if ex["answer"] in LETTERS else None
        if rq is None:
            rec["skipped"] = "options not parseable"
            fout.write(json.dumps(rec) + "\n"); fout.flush()
            continue
        question, rec["gt"] = rq
        try:
            inputs = R.build_inputs(processor, ex["image"], question, args.device, dtype)
            prompt_len = inputs["input_ids"].shape[1]
            vis_pos = (inputs["input_ids"][0] == itk).nonzero(as_tuple=True)[0]
            vp = vis_pos.to(args.device)
            conds = {"base": None, "gen_ko": (prompt_len, BIG), "prompt_ko": (int(vis_pos.max()) + 1, BIG)}
            for cname, win in conds.items():
                if win:
                    ko.set(all_layers, win[0], win[1], vp)
                try:
                    g = R.generate_and_extract(model, processor, inputs, args.max_new)
                finally:
                    ko.clear()
                rec[cname] = {"letter": g["letter"], "correct": g["letter"] == rec["gt"], "forced": g["forced"],
                              "truncated": g["truncated"], "gen_len": int(g["full_ids"].shape[0] - prompt_len)}
        except Exception as e:
            ko.clear()
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 25 == 0:
            print(f"[{name} {i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print("DONE", name)


if __name__ == "__main__":
    main()
