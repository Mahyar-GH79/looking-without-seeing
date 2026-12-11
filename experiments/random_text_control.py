"""Matched random-text knockout: is generation-blinding just a generic perturbation?

During generation, attention from the generated tokens to a random subset of the PROMPT TEXT
tokens is severed (a perturbation of the same class that targets no visual content), and the
answer flips are compared with those of the image knockout on the same items.

    candidates   non-image prompt positions, excluding position 0 (the attention sink)
    subset size  a fraction kappa of the candidates; kappa = 0.25 was chosen once with
                 --calibrate (sweep 0.10/0.25/0.50/0.75 on 100 held-out MMStar items, pick the
                 value whose flip rate is closest to the generation-blind flip rate)
    seeding      the subset of each item is drawn from md5(item index), so it is reproducible
                 without being stored
The sighted and generation-blind letters are joined from the stored core run.

Paper: appendix tables "Image knockout versus a strength-matched random-text knockout",
random-text survival and item overlap, and the KV-cache share table.

Example:
    python experiments/random_text_control.py --calibrate --dataset mmstar   # once
    python experiments/random_text_control.py --model Qwen/Qwen2.5-VL-7B-Instruct --frac 0.25 --n 1500
"""
import argparse, hashlib, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R
import data as D

BIG = 10 ** 9
CORE = {"Qwen/Qwen2.5-VL-3B-Instruct": "qwen25_3b", "Qwen/Qwen2.5-VL-7B-Instruct": "qwen25_7b",
        "OpenGVLab/InternVL3-2B-hf": "internvl2b", "OpenGVLab/InternVL3-8B-hf": "internvl8b",
        "HuggingFaceM4/idefics2-8b": "idefics2_8b",
        "llava-hf/llava-onevision-qwen2-7b-ov-hf": "onevision"}


def stored_core(model, dataset):
    cm = CORE[model]
    f = os.path.join(os.path.dirname(__file__), "..", "results", f"core_{cm}_{dataset}",
                     "freerun.jsonl")
    out = {}
    for line in open(f):
        r = json.loads(line)
        out[r["index"]] = {"gt": r["gt"], "base": r["base"].get("letter"),
                           "gen_ko": r["gen_ko"].get("letter")}
    return out


def subset(index, cand, frac):
    rng = np.random.RandomState(int(hashlib.md5(index.encode()).hexdigest()[:8], 16))
    k = max(1, int(round(frac * len(cand))))
    return torch.tensor(sorted(rng.choice(len(cand), k, replace=False)), dtype=torch.long)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--frac", type=float, default=None, help="K fraction; omit with --calibrate")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/randtext_ctrl")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--only", default=None,
                    help="optional file with one dataset index per line: run only these samples "
                         "(e.g. to redo rows that hit out-of-memory under a per-process memory cap)")
    args = ap.parse_args()
    only = set(open(args.only).read().split()) if args.only else None
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]

    store = stored_core(args.model, args.dataset)
    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))
    fracs = (0.10, 0.25, 0.50, 0.75) if args.calibrate else (args.frac,)
    assert fracs[0] is not None, "need --frac or --calibrate"

    data_iter = D.load(args.dataset, seed=0)
    t0 = time.time()
    stats = {f: {"flip": 0, "brk": 0, "fix": 0, "n": 0} for f in fracs}
    base_match = [0, 0]
    fout = open(os.path.join(args.out, f"{name}_{args.dataset}"
                + ("_calib" if args.calibrate else "") + ("_only" if only is not None else "") + ".jsonl"), "a")
    done = set()
    if not args.calibrate and os.path.exists(fout.name):
        pass
    for i in range(args.n):
        ex = next(data_iter, None)
        if ex is None:
            break
        if only is not None and ex["index"] not in only:
            continue
        st = store.get(ex["index"])
        if st is None or st["base"] is None:
            continue
        try:
            inputs = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            plen = inputs["input_ids"].shape[1]
            ids = inputs["input_ids"][0]
            vis = (ids == itk).nonzero(as_tuple=True)[0]
            cand = [p for p in range(1, plen) if p not in set(vis.tolist())]   # non-image, non-BOS
            rec = {"index": ex["index"], "gt": ex["answer"], "base": st["base"],
                   "gen_ko_stored": st["gen_ko"], "n_cand": len(cand), "n_img": len(vis)}
            # determinism check: regenerate base for first 20 samples (calibration only)
            if args.calibrate and i < 20:
                g = R.generate_and_extract(model, processor, inputs, args.max_new)
                base_match[0] += int(g["letter"] == st["base"]); base_match[1] += 1
            for f in fracs:
                sel = subset(ex["index"], cand, f)
                key_pos = torch.tensor([cand[j] for j in sel.tolist()], device=args.device)
                ko.set(all_layers, plen, BIG, key_pos)
                try:
                    g = R.generate_and_extract(model, processor, inputs, args.max_new)
                finally:
                    ko.clear()
                let = g["letter"]
                rec[f"rand@{f}"] = {"letter": let, "k": int(key_pos.numel())}
                s = stats[f]; s["n"] += 1
                if let != st["base"]:
                    s["flip"] += 1
                    if st["base"] == ex["answer"] and let != ex["answer"]:
                        s["brk"] += 1
                    elif st["base"] != ex["answer"] and let == ex["answer"]:
                        s["fix"] += 1
        except Exception as e:
            rec = {"index": ex["index"], "error": f"{type(e).__name__}: {str(e)[:120]}"}
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 25 == 0:
            line = f"[{i+1}/{args.n}] {(time.time()-t0)/60:.1f}min"
            for f in fracs:
                s = stats[f]
                if s["n"]:
                    d = (s["brk"] - s["fix"]) / max(s["flip"], 1)
                    line += f"  K={f}: flip={s['flip']/s['n']:.2f} dir={d:+.2f}"
            print(line, flush=True)
    fout.close()

    summ = {"model": name, "dataset": args.dataset, "calibrate": args.calibrate}
    if base_match[1]:
        summ["base_determinism"] = f"{base_match[0]}/{base_match[1]}"
        print(f"BASE DETERMINISM: {base_match[0]}/{base_match[1]} match stored core")
    # reference: stored gen_ko flip anatomy on the SAME processed samples
    gs = {"flip": 0, "brk": 0, "fix": 0, "n": 0}
    for line in open(fout.name):
        r = json.loads(line)
        if "error" in r or r.get("gen_ko_stored") is None:
            continue
        gs["n"] += 1
        if r["gen_ko_stored"] != r["base"]:
            gs["flip"] += 1
            if r["base"] == r["gt"] and r["gen_ko_stored"] != r["gt"]:
                gs["brk"] += 1
            elif r["base"] != r["gt"] and r["gen_ko_stored"] == r["gt"]:
                gs["fix"] += 1
    summ["gen_ko_ref"] = {"flip_rate": gs["flip"] / max(gs["n"], 1),
                          "dir": (gs["brk"] - gs["fix"]) / max(gs["flip"], 1)}
    for f in fracs:
        s = stats[f]
        summ[f"rand@{f}"] = {"n": s["n"], "flip_rate": s["flip"] / max(s["n"], 1),
                             "dir": (s["brk"] - s["fix"]) / max(s["flip"], 1),
                             "brk": s["brk"], "fix": s["fix"]}
    print(json.dumps(summ, indent=1))
    with open(os.path.join(args.out, f"{name}_{args.dataset}"
              + ("_calib" if args.calibrate else "") + ("_only" if only is not None else "") + ".json"), "w") as fh:
        json.dump(summ, fh, indent=2)


if __name__ == "__main__":
    main()
