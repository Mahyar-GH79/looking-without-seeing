r"""Delayed blinding: keep image access for the first T decode steps, sever it afterwards.

Tests where in the generation any residual value of generation-time image access is used.
Onsets T in {16, 48, 128} (T = 0 is the generation-blind condition of the core run, joined from
the stored records for the same items).

Paper: appendix figure "Delayed blinding" and the risk-coverage figure (the survival probe as a
tunable selective-prediction rule).

Example:
    python experiments/delayed_blinding.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
        --n 600 --keeps 16,48,128 --max-new 768
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R
import data as D

CORE = {"Qwen/Qwen2.5-VL-3B-Instruct": "qwen25_3b", "Qwen/Qwen2.5-VL-7B-Instruct": "qwen25_7b",
        "OpenGVLab/InternVL3-2B-hf": "internvl2b", "OpenGVLab/InternVL3-8B-hf": "internvl8b",
        "HuggingFaceM4/idefics2-8b": "idefics2_8b",
        "llava-hf/llava-onevision-qwen2-7b-ov-hf": "onevision"}


def stored_core(model, dataset):
    f = os.path.join(os.path.dirname(__file__), "..", "results",
                     f"core_{CORE[model]}_{dataset}", "freerun.jsonl")
    out = {}
    for line in open(f):
        r = json.loads(line)
        out[r["index"]] = {"gt": r["gt"], "base": r["base"].get("letter"),
                           "gen_ko": r["gen_ko"].get("letter"),
                           "base_len": r["base"].get("gen_len")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--keeps", default="16,48,128")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/delayed_blind")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]
    keeps = [int(x) for x in args.keeps.split(",")]

    store = stored_core(args.model, args.dataset)
    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype

    data_iter = D.load(args.dataset, seed=0)
    stats = {T: dict(n=0, flip=0, brk=0, fix=0) for T in keeps}
    fout = open(os.path.join(args.out, f"{name}_{args.dataset}.jsonl"), "a")
    t0 = time.time()
    for i in range(args.n):
        ex = next(data_iter, None)
        if ex is None:
            break
        st = store.get(ex["index"])
        if st is None or st["base"] is None:
            continue
        try:
            inputs = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            ids = inputs["input_ids"][0]
            vp = (ids == itk).nonzero(as_tuple=True)[0].to(args.device)
            rec = {"index": ex["index"], "gt": ex["answer"], "base": st["base"],
                   "gen_ko_stored": st["gen_ko"], "base_len": st["base_len"]}
            for T in keeps:
                with ko.scheduled((lambda step, T=T: step < T), vp):
                    g = R.generate_and_extract(model, processor, inputs, args.max_new)
                let = g["letter"]
                rec[f"keep{T}"] = {"letter": let}
                s = stats[T]; s["n"] += 1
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
            for T in keeps:
                s = stats[T]
                if s["n"]:
                    d = (s["brk"] - s["fix"]) / max(s["flip"], 1)
                    line += f"  T={T}: flip={s['flip']/s['n']:.2f} dir={d:+.2f}"
            print(line, flush=True)
    fout.close()
    summ = {"model": name, "dataset": args.dataset}
    for T in keeps:
        s = stats[T]
        summ[f"keep{T}"] = dict(n=s["n"], flip_rate=s["flip"] / max(s["n"], 1),
                                dir=(s["brk"] - s["fix"]) / max(s["flip"], 1),
                                net_pp=100 * (s["fix"] - s["brk"]) / max(s["n"], 1),
                                brk=s["brk"], fix=s["fix"])
    print(json.dumps(summ, indent=1))
    json.dump(summ, open(os.path.join(args.out, f"{name}_{args.dataset}.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
