r"""Transplant with prompt-time re-reading blocked: can generation-time access correct it?

transplant.py overwrites the question-token states at layer L with those obtained on a different
image, but later layers of the question tokens can still read the true image and repair them.
Here that repair is blocked while the generated tokens keep full access to the true image, so the
only remaining route from the true image to the answer is generation-time attention:

    tp           donor question states at layer L, everything else sighted
    tp_blockq    + question tokens cannot read the image after layer L; generated tokens still
                 read the true image at every layer
    tp_blockall  + generated tokens cannot read the image after layer L either
    blockq       no transplant, question tokens blocked after layer L (control)

If tp_blockq follows the donor and matches tp_blockall, the answer is fixed by the question
states and generation-time access to the true image does not correct it.

Paper: appendix table "Cross-image state transplant at 50% depth".

Example:
    python experiments/transplant_block.py --model Qwen/Qwen2.5-VL-7B-Instruct --tag qwen25_7b \
        --n 300 --layer-frac 0.5
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import runner as R
import data as D
from fusion_knockout import KnockoutController, _find_language_model
from corruption_sites import Corrupter, states_at
from path_controls import stored_core

BIG = 10 ** 9
CONDS = ("tp", "tp_blockq", "tp_blockall", "blockq")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--layer-frac", type=float, default=0.5)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/transplant_block")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    store, store_path = stored_core(args.tag)
    print(f"stored core: {store_path}", flush=True)
    exs = []
    for ex in D.load("mmstar", seed=0):
        exs.append(ex)
        if len(exs) > args.n:
            break
    model, processor, itk = R.load_model(args.model, args.device)
    dtype = next(model.parameters()).dtype
    ko = KnockoutController(model)
    layers = _find_language_model(model).layers
    nL = len(layers)
    L = max(0, min(nL - 1, int(round(args.layer_frac * nL))))
    later = list(range(L + 1, nL))
    corr = Corrupter(layers)
    name = args.model.split("/")[-1]
    path = os.path.join(args.out, f"{name}_mmstar_L{int(100 * args.layer_frac)}.jsonl")
    done = set()
    if os.path.exists(path):
        for l in open(path):
            try:
                done.add(json.loads(l)["index"])
            except Exception:                           # a line cut short by a killed run
                pass
    fout = open(path, "a")
    t0 = time.time()
    for i in range(min(args.n, len(exs) - 1)):
        ex, dn = exs[i], exs[i + 1]
        st = store.get(ex["index"])
        if st is None or st["base"] is None or ex["index"] in done:
            continue
        rec = {"index": ex["index"], "gt": ex["answer"], "category": ex.get("category"), "base": st["base"],
               "donor_index": dn["index"], "layer": L, "n_layers": nL}
        try:
            inp = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            dimg = dn["image"].convert("RGB").resize(ex["image"].size)
            dinp = R.build_inputs(processor, dimg, ex["question"], args.device, dtype)
            if not torch.equal(dinp["input_ids"], inp["input_ids"]):
                rec["skipped"] = "token layout differs"
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                continue
            ids = inp["input_ids"][0]
            P = ids.shape[0]
            is_img = ids == itk
            vis = is_img.nonzero(as_tuple=True)[0]
            txt = (~is_img).nonzero(as_tuple=True)[0]
            qpos = txt[txt > vis.max()]                     # question + instruction tokens after the image
            q0, vp = int(vis.max()) + 1, vis.to(args.device)
            corr.remove(); ko.clear()
            g = R.generate_and_extract(model, processor, dinp, args.max_new)
            rec["donor_answer"] = g["letter"]               # same question, shown the donor image
            if g["letter"] is None or g["letter"] == st["base"]:
                rec["same_answer"] = True                   # the donor image does not change the answer
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                continue
            donor = states_at(model, dinp, L)               # sighted states on the donor image
            for cond in CONDS:
                if cond.startswith("tp"):
                    corr.install(L, qpos, donor[qpos])
                if cond in ("tp_blockq", "blockq"):
                    ko.set(later, q0, P, vp)                # question rows only; generated rows still see
                elif cond == "tp_blockall":
                    ko.set(later, q0, BIG, vp)
                try:
                    g = R.generate_and_extract(model, processor, inp, args.max_new)
                finally:
                    corr.remove(); ko.clear()
                rec[cond] = g["letter"]
        except Exception as e:
            corr.remove(); ko.clear()
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 25 == 0:
            print(f"[{name} {i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print("DONE", name)


if __name__ == "__main__":
    main()
