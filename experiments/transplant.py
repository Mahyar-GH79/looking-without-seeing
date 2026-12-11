r"""Cross-image state transplant: do the question-token states carry image-specific content?

The donor is on-manifold and sighted: the states the same question produces at layer L when the
model is shown a DIFFERENT image (the next MMStar item's image, resized to the same size so the
token layout and positions are identical). The image tokens and every generated token still see
the item's own image. If the answer follows the donor image rather than the image the model can
still attend to, the question-token states carry the image's content.

Per item: the answer on the donor image (sighted, untouched) and the answer on the item's own
image with question-token states transplanted from the donor run at each depth. The sighted
answer on the own image comes from the stored core run.

Paper: appendix table "Transplant without blocking at 50% and 75% depth".

Example:
    python experiments/transplant.py --model Qwen/Qwen2.5-VL-7B-Instruct --tag qwen25_7b \
        --n 300 --layer-fracs 0.5,0.75
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
import runner as R
import data as D
from fusion_knockout import _find_language_model
from corruption_sites import Corrupter, states_at
from path_controls import stored_core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--layer-fracs", default="0.5,0.75")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/transplant")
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
    layers = _find_language_model(model).layers
    nL = len(layers)
    fracs = [float(x) for x in args.layer_fracs.split(",")]
    Ls = [max(0, min(nL - 1, int(round(f * nL)))) for f in fracs]
    corr = Corrupter(layers)
    name = args.model.split("/")[-1]
    path = os.path.join(args.out, f"{name}_mmstar.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["index"] for l in open(path)}
    fout = open(path, "a")
    t0 = time.time()
    for i in range(min(args.n, len(exs) - 1)):
        ex, dn = exs[i], exs[i + 1]
        st = store.get(ex["index"])
        if st is None or st["base"] is None or ex["index"] in done:
            continue
        rec = {"index": ex["index"], "gt": ex["answer"], "base": st["base"], "donor_index": dn["index"]}
        try:
            inp = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            dimg = dn["image"].convert("RGB").resize(ex["image"].size)
            dinp = R.build_inputs(processor, dimg, ex["question"], args.device, dtype)
            if not torch.equal(dinp["input_ids"], inp["input_ids"]):
                rec["skipped"] = "token layout differs"
                fout.write(json.dumps(rec) + "\n"); fout.flush()
                continue
            ids = inp["input_ids"][0]
            is_img = ids == itk
            vis = is_img.nonzero(as_tuple=True)[0]
            txt = (~is_img).nonzero(as_tuple=True)[0]
            qpos = txt[txt > vis.max()]                     # question + instruction tokens after the image
            corr.remove()
            g = R.generate_and_extract(model, processor, dinp, args.max_new)
            rec["donor_answer"] = g["letter"]               # same question, shown the donor image
            for f, L in zip(fracs, Ls):
                donor = states_at(model, dinp, L)           # sighted states on the donor image
                corr.install(L, qpos, donor[qpos])
                try:
                    g = R.generate_and_extract(model, processor, inp, args.max_new)
                finally:
                    corr.remove()
                rec[f"transplant@{int(100*f)}"] = g["letter"]
        except Exception as e:
            corr.remove()
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 25 == 0:
            print(f"[{name} {i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print("DONE", name)


if __name__ == "__main__":
    main()
