r"""Corruption tracing as a function of depth (main Figure 3).

The quantity of corruption_sites.py, measured at many depths: at each probed layer, the sighted
run's prompt-text states are overwritten with the blind states and the destruction of the
sighted-over-blind advantage is recorded. The image-token control is run at every depth and must
stay at zero.

Paper: Figure 3 (image content transcribed into the question-token states at mid-depth).

Example:
    python experiments/corruption_depth.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
        --n 300 --n-layers-probe 13 --max-new 512
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import runner as R
import data as D
from fusion_knockout import KnockoutController, _find_language_model
from corruption_sites import Corrupter, states_at


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--n-layers-probe", type=int, default=13, help="how many depths to sample")
    ap.add_argument("--out", default="results/layer_profile")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, processor, itk = R.load_model(args.model, args.device)
    dtype = next(model.parameters()).dtype
    ko = KnockoutController(model)
    layers = _find_language_model(model).layers
    nL = len(layers)
    # evenly spaced depths across the whole network (always include first and last)
    P = args.n_layers_probe
    Ls = sorted(set(int(round(i * (nL - 1) / (P - 1))) for i in range(P)))
    corr = Corrupter(layers)
    SITES = ["text_all", "image"]        # image = the flat-zero control curve
    conds = ["sighted", "blind"] + [f"L{L}_{s}" for L in Ls for s in SITES]
    hit = {c: 0 for c in conds}
    per_sample = []
    n = 0; t0 = time.time()
    it = D.load(args.dataset)
    for _ in range(args.n):
        ex = next(it, None)
        if ex is None:
            break
        try:
            inp = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            ids = inp["input_ids"][0]
            is_img = (ids == itk)
            if int(is_img.sum()) == 0:
                continue
            vis = torch.nonzero(is_img, as_tuple=True)[0]
            txt = torch.nonzero(~is_img, as_tuple=True)[0]
            ptxt = txt[txt > vis.max()]
            if len(ptxt) < 4:
                continue
            plen = ids.shape[0]
            first_txt = int(vis.max()) + 1          # blind = block ONLY text queries (see where_is_image)
            blind_args = (list(range(nL)), first_txt, plen, vis)
            rec = {"index": ex.get("index", n)}

            corr.remove(); ko.clear()
            g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
            c = int(g["letter"] == ex["answer"]); hit["sighted"] += c; rec["sighted"] = c
            with ko.applied(*blind_args):
                g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
            c = int(g["letter"] == ex["answer"]); hit["blind"] += c; rec["blind"] = c

            for L in Ls:
                donor = states_at(model, inp, L, ko, blind_args)
                for s in SITES:
                    pos = ptxt if s == "text_all" else vis
                    corr.install(L, pos, donor[pos])
                    g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
                    cc = int(g["letter"] == ex["answer"])
                    hit[f"L{L}_{s}"] += cc; rec[f"L{L}_{s}"] = cc
                    corr.remove()
            per_sample.append(rec); n += 1
        except Exception as e:
            corr.remove(); ko.clear()
            print(f"skip {type(e).__name__}: {str(e)[:70]}", flush=True); continue
        if n % 10 == 0:
            print(f"[{n}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
            try:
                with open(os.path.join(args.out, "_progress.json"), "w") as fh:
                    json.dump({"model": args.model.split('/')[-1], "done": n, "total": args.n,
                               "elapsed_min": round((time.time()-t0)/60, 1),
                               "eta_min": round((time.time()-t0)/60*(args.n-n)/max(1, n), 1)},
                              fh, indent=2)
            except Exception:
                pass

    s, b = hit["sighted"]/n, hit["blind"]/n
    gap = s - b
    print(f"\n=== LAYER PROFILE ({args.model.split('/')[-1]}, {args.dataset}, n={n}, {nL} layers) ===")
    print(f"  sighted={s:.3f}  blind={b:.3f}  vision benefit={gap:.3f}\n")
    print(f"  {'layer':>6} {'depth%':>7} | {'text_all destr':>15} | {'image destr (ctrl)':>19}")
    prof = []
    for L in Ls:
        at = hit[f"L{L}_text_all"]/n
        ai = hit[f"L{L}_image"]/n
        dt = (s - at)/gap*100 if gap > 0.01 else float('nan')
        di = (s - ai)/gap*100 if gap > 0.01 else float('nan')
        prof.append({"layer": L, "depth_pct": round(100*L/(nL-1), 1),
                     "text_all_acc": round(at, 4), "image_acc": round(ai, 4),
                     "text_all_destruction": round(dt, 2), "image_destruction": round(di, 2)})
        print(f"  {L:6d} {100*L/(nL-1):6.0f}% | {dt:14.0f}% | {di:18.0f}%")
    print("\n  (the image curve MUST stay flat at ~0 -- it is the control)")
    tag = f"{args.model.split('/')[-1]}_{args.dataset}"
    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset, "n": n,
               "n_layers": nL, "sighted": round(s, 4), "blind": round(b, 4),
               "profile": prof},
              open(os.path.join(args.out, tag + ".json"), "w"), indent=2)
    with open(os.path.join(args.out, tag + "_per_sample.jsonl"), "w") as fh:
        for r in per_sample:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
