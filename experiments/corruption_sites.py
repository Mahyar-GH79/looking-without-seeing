r"""Corruption tracing: where is the image information stored after the prompt?

A sighted run is corrupted at one location: the hidden states at a chosen site and depth are
overwritten with those of a run in which the prompt text could not read the image. If accuracy
falls to the blind level, that site carried the image information:

    destruction(site) = (acc_sighted - acc_corrupted) / (acc_sighted - acc_blind)

Image tokens come first in the sequence, so under causal masking they never attend to the text
and their states are identical in the sighted and blind runs; corrupting them must therefore be a
no-op, which serves as a built-in check. Sites: image tokens (check), all prompt text, the first,
last and a random 16 text tokens; depths 25/50/75% of the layers. The random-16 site is the one
unseeded draw in the paper.

Also defines Corrupter and states_at, reused by corruption_depth.py and the transplant scripts.

Paper: appendix tables "Destruction of the sighted-over-blind advantage" (corruption sites) and
the tracing-baseline table (with analysis/tracing_baseline.py).

Example:
    python experiments/corruption_sites.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
        --n 500 --max-new 512
"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import runner as R
import data as D
from fusion_knockout import KnockoutController, _find_language_model


class Corrupter:
    """Overwrite layer-L output at given positions with DONOR states, during the prompt forward."""

    def __init__(self, layers):
        self.layers = layers
        self.h = None
        self.src = None
        self.pos = None

    def install(self, layer_idx, positions, donor):
        self.remove()
        self.pos, self.src = positions, donor

        def hook(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            if hs.shape[1] > 1 and self.src is not None:      # prompt forward only
                hs = hs.clone()
                hs[:, self.pos, :] = self.src.to(hs.dtype).to(hs.device)
                return (hs,) + tuple(output[1:]) if isinstance(output, tuple) else hs
            return output

        self.h = self.layers[layer_idx].register_forward_hook(hook)

    def remove(self):
        if self.h is not None:
            self.h.remove()
            self.h = None
        self.src = self.pos = None


@torch.no_grad()
def states_at(model, inp, layer_idx, ko=None, ko_args=None):
    kw = dict(input_ids=inp["input_ids"], attention_mask=torch.ones_like(inp["input_ids"]),
              output_hidden_states=True, use_cache=False)
    kw.update(R.vision_kwargs(inp))
    if ko is not None:
        with ko.applied(*ko_args):
            out = model(**kw)
    else:
        out = model(**kw)
    return out.hidden_states[layer_idx + 1][0].detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--layer-fracs", default="0.25,0.5,0.75")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--out", default="results/where_is_image")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    fracs = [float(x) for x in args.layer_fracs.split(",")]
    model, processor, itk = R.load_model(args.model, args.device)
    dtype = next(model.parameters()).dtype
    ko = KnockoutController(model)
    layers = _find_language_model(model).layers
    nL = len(layers)
    Ls = [max(0, min(nL - 1, int(round(f * nL)))) for f in fracs]
    corr = Corrupter(layers)
    K = args.k

    SITES = ["image", "text_all", f"text_last{K}", f"text_first{K}", f"text_rand{K}"]
    conds = ["sighted", "blind"] + [f"corrupt@L{int(f*100)}_{s}" for f in fracs for s in SITES]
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
            if len(ptxt) < K:
                continue
            plen = ids.shape[0]
            rec = {"index": ex.get("index", n)}

            corr.remove(); ko.clear()
            g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
            c = int(g["letter"] == ex["answer"]); hit["sighted"] += c; rec["sighted"] = c

            # BLIND = block only the TEXT queries from seeing the image. We must NOT start at 0:
            # that would also block image->image self-attention, which changes the image tokens'
            # own representations and destroys the clean sanity check (and the donor states).
            # Text before the image cannot attend to it anyway (causal), so this is equivalent.
            first_txt = int(vis.max()) + 1
            blind_args = (list(range(nL)), first_txt, plen, vis)
            with ko.applied(*blind_args):
                g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
            c = int(g["letter"] == ex["answer"]); hit["blind"] += c; rec["blind"] = c

            for f, L in zip(fracs, Ls):
                donor = states_at(model, inp, L, ko, blind_args)     # BLIND states at layer L
                ridx = torch.randperm(len(ptxt))[:K].sort().values
                site_pos = {
                    "image": vis,
                    "text_all": ptxt,
                    f"text_last{K}": ptxt[-K:],
                    f"text_first{K}": ptxt[:K],
                    f"text_rand{K}": ptxt[ridx],
                }
                for s in SITES:
                    corr.install(L, site_pos[s], donor[site_pos[s]])
                    g = R.generate_and_extract(model, processor, inp, max_new=args.max_new)
                    cc = int(g["letter"] == ex["answer"])
                    key = f"corrupt@L{int(f*100)}_{s}"
                    hit[key] += cc; rec[key] = cc
                    corr.remove()
            per_sample.append(rec)
            n += 1
        except Exception as e:
            corr.remove(); ko.clear()
            print(f"skip {type(e).__name__}: {str(e)[:70]}", flush=True); continue
        if n % 10 == 0:
            print(f"[{n}/{args.n}] {(time.time()-t0)/60:.1f} min "
                  f"sighted={hit['sighted']/n:.3f} blind={hit['blind']/n:.3f}", flush=True)
            try:
                with open(os.path.join(args.out, "_progress.json"), "w") as fh:
                    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset,
                               "done": n, "total": args.n,
                               "elapsed_min": round((time.time()-t0)/60, 1),
                               "eta_min": round((time.time()-t0)/60*(args.n-n)/max(1, n), 1),
                               "acc_so_far": {c: round(hit[c]/n, 3) for c in conds}}, fh, indent=2)
            except Exception:
                pass

    s, b = hit["sighted"]/n, hit["blind"]/n
    gap = s - b
    print(f"\n=== WHERE IS THE IMAGE STORED? ({args.model.split('/')[-1]}, {args.dataset}, n={n}) ===")
    print(f"  sighted={s:.3f}   blind={b:.3f}   gap={gap:.3f}")
    print(f"  destruction% = how much of the model's VISION is destroyed by corrupting that site\n")
    print(f"  {'site':16s}" + "".join(f"{'L'+str(int(f*100)):>12}" for f in fracs))
    dest = {}
    for site in SITES:
        row = []
        for f in fracs:
            key = f"corrupt@L{int(f*100)}_{site}"
            a = hit[key]/n
            d = (s - a)/gap if gap > 0.01 else float('nan')
            dest[key] = d
            row.append(f"{d*100:10.1f}%")
        print(f"  {site:16s}" + "".join(row))
    print("\n  (image row MUST be ~0% -- image tokens are identical in sighted & blind runs;")
    print("   if it is not, the method is broken)")
    tag = f"{args.model.split('/')[-1]}_{args.dataset}"
    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset, "n": n,
               "sighted": round(s, 4), "blind": round(b, 4),
               "acc": {c: round(hit[c]/n, 4) for c in conds},
               "destruction": {k: round(v, 4) for k, v in dest.items()}},
              open(os.path.join(args.out, tag + ".json"), "w"), indent=2)
    with open(os.path.join(args.out, tag + "_per_sample.jsonl"), "w") as fh:
        for r in per_sample:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
