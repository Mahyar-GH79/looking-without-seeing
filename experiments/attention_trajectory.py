r"""Attention during generation: how much the generated tokens look at the image, and where.

Per decode step and layer, the attention mass that the newly generated token places on the image
tokens and on the prompt text, the overlap of the generation-time image-attention map with the
prompt-time map (Spearman correlation, top-1 patch agreement) and the attention entropy over the
image tokens. Shows that generation-time image attention is substantial although the knockout
shows it is largely redundant ("looking without seeing").

Holding per-layer attention for the whole prompt is memory hungry; for large prompts set
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.

Paper: appendix figures on attention mass during generation, attention entropy and where the
attention is aimed.

Example:
    python experiments/attention_trajectory.py --model Qwen/Qwen2.5-VL-7B-Instruct --dataset mmstar \
        --n 300 --max-new 192
"""
import argparse, json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import runner as R
import data as D


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra -= ra.mean(); rb -= rb.mean()
    d = (np.linalg.norm(ra) * np.linalg.norm(rb))
    return float((ra @ rb) / d) if d > 0 else 0.0


@torch.no_grad()
def run_one(model, processor, inp, itk, max_new, n_layers_frac=(0.33, 0.67)):
    ids = inp["input_ids"][0]
    is_img = (ids == itk)
    vis = torch.nonzero(is_img, as_tuple=True)[0]
    txt = torch.nonzero(~is_img, as_tuple=True)[0]
    if len(vis) == 0:
        return None
    plen = ids.shape[0]

    # ---- PROMPT pass: reference image-attention map + sink scores ----
    kw = dict(input_ids=inp["input_ids"], attention_mask=torch.ones_like(inp["input_ids"]),
              output_attentions=True, output_hidden_states=True, use_cache=False)
    kw.update(R.vision_kwargs(inp))
    out = model(**kw)
    nL = len(out.attentions)
    Ls = list(range(int(n_layers_frac[0] * nL), max(int(n_layers_frac[0] * nL) + 1,
                                                    int(n_layers_frac[1] * nL))))
    q_txt = txt[txt > vis.max()]
    if len(q_txt) == 0:
        q_txt = txt[-8:]
    pm = None; sink = None
    for L in Ls:
        A = out.attentions[L][0].mean(0)
        pm_L = A[q_txt][:, vis].mean(0).float()                       # prompt image-attn map
        recv = A[:, vis].mean(0).float()
        hn = out.hidden_states[L][0][vis].float().norm(dim=-1)
        sk = recv / (hn + 1e-6)                                       # sink score
        pm = pm_L if pm is None else pm + pm_L
        sink = sk if sink is None else sink + sk
    pm = (pm / len(Ls)).cpu().numpy()
    sink = (sink / len(Ls)).cpu().numpy()
    ksink = max(1, int(0.02 * len(vis)))
    sink_idx = set(np.argsort(-sink)[:ksink].tolist())                # top-2% = sinks
    prompt_peak = int(pm.argmax())

    # ---- GENERATION: step-by-step attention ----
    gen = model.generate(**inp, max_new_tokens=max_new, do_sample=False, **R.GEN_KWARGS,
                         return_dict_in_generate=True, output_attentions=True)
    seq = gen.sequences[0]
    steps = []
    atts = gen.attentions            # tuple over steps; each = tuple over layers
    for t, step_att in enumerate(atts):
        if t == 0:
            continue                 # step 0 = the prompt forward
        vals = []
        for L in Ls:
            if L >= len(step_att):
                continue
            A = step_att[L][0].mean(0)[-1]            # attn of the newly generated token, [kv_len]
            vals.append(A.float())
        if not vals:
            continue
        A = torch.stack(vals).mean(0).cpu().numpy()
        kv = A.shape[0]
        v = vis[vis < kv].cpu().numpy()
        tx = txt[txt < kv].cpu().numpy()
        img_mass = float(A[v].sum())
        txt_mass = float(A[tx].sum())
        im = A[v]
        s = im.sum()
        imn = im / s if s > 0 else im
        ent = float(-(imn * np.log(imn + 1e-12)).sum() / np.log(len(imn)))   # normalised entropy
        ov = spearman(pm[:len(v)], im[:len(pm)]) if len(v) >= len(pm) else spearman(pm[:len(im)], im)
        peak_hit = int(int(im.argmax()) == prompt_peak)
        sink_share = float(sum(im[i] for i in sink_idx if i < len(im)) / (s + 1e-12))
        steps.append(dict(t=t, img_mass=img_mass, txt_mass=txt_mass, ent=ent,
                          overlap=ov, peak_hit=peak_hit, sink_share=sink_share))
    # prompt-side reference: entropy + sink share of the PROMPT map (for contrast)
    pmn = pm / (pm.sum() + 1e-12)
    p_ent = float(-(pmn * np.log(pmn + 1e-12)).sum() / np.log(len(pmn)))
    p_sink = float(sum(pm[i] for i in sink_idx) / (pm.sum() + 1e-12))
    return dict(steps=steps, prompt_ent=p_ent, prompt_sink=p_sink, n_img=len(vis))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument("--dataset", default="mmstar")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max-new", type=int, default=192)
    ap.add_argument("--out", default="results/attn_traj")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    model, processor, itk = R.load_model(args.model, args.device)
    dtype = next(model.parameters()).dtype
    it = D.load(args.dataset)
    allrec = []; n = 0; t0 = time.time()
    for _ in range(args.n):
        ex = next(it, None)
        if ex is None:
            break
        try:
            inp = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            r = run_one(model, processor, inp, itk, args.max_new)
            if r and r["steps"]:
                allrec.append(r); n += 1
        except Exception as e:
            print(f"skip {type(e).__name__}: {str(e)[:70]}", flush=True); continue
        finally:  # per-layer/head attention tensors are large; without this the allocator
            torch.cuda.empty_cache()   # fragments and every later sample OOMs (InternVL3-8B)
        if n % 10 == 0 and n:
            print(f"[{n}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
            try:    # LIVE progress file (stdout is pipe-buffered by the sweep script)
                with open(os.path.join(args.out, "_progress.json"), "w") as fh:
                    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset,
                               "done": n, "total": args.n,
                               "elapsed_min": round((time.time()-t0)/60, 1)}, fh, indent=2)
            except Exception:
                pass

    # aggregate by decode step (bin into deciles of generation length)
    NB = 10
    bins = [[] for _ in range(NB)]
    for r in allrec:
        T = len(r["steps"])
        for i, s in enumerate(r["steps"]):
            bins[min(NB - 1, int(NB * i / max(1, T)))].append(s)
    print(f"\n=== ATTENTION TRAJECTORY / 'LOOKING WITHOUT SEEING' "
          f"({args.model.split('/')[-1]}, {args.dataset}, n={n}) ===")
    pe = float(np.mean([r["prompt_ent"] for r in allrec]))
    ps = float(np.mean([r["prompt_sink"] for r in allrec]))
    print(f"  PROMPT reference: image-attn entropy={pe:.3f}   sink-share={ps:.1%}\n")
    print(f"  {'gen decile':>10} {'img mass':>9} {'txt mass':>9} {'entropy':>8} "
          f"{'overlap':>8} {'peak-hit':>9} {'sink share':>11}")
    rows = []
    for i, b in enumerate(bins):
        if not b:
            continue
        row = dict(decile=i + 1,
                   img=float(np.mean([s["img_mass"] for s in b])),
                   txt=float(np.mean([s["txt_mass"] for s in b])),
                   ent=float(np.mean([s["ent"] for s in b])),
                   ov=float(np.mean([s["overlap"] for s in b])),
                   ph=float(np.mean([s["peak_hit"] for s in b])),
                   sk=float(np.mean([s["sink_share"] for s in b])))
        rows.append(row)
        print(f"  {row['decile']:>10} {row['img']:>9.3f} {row['txt']:>9.3f} {row['ent']:>8.3f} "
              f"{row['ov']:>8.3f} {row['ph']:>9.1%} {row['sk']:>11.1%}")
    tag = f"{args.model.split('/')[-1]}_{args.dataset}"
    json.dump({"model": args.model.split('/')[-1], "dataset": args.dataset, "n": n,
               "prompt_entropy": round(pe, 4), "prompt_sink_share": round(ps, 4),
               "by_decile": rows},
              open(os.path.join(args.out, tag + ".json"), "w"), indent=2)
    # RAW per-sample, per-decode-step records -> smooth curves with CI bands for the paper figures
    with open(os.path.join(args.out, tag + "_steps.jsonl"), "w") as fh:
        for i, r in enumerate(allrec):
            fh.write(json.dumps({"sample": i, "n_img": r["n_img"],
                                 "prompt_ent": r["prompt_ent"], "prompt_sink": r["prompt_sink"],
                                 "steps": r["steps"]}) + "\n")


if __name__ == "__main__":
    main()
