r"""Path-specific controls, layer-restricted blinding and sampling baselines on MMStar.

Scored against the stored core runs (sighted and generation-blind letters come from
results/core_*; greedy decoding makes the stored sighted run exactly reproducible, which this
script spot-checks with --check-base). All conditions act on the generated tokens:

    vz          image keys get zero weight after the softmax, no renormalization (content removed,
                no attention mass moved to text)
    mv          image values replaced by their mean, attention unchanged
    swap        image keys and values replaced by those of a different MMStar image resized to the
                same size (same token layout and positions): on-manifold attention, wrong content
    swap_self   swap with the item's own image; must reproduce the sighted run (protocol check)
    band_early / band_mid / band_late
                generation-blinding restricted to the first, middle or last third of the layers
    rel_half / irr_half
                generation-blinding restricted to the half of the image tokens the question attends
                to most / least (attention from the text after the image, summed over layers and
                heads, sighted prompt)
    sample1..k  temperature-sampled generations without intervention (self-consistency baseline)

Paper: appendix tables "Cost of generation-time controls", attention halves, layer bands, and
"Survival probe against self-consistency".

Example:
    python experiments/path_controls.py --model Qwen/Qwen2.5-VL-7B-Instruct --tag qwen25_7b \
        --conds vz,mv,swap --n 600
"""
import argparse, hashlib, json, os, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController, _find_language_model
import runner as R
import data as D

BIG = 10 ** 9


def stored_core(tag):
    base = os.path.join(os.path.dirname(__file__), "..", "results")
    fix = os.path.join(base, f"core_{tag}_mmstar_fix", "freerun.jsonl")
    f = fix if os.path.exists(fix) else os.path.join(base, f"core_{tag}_mmstar", "freerun.jsonl")
    out = {}
    for line in open(f):
        r = json.loads(line)
        if "error" in r:
            continue
        out[r["index"]] = {"base": r["base"].get("letter"), "gen_ko": r["gen_ko"].get("letter"),
                           "base_text": r["base"].get("text")}
    return out, f


@torch.no_grad()
def donor_kv(model, inputs):
    """Per-layer (keys, values) of a prefill, read from the KV cache (post-RoPE, kv-head layout)."""
    kw = dict(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=True)
    kw.update(R.vision_kwargs(inputs))
    cache = model(**kw).past_key_values
    return [(l.keys, l.values) for l in cache.layers]


@torch.no_grad()
def question_attention(model, inputs, qpos, vp):
    """Attention each image token receives from the question rows in a sighted prompt pass, summed over
    layers and heads (read from the attention modules, which return their weights)."""
    tot = torch.zeros(len(vp), device=vp.device, dtype=torch.float32)

    def hook(mod, args, out):
        w = out[1] if isinstance(out, tuple) and len(out) > 1 else None
        if w is not None:
            tot.add_(w[0][:, qpos][:, :, vp].float().sum(dim=(0, 1)))

    hs = [l.self_attn.register_forward_hook(hook) for l in _find_language_model(model).layers]
    try:
        kw = dict(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"], use_cache=False)
        kw.update(R.vision_kwargs(inputs))
        model(**kw)
    finally:
        for h in hs:
            h.remove()
    if not tot.any():
        raise RuntimeError("attention modules returned no weights")
    return tot


@torch.no_grad()
def sample_letter(model, processor, inputs, max_new, seed, temperature):
    torch.manual_seed(seed)
    tok = processor.tokenizer
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=True, temperature=temperature,
                         top_p=1.0, top_k=0, **R.GEN_KWARGS)
    plen = inputs["input_ids"].shape[1]
    _, letter = R.find_answer_letter_pos(tok, out[0], plen)
    forced = False
    if letter is None:
        fids = tok(R.FORCE_STR, return_tensors="pt", add_special_tokens=False)["input_ids"].to(out.device)
        cat = torch.cat([out[0].unsqueeze(0), fids], dim=1)
        out2 = model.generate(input_ids=cat, attention_mask=torch.ones_like(cat),
                              **R.vision_kwargs(inputs, cat.shape[1]), max_new_tokens=4,
                              do_sample=False, **R.GEN_KWARGS)
        _, letter = R.find_answer_letter_pos(tok, out2[0], plen)
        forced = True
    return letter, forced


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="core run tag, e.g. qwen25_3b")
    ap.add_argument("--conds", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--check-base", type=int, default=10, help="re-generate base on this many samples")
    ap.add_argument("--out", default="results/path_controls")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    conds = args.conds.split(",")
    store, store_path = stored_core(args.tag)
    print(f"stored core: {store_path}", flush=True)

    # materialize the first n+1 samples so each sample can borrow the NEXT sample's image as swap donor
    exs = []
    for ex in D.load("mmstar", seed=0):
        exs.append(ex)
        if len(exs) > args.n:
            break

    model, processor, itk = R.load_model(args.model, args.device)
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    nL = ko.n_layers
    thirds = {"band_early": range(0, nL // 3), "band_mid": range(nL // 3, 2 * nL // 3),
              "band_late": range(2 * nL // 3, nL)}

    name = args.model.split("/")[-1]
    path = os.path.join(args.out, f"{name}_mmstar.jsonl")
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
            except Exception:                           # a line cut short by a killed run
                continue
            done[r["index"]] = r
    fout = open(path, "a")
    t0 = time.time()
    for i in range(min(args.n, len(exs) - 1)):
        ex, dn = exs[i], exs[i + 1]
        st = store.get(ex["index"])
        if st is None or st["base"] is None:
            continue
        prev = done.get(ex["index"], {})
        todo = [c for c in conds if c not in prev]
        if i < args.check_base and "base_check" not in prev:
            todo = ["base_check"] + todo
        if not todo:
            continue
        rec = {"index": ex["index"], "gt": ex["answer"], "category": ex.get("category", ""),
               "base": st["base"], "gen_ko": st["gen_ko"]}
        try:
            inputs = R.build_inputs(processor, ex["image"], ex["question"], args.device, dtype)
            ids = inputs["input_ids"][0]
            plen = ids.shape[0]
            vp = (ids == itk).nonzero(as_tuple=True)[0].to(args.device)
            halves = None
            for c in todo:
                if c == "base_check":
                    g = R.generate_and_extract(model, processor, inputs, args.max_new)
                    rec[c] = {"letter": g["letter"], "text_match": g["text"] == st["base_text"]}
                    continue
                if c.startswith("sample"):
                    j = int(c[len("sample"):])
                    let, forced = sample_letter(model, processor, inputs, args.max_new,
                                                seed=int(hashlib.md5(f"{ex['index']}-{j}".encode()).hexdigest()[:8], 16), temperature=args.temperature)
                    rec[c] = {"letter": let, "forced": forced}
                    continue
                if c in ("swap", "swap_self"):
                    img = ex["image"] if c == "swap_self" else dn["image"].convert("RGB").resize(ex["image"].size)
                    dinp = R.build_inputs(processor, img, ex["question"], args.device, dtype)
                    if not torch.equal(dinp["input_ids"], inputs["input_ids"]):
                        rec[c] = {"letter": None, "skipped": "token layout differs"}
                        continue
                    ko.set_swap(plen, vp, [(k[:, :, vp], v[:, :, vp]) for k, v in donor_kv(model, dinp)])
                elif c == "vz":
                    ko.set_value_zero(plen, vp)
                elif c == "mv":
                    ko.set_mean_value(plen, vp)
                elif c in thirds:
                    ko.set(list(thirds[c]), plen, BIG, vp)
                elif c in ("rel_half", "irr_half"):
                    if halves is None:
                        qpos = torch.arange(int(vp.max()) + 1, plen, device=args.device)
                        order = torch.argsort(question_attention(model, inputs, qpos, vp), descending=True)
                        k = len(vp) // 2
                        halves = {"rel_half": vp[order[:k]], "irr_half": vp[order[k:]]}
                    ko.set(list(range(nL)), plen, BIG, halves[c])
                else:
                    raise ValueError(c)
                try:
                    g = R.generate_and_extract(model, processor, inputs, args.max_new)
                finally:
                    ko.clear()
                rec[c] = {"letter": g["letter"], "forced": g["forced"], "gen_len": int(g["full_ids"].shape[0] - plen)}
                if c == "swap_self":
                    rec[c]["text_match"] = g["text"] == st["base_text"]
        except Exception as e:
            ko.clear()
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 25 == 0:
            print(f"[{name} {i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print("DONE", name, args.conds)


if __name__ == "__main__":
    main()
