"""Same-question format test on A-OKVQA: does the redundancy depend on the output format?

Every A-OKVQA question has four options and ten free-form human answers, so the same question on
the same image can be posed as {multiple choice, open-ended} x {direct, chain of thought}.
Captions of the same image (one sentence, and detailed) extend the comparison to description.
Each arm runs under the three conditions:

    base       normal generation
    gen_ko     image attention severed for the last prompt position and every decode step, so even
               a one-token direct answer is produced without direct image access
    prompt_ko  image attention severed from the last image token onward

Scoring is rule-based (analysis/analyze_format_factorial.py): option letter for multiple choice,
VQA accuracy against the ten human answers for open-ended, object recall and CHAIR for captions.

Needs $LWS_DATA/aokvqa/aokvqa_v1p0_val.json (see data/download_data.py).

Paper: Table 3 and the appendix tables of the format test.

Example (the paper uses --n 600 --n-long 300 for the 2-3B models and --n 400 --n-long 150 for
7B and larger; --arms runs a subset of arms into a separate file, merged with
analysis/merge_format_arms.py):
    python experiments/format_factorial.py --model Qwen/Qwen2.5-VL-7B-Instruct --n 400 --n-long 150
"""
import argparse, ast, json, os, re, sys, time
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from fusion_knockout import KnockoutController
import runner as R

BIG = 10 ** 9
from paths import AOKVQA_JSON                 # $LWS_DATA/aokvqa/aokvqa_v1p0_val.json

MC_DIRECT = "Answer with the option's letter from the given choices directly."
OE_DIRECT = "Answer the question using a single word or phrase."
OE_COT = ("First describe the parts of the image that are relevant to the question, then reason "
          "step by step, and only at the very end state your final answer in the form "
          "'Answer: <answer>' where <answer> is a single word or short phrase.")
CAP_SHORT = "Provide a one-sentence caption for this image."
CAP_LONG = "Describe this image in detail."

LETTER_RE = re.compile(r"\b([A-D])\b")
# the answer must sit on the marker's own line; markdown bold around the marker is tolerated
OE_ANSWER_RE = re.compile(r"answer\**[ \t]*(?:is)?\**[ \t]*[:\-]\**[ \t]*([^\n]+)", re.I)


def load_aokvqa(seed=0):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceM4/A-OKVQA", split="validation").shuffle(seed=seed)
    meta = {q["question_id"]: q for q in json.load(open(AOKVQA_JSON))}
    for ex in ds:
        m = meta[ex["question_id"]]
        choices = list(ex["choices"])
        letters = "ABCD"[: len(choices)]
        opts = "\n".join(f"{L}: {c}" for L, c in zip(letters, choices))
        yield {"qid": ex["question_id"], "image_id": m["image_id"], "image": ex["image"],
               "question": ex["question"], "mc_question": f"{ex['question']}\nOptions:\n{opts}",
               "gt_letter": letters[ex["correct_choice_idx"]],
               "direct_answers": m["direct_answers"],
               "difficult": bool(ex["difficult_direct_answer"])}


def oe_extract(text):
    """Text after the last 'Answer:' marker, first line, trailing punctuation removed."""
    ms = list(OE_ANSWER_RE.finditer(text or ""))
    if not ms:
        return None
    ans = ms[-1].group(1).strip()
    ans = re.sub(r"^\*+|\*+$", "", ans).strip().rstrip(".").strip()
    return ans or None


@torch.no_grad()
def run_arm(model, processor, tok, inputs, max_new, kind):
    """One greedy generation; kind decides extraction. Forcing applies only to the CoT arms, exactly
    as in the paper: if no commitment is stated, append '\\nAnswer:' and read the continuation."""
    out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False, **R.GEN_KWARGS)
    plen = inputs["input_ids"].shape[1]
    seq = out[0]
    text = tok.decode(seq[plen:], skip_special_tokens=True)
    rec = {"text": text, "gen_len": int(seq.shape[0] - plen), "forced": False}
    if kind == "mc_cot":
        _, ans = R.find_answer_letter_pos(tok, seq, plen)
    elif kind == "mc_direct":
        m = LETTER_RE.search(text)
        ans = m.group(1) if m else None
    elif kind == "oe_cot":
        ans = oe_extract(text)
    elif kind == "oe_direct":
        ans = text.strip().split("\n")[0].strip().rstrip(".") or None
    else:
        ans = text.strip()
    if ans is None and kind in ("mc_cot", "oe_cot"):
        fids = tok(R.FORCE_STR, return_tensors="pt", add_special_tokens=False)["input_ids"].to(seq.device)
        cat = torch.cat([seq.unsqueeze(0), fids], dim=1)
        out2 = model.generate(input_ids=cat, attention_mask=torch.ones_like(cat),
                              **R.vision_kwargs(inputs, cat.shape[1]),
                              max_new_tokens=4 if kind == "mc_cot" else 12,
                              do_sample=False, **R.GEN_KWARGS)
        tail = tok.decode(out2[0][plen:], skip_special_tokens=True)
        rec["forced_text"] = tail[len(text):] if tail.startswith(text) else tail
        if kind == "mc_cot":
            _, ans = R.find_answer_letter_pos(tok, out2[0], plen)
        else:
            ans = oe_extract(tail)
        rec["forced"] = True
    rec["answer"] = ans
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n-long", type=int, default=300, help="questions that also get a detailed description")
    ap.add_argument("--max-new", type=int, default=768)
    ap.add_argument("--out", default="results/format_factorial")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--cap-new", type=int, default=0, help="debug: cap every arm's generation length")
    ap.add_argument("--arms", default="", help="comma list: run only these arms, written to "
                    "<model>_<arms>.jsonl (merge into <model>.jsonl afterwards); default: all arms")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    name = args.model.split("/")[-1]
    only = [a for a in args.arms.split(",") if a]
    path = os.path.join(args.out, f"{name}{'_' + '_'.join(only) if only else ''}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                if "error" not in r:          # errored questions are retried on resume
                    done.add(r["qid"])
            except Exception:
                pass

    model, processor, itk = R.load_model(args.model, args.device)
    tok = processor.tokenizer
    ko = KnockoutController(model)
    dtype = next(model.parameters()).dtype
    all_layers = list(range(ko.n_layers))

    ARMS = [  # (arm, prompt text, instruction, max_new)
        ("mc_direct", "mc_question", MC_DIRECT, 8),
        ("oe_direct", "question", OE_DIRECT, 16),
        ("cap_short", None, CAP_SHORT, 60),
        ("mc_cot", "mc_question", R.COT_INSTRUCTION, args.max_new),
        ("oe_cot", "question", OE_COT, args.max_new),
        ("cap_long", None, CAP_LONG, 192),
    ]
    if only:
        assert set(only) <= {a[0] for a in ARMS}, f"unknown arm in {only}"
        ARMS = [a for a in ARMS if a[0] in only]
    fout = open(path, "a")
    t0 = time.time()
    for i, ex in enumerate(load_aokvqa()):
        if i >= args.n:
            break
        if ex["qid"] in done:
            continue
        rec = {k: ex[k] for k in ("qid", "image_id", "question", "gt_letter", "direct_answers", "difficult")}
        rec["order"] = i
        try:
            for arm, qkey, instr, max_new in ARMS:
                if args.cap_new:
                    max_new = min(max_new, args.cap_new)
                if arm == "cap_long" and i >= args.n_long:
                    continue
                if qkey is None:   # caption: the instruction is the whole prompt
                    inputs = R.build_inputs(processor, ex["image"], instr, args.device, dtype, instruction=None)
                else:
                    inputs = R.build_inputs(processor, ex["image"], ex[qkey], args.device, dtype, instruction=instr)
                ids = inputs["input_ids"][0]
                plen = ids.shape[0]
                vis = (ids == itk).nonzero(as_tuple=True)[0]
                vp = vis.to(args.device)
                conds = {"base": None,
                         "gen_ko": (plen - 1, BIG),
                         "prompt_ko": (int(vis.max()) + 1, BIG)}
                rec[arm] = {}
                for cname, win in conds.items():
                    if win:
                        ko.set(all_layers, win[0], win[1], vp)
                    try:
                        rec[arm][cname] = run_arm(model, processor, tok, inputs, max_new, arm)
                    finally:
                        ko.clear()
        except Exception as e:
            ko.clear()
            rec["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        fout.write(json.dumps(rec) + "\n"); fout.flush()
        if (i + 1) % 10 == 0:
            print(f"[{name} {i+1}/{args.n}] {(time.time()-t0)/60:.1f} min", flush=True)
    fout.close()
    print("DONE", name)


if __name__ == "__main__":
    main()
