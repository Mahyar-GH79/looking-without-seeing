"""Benchmark loaders: one generator per dataset, yielding a uniform record per item.

Every loader yields dicts with: index (stable id, e.g. "mmstar-17"), image (PIL), question text
with the options, the option letters, the ground-truth letter and the category. Datasets are
fetched from the Hugging Face Hub on first use (MMStar "Lin-Chen/MMStar" val; MathVista
"AI4Math/MathVista" testmini, multiple-choice items; MMMU "MMMU/MMMU" validation, single-image
multiple-choice items). Iteration order uses a fixed seed (0).

MMMU_SHUFFLE=1 yields the same MMMU items in a seeded random order, so a run that is stopped early
is a random subsample rather than the first few subjects (a complete run is unchanged). It was set
for the InternVL3-14B and Qwen2.5-VL-32B MMMU runs.
"""
import os as _os
import string
from datasets import load_dataset

MAX_OPTIONS = 8  # A..H


def _format_mc(question, choices):
    letters = string.ascii_uppercase[: len(choices)]
    opts = "\n".join(f"{L}: {c}" for L, c in zip(letters, choices))
    return f"{question}\nOptions:\n{opts}", letters


def load_mmstar(split="val", seed=0):
    ds = load_dataset("Lin-Chen/MMStar", split=split).shuffle(seed=seed)
    for ex in ds:
        yield {"index": f"mmstar-{ex['index']}", "image": ex["image"],
               "question": ex["question"], "answer": ex["answer"], "letters": "ABCD",
               "category": ex["category"]}


def load_scienceqa(split="validation", seed=0):
    ds = load_dataset("derek-thomas/ScienceQA", split=split).shuffle(seed=seed)
    for i, ex in enumerate(ds):
        if ex["image"] is None or not ex["choices"] or len(ex["choices"]) < 2:
            continue
        if len(ex["choices"]) > MAX_OPTIONS:
            continue
        q, letters = _format_mc(ex["question"], ex["choices"])
        yield {"index": f"scienceqa-{i}", "image": ex["image"], "question": q,
               "answer": letters[ex["answer"]], "letters": letters,
               "category": ex.get("subject", "")}


def load_mathvista(split="testmini", seed=0):
    ds = load_dataset("AI4Math/MathVista", split=split).shuffle(seed=seed)
    for ex in ds:
        if ex["question_type"] != "multi_choice" or not ex.get("choices"):
            continue
        if len(ex["choices"]) > MAX_OPTIONS:
            continue
        q, letters = _format_mc(ex["question"], ex["choices"])
        try:
            ans_letter = letters[ex["choices"].index(ex["answer"])]
        except ValueError:
            continue
        yield {"index": f"mathvista-{ex['pid']}", "image": ex["decoded_image"],
               "question": q, "answer": ans_letter, "letters": letters,
               "category": ex.get("metadata", {}).get("category", "")}


MMMU_SUBJECTS = [  # the 30 configs, in the (alphabetical) order the Hub lists them
    "Accounting", "Agriculture", "Architecture_and_Engineering", "Art", "Art_Theory",
    "Basic_Medical_Science", "Biology", "Chemistry", "Clinical_Medicine", "Computer_Science", "Design",
    "Diagnostics_and_Laboratory_Medicine", "Economics", "Electronics", "Energy_and_Power", "Finance",
    "Geography", "History", "Literature", "Manage", "Marketing", "Materials", "Math",
    "Mechanical_Engineering", "Music", "Pharmacy", "Physics", "Psychology", "Public_Health", "Sociology"]


def load_mmmu(split="validation", seed=0):
    """Subjects in Hub order by default. MMMU_SHUFFLE=1 yields the SAME items in a seeded random order, so a
    run stopped early is a random subsample rather than the first few subjects (a full run is unchanged)."""
    if _os.environ.get("MMMU_SHUFFLE"):
        import random as _random
        items = list(_iter_mmmu(split))
        _random.Random(seed).shuffle(items)
        yield from items
    else:
        yield from _iter_mmmu(split)


def _iter_mmmu(split="validation"):
    import re as _re
    # fixed list rather than get_dataset_config_names, which returns ['default'] in offline mode
    for cfg in MMMU_SUBJECTS:
        ds = load_dataset("MMMU/MMMU", cfg, split=split)
        for i, ex in enumerate(ds):
            if ex["question_type"] != "multiple-choice":
                continue
            try:
                opts = eval(ex["options"]) if isinstance(ex["options"], str) else ex["options"]
            except Exception:
                continue
            if not (2 <= len(opts) <= MAX_OPTIONS):
                continue
            # single-image only (our pipeline handles one image)
            if ex.get("image_2") is not None or ex.get("image_1") is None:
                continue
            q = _re.sub(r"<image \d+>", "", ex["question"]).strip()
            q, letters = _format_mc(q, opts)
            if ex["answer"] not in letters:
                continue
            yield {"index": f"mmmu-{cfg}-{i}", "image": ex["image_1"], "question": q,
                   "answer": ex["answer"], "letters": letters, "category": cfg}


def load_pope(split="test", seed=0):
    # Vision-REQUIRED object-presence task; recast as 2-option MC to reuse the MC pipeline.
    # Balanced yes/no by construction; chance = 50%. LLaVA-family is competent here (~85%),
    # so vision genuinely drives answers -> prompt-knockout asymmetry is measurable.
    ds = load_dataset("lmms-lab/POPE", split=split).shuffle(seed=seed)
    for i, ex in enumerate(ds):
        ans = "A" if ex["answer"].strip().lower() == "yes" else "B"
        q = f"{ex['question']}\nOptions:\nA: Yes\nB: No"
        yield {"index": f"pope-{ex['question_id']}-{i}", "image": ex["image"],
               "question": q, "answer": ans, "letters": "AB",
               "category": ex["category"]}


LOADERS = {"mmstar": load_mmstar, "scienceqa": load_scienceqa,
           "mathvista": load_mathvista, "pope": load_pope, "mmmu": load_mmmu}


def load(name, seed=0):
    return LOADERS[name](seed=seed)
