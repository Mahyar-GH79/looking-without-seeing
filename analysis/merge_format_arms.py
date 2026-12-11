"""Merge a separately run detailed-caption arm into the main format-test file of one model.

experiments/format_factorial.py --arms cap_long --out results/format_factorial_caplong writes
<model>_cap_long.jsonl. This merges those records into results/format_factorial/<model>.jsonl by
question id, after strict checks (same order and image per question, all three conditions present,
no existing cap_long arm); the original file is kept as <model>.jsonl.bak_pre_caplong. Used for the
detailed captions of Qwen2.5-VL-32B, which were run as a separate job.

Usage:
    python analysis/merge_format_arms.py --model Qwen2.5-VL-32B-Instruct --expect 150 [--dry-run]
"""
import argparse, json, os, shutil

RES = os.path.join(os.path.dirname(__file__), "..", "results")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="file stem, e.g. Qwen2.5-VL-32B-Instruct")
    ap.add_argument("--expect", type=int, default=150, help="number of cap_long questions expected")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    main_f = os.path.join(RES, "format_factorial", f"{a.model}.jsonl")
    cap_f = os.path.join(RES, "format_factorial_caplong", f"{a.model}_cap_long.jsonl")
    main_rows = [json.loads(l) for l in open(main_f)]
    cap = {}
    for l in open(cap_f):
        r = json.loads(l)
        if "error" in r:      # a failed attempt (e.g. OOM); format_factorial retries it on resume
            continue
        assert set(r["cap_long"]) == {"base", "gen_ko", "prompt_ko"}, r["qid"]
        cap[r["qid"]] = r     # last successful record per qid
    assert len(cap) == a.expect, f"{len(cap)} cap_long records, expected {a.expect}"
    by_q = {r["qid"]: r for r in main_rows}
    for q, r in cap.items():
        m = by_q.get(q)
        assert m is not None, f"qid {q} not in main file"
        assert m["order"] == r["order"] and m["image_id"] == r["image_id"], f"order/image mismatch for {q}"
        assert "cap_long" not in m, f"main record {q} already has cap_long"
    assert sorted(r["order"] for r in cap.values()) == list(range(a.expect)), "cap_long must cover orders 0..expect-1"
    for m in main_rows:
        if m["qid"] in cap:
            m["cap_long"] = cap[m["qid"]]["cap_long"]
    print(f"merging {len(cap)} cap_long records into {main_f} ({len(main_rows)} rows)")
    if a.dry_run:
        return
    shutil.copy2(main_f, main_f + ".bak_pre_caplong")
    with open(main_f, "w") as f:
        for m in main_rows:
            f.write(json.dumps(m) + "\n")
    print("done; backup at", main_f + ".bak_pre_caplong")


if __name__ == "__main__":
    main()
