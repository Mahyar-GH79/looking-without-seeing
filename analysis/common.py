"""Shared helpers for the CPU analyses: where results and outputs live, and how to read a core run.

A core run is the three-condition free-running experiment (experiments/core_knockout.py) for one
model and one benchmark, stored as results/core_<tag>_<dataset>/freerun.jsonl (one JSON record per
sample: ground truth, and for each of base / gen_ko / prompt_ko the extracted letter, whether it is
correct, and, in full runs, the generated text).

All scripts read <repo>/results. Generated tables, figures and logs go to <repo>/outputs, or to
$LWS_OUTPUTS when set.
"""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
OUT = os.environ.get("LWS_OUTPUTS", os.path.join(ROOT, "outputs"))
MODE = "default"      # kept for call-site compatibility; there is a single corpus


def core_file(tag, ds):
    """Path of the core run for model tag (e.g. qwen25_7b) and dataset (mmstar, mathvista, mmmu)."""
    return os.path.join(RES, f"core_{tag}_{ds}", "freerun.jsonl")


def core_records(tag, ds, mode=None):
    """Raw JSON records of one core run, in file order ([] if the run does not exist)."""
    f = core_file(tag, ds)
    if not os.path.exists(f):
        return []
    return [json.loads(l) for l in open(f)]


def core_source(tag, ds, mode=None):
    """Repository-relative path of the file a core run is read from."""
    return os.path.relpath(core_file(tag, ds), ROOT)
