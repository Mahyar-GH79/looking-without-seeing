"""Locations of local data files that are not fetched from the Hugging Face Hub.

Benchmarks (MMStar, MathVista, MMMU, the Karpathy COCO and Flickr30k test splits, A-OKVQA) and
model weights are downloaded by the `datasets` / `transformers` libraries on first use; set
HF_HOME to choose where they are cached. A few files come from their original releases instead
and live under one data root:

    $LWS_DATA/coco/annotations/instances_val2014.json   CHAIR ground-truth objects
    $LWS_DATA/coco/annotations/captions_val2014.json    A-OKVQA caption references (format test)
    $LWS_DATA/coco/val2014/                             COCO images (qualitative examples only)
    $LWS_DATA/aokvqa/aokvqa_v1p0_val.json               A-OKVQA metadata (free-form answers)

LWS_DATA defaults to <repo>/data. `python data/download_data.py` fills it in.
"""
import os

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.environ.get("LWS_DATA", os.path.join(REPO, "data"))

COCO_ANN_DIR = os.path.join(DATA, "coco", "annotations")
COCO_INSTANCES = os.path.join(COCO_ANN_DIR, "instances_val2014.json")
COCO_CAPTIONS = os.path.join(COCO_ANN_DIR, "captions_val2014.json")
COCO_IMAGES = os.path.join(DATA, "coco", "val2014")
AOKVQA_JSON = os.path.join(DATA, "aokvqa", "aokvqa_v1p0_val.json")
