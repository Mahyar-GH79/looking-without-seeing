"""Download the data the experiments use. Idempotent; safe to re-run.

1. Hugging Face datasets, cached under $HF_HOME (fetched on first use anyway; this pre-caches them):
       Lin-Chen/MMStar (val), AI4Math/MathVista (testmini), MMMU/MMMU (validation, 30 subjects),
       nlphuji/mscoco_2014_5k_test_image_text_retrieval (Karpathy COCO test),
       nlphuji/flickr30k (Karpathy Flickr30k test), HuggingFaceM4/A-OKVQA (validation)
2. Files from the original releases, under $LWS_DATA (default ./data), see src/paths.py:
       coco/annotations/instances_val2014.json, captions_val2014.json   (COCO 2014 annotations)
       aokvqa/aokvqa_v1p0_val.json                                      (A-OKVQA metadata)
3. Optional, --coco-images: the COCO val2014 images (about 6 GB), needed only for the
   qualitative caption examples (analysis/make_qual_boxes.py).

Usage:
    python data/download_data.py [--skip-hub] [--coco-images]
"""
import argparse, io, os, sys, tarfile, urllib.request, zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import paths  # noqa: E402

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2014.zip"
COCO_VAL_URL = "http://images.cocodataset.org/zips/val2014.zip"
AOKVQA_URL = "https://prior-datasets.s3.us-east-2.amazonaws.com/aokvqa/aokvqa_v1p0.tar.gz"


def hub():
    from datasets import load_dataset
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from data import MMMU_SUBJECTS
    jobs = [("Lin-Chen/MMStar", None, "val"), ("AI4Math/MathVista", None, "testmini"),
            ("nlphuji/mscoco_2014_5k_test_image_text_retrieval", None, "test"),
            ("nlphuji/flickr30k", None, "test"), ("HuggingFaceM4/A-OKVQA", None, "validation")]
    jobs += [("MMMU/MMMU", s, "validation") for s in MMMU_SUBJECTS]
    for repo, cfg, split in jobs:
        ds = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
        print(f"ok  {repo} {cfg or ''} {split}: {len(ds)} rows", flush=True)


def coco_annotations():
    need = [paths.COCO_INSTANCES, paths.COCO_CAPTIONS]
    if all(os.path.exists(p) for p in need):
        print("ok  COCO annotations already present"); return
    os.makedirs(paths.COCO_ANN_DIR, exist_ok=True)
    print("downloading COCO 2014 annotations (about 250 MB) ...", flush=True)
    buf = io.BytesIO(urllib.request.urlopen(COCO_ANN_URL).read())
    with zipfile.ZipFile(buf) as z:
        for name in ("annotations/instances_val2014.json", "annotations/captions_val2014.json"):
            with z.open(name) as fi, open(os.path.join(paths.COCO_ANN_DIR, os.path.basename(name)), "wb") as fo:
                fo.write(fi.read())
    print("ok  COCO annotations ->", paths.COCO_ANN_DIR)


def aokvqa():
    if os.path.exists(paths.AOKVQA_JSON):
        print("ok  A-OKVQA metadata already present"); return
    os.makedirs(os.path.dirname(paths.AOKVQA_JSON), exist_ok=True)
    print("downloading A-OKVQA metadata ...", flush=True)
    buf = io.BytesIO(urllib.request.urlopen(AOKVQA_URL).read())
    with tarfile.open(fileobj=buf, mode="r:gz") as t:
        m = next(x for x in t.getmembers() if x.name.endswith("aokvqa_v1p0_val.json"))
        with open(paths.AOKVQA_JSON, "wb") as fo:
            fo.write(t.extractfile(m).read())
    print("ok  A-OKVQA ->", paths.AOKVQA_JSON)


def coco_images():
    if os.path.isdir(paths.COCO_IMAGES) and os.listdir(paths.COCO_IMAGES):
        print("ok  COCO val2014 images already present"); return
    dst = os.path.dirname(paths.COCO_IMAGES)
    os.makedirs(dst, exist_ok=True)
    tmp = os.path.join(dst, "val2014.zip")
    print("downloading COCO val2014 images (about 6 GB) ...", flush=True)
    urllib.request.urlretrieve(COCO_VAL_URL, tmp)
    with zipfile.ZipFile(tmp) as z:
        z.extractall(dst)
    os.remove(tmp)
    print("ok  COCO images ->", paths.COCO_IMAGES)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-hub", action="store_true", help="do not pre-cache the Hugging Face datasets")
    ap.add_argument("--coco-images", action="store_true", help="also download COCO val2014 images")
    a = ap.parse_args()
    if not a.skip_hub:
        hub()
    coco_annotations()
    aokvqa()
    if a.coco_images:
        coco_images()
    print("done")
