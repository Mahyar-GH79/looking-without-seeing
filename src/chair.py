"""CHAIR: rule-based object-hallucination metric for image captioning (Rohrbach et al., 2018).

No model is used as a judge. A caption is parsed for mentions of the 80 COCO object categories
(with a curated synonym list) and compared with the objects annotated in the image
(COCO instances_val2014.json, located through src/paths.py):

    CHAIR_i = hallucinated object mentions / object mentions          (instance level)
    CHAIR_s = captions with >= 1 hallucinated object / captions       (sentence level)
    recall  = annotated objects that are mentioned / annotated objects

Lower CHAIR is better; recall guards against captions that simply mention fewer objects.
"""
import json
import re

from paths import COCO_INSTANCES as ANN       # $LWS_DATA/coco/annotations/instances_val2014.json

# Curated synonym map (COCO category -> surface forms), following the standard CHAIR list.
SYNONYMS = {
    "person": ["person", "people", "man", "woman", "men", "women", "child", "children", "boy",
               "girl", "kid", "guy", "lady", "player", "skier", "surfer", "rider"],
    "bicycle": ["bicycle", "bike", "bicycles", "bikes"],
    "car": ["car", "cars", "automobile"], "motorcycle": ["motorcycle", "motorbike"],
    "airplane": ["airplane", "plane", "aircraft", "jet"], "bus": ["bus", "buses"],
    "train": ["train", "trains"], "truck": ["truck", "trucks"], "boat": ["boat", "boats", "ship"],
    "traffic light": ["traffic light", "stoplight"], "fire hydrant": ["fire hydrant", "hydrant"],
    "stop sign": ["stop sign"], "parking meter": ["parking meter"], "bench": ["bench", "benches"],
    "bird": ["bird", "birds"], "cat": ["cat", "cats", "kitten"], "dog": ["dog", "dogs", "puppy"],
    "horse": ["horse", "horses"], "sheep": ["sheep"], "cow": ["cow", "cows", "cattle"],
    "elephant": ["elephant", "elephants"], "bear": ["bear", "bears"], "zebra": ["zebra", "zebras"],
    "giraffe": ["giraffe", "giraffes"], "backpack": ["backpack", "backpacks"],
    "umbrella": ["umbrella", "umbrellas"], "handbag": ["handbag", "purse"], "tie": ["tie", "necktie"],
    "suitcase": ["suitcase", "luggage"], "frisbee": ["frisbee"], "skis": ["skis", "ski"],
    "snowboard": ["snowboard"], "sports ball": ["ball", "balls"], "kite": ["kite", "kites"],
    "baseball bat": ["baseball bat", "bat"], "baseball glove": ["baseball glove", "glove", "mitt"],
    "skateboard": ["skateboard"], "surfboard": ["surfboard"], "tennis racket": ["tennis racket", "racket"],
    "bottle": ["bottle", "bottles"], "wine glass": ["wine glass"], "cup": ["cup", "cups", "mug"],
    "fork": ["fork", "forks"], "knife": ["knife", "knives"], "spoon": ["spoon", "spoons"],
    "bowl": ["bowl", "bowls"], "banana": ["banana", "bananas"], "apple": ["apple", "apples"],
    "sandwich": ["sandwich", "sandwiches"], "orange": ["orange", "oranges"],
    "broccoli": ["broccoli"], "carrot": ["carrot", "carrots"], "hot dog": ["hot dog", "hotdog"],
    "pizza": ["pizza", "pizzas"], "donut": ["donut", "doughnut", "donuts"], "cake": ["cake", "cakes"],
    "chair": ["chair", "chairs"], "couch": ["couch", "sofa"], "potted plant": ["potted plant", "plant"],
    "bed": ["bed", "beds"], "dining table": ["dining table", "table"], "toilet": ["toilet"],
    "tv": ["tv", "television"], "laptop": ["laptop"], "mouse": ["mouse"], "remote": ["remote"],
    "keyboard": ["keyboard"], "cell phone": ["cell phone", "phone", "smartphone"],
    "microwave": ["microwave"], "oven": ["oven"], "toaster": ["toaster"], "sink": ["sink", "sinks"],
    "refrigerator": ["refrigerator", "fridge"], "book": ["book", "books"], "clock": ["clock", "clocks"],
    "vase": ["vase", "vases"], "scissors": ["scissors"], "teddy bear": ["teddy bear", "teddy"],
    "hair drier": ["hair drier", "hair dryer"], "toothbrush": ["toothbrush"],
}


class Chair:
    def __init__(self, ann=ANN):
        data = json.load(open(ann))
        self.id2cat = {c["id"]: c["name"] for c in data["categories"]}
        self.img_objs = {}   # image_id -> set(category names)
        for a in data["annotations"]:
            self.img_objs.setdefault(a["image_id"], set()).add(self.id2cat[a["category_id"]])
        # word -> canonical category
        self.word2cat = {}
        for cat, words in SYNONYMS.items():
            for w in words:
                self.word2cat[w] = cat

    def mentioned(self, caption):
        text = " " + re.sub(r"[^a-z ]", " ", caption.lower()) + " "
        found = set()
        for w, cat in self.word2cat.items():
            if f" {w} " in text or (len(w.split()) == 1 and f" {w}s " in text):
                found.add(cat)
        return found

    def score_caption(self, caption, image_id):
        gt = self.img_objs.get(image_id, set())
        ment = self.mentioned(caption)
        hall = ment - gt
        return {"mentioned": len(ment), "hallucinated": len(hall),
                "gt": len(gt), "recalled": len(ment & gt),
                "hall_objs": sorted(hall)}

    def aggregate(self, records):
        """records: list of score_caption dicts. Returns CHAIR_s, CHAIR_i, recall."""
        tot_ment = sum(r["mentioned"] for r in records)
        tot_hall = sum(r["hallucinated"] for r in records)
        tot_gt = sum(r["gt"] for r in records)
        tot_rec = sum(r["recalled"] for r in records)
        n = len(records)
        chair_s = sum(1 for r in records if r["hallucinated"] > 0) / n if n else 0.0
        chair_i = tot_hall / tot_ment if tot_ment else 0.0
        recall = tot_rec / tot_gt if tot_gt else 0.0
        return {"CHAIR_s": round(chair_s, 4), "CHAIR_i": round(chair_i, 4),
                "recall": round(recall, 4), "avg_len_objs": round(tot_ment / n, 2) if n else 0,
                "n": n}
