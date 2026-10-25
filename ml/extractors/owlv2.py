"""Step 1, Phase 1 version: find clues with OWLv2 (tagged TOOL; the BASELINE for our Phase 5 detector).

OWLv2 (google/owlv2-base-patch16-ensemble, Apache 2.0) is an open-vocabulary detector: instead of a
fixed class list, it takes text queries and scores every candidate box in the image against each
query. We ask for the object types GeoGuessr players use as country clues.

Output: one Clue per box with type "box", raw = the query that matched, score = OWLv2's
confidence, probs = None (a box is not country evidence by itself). Boxes are kept down to a low
floor (MIN_SCORE) so per-class thresholds can be chosen later from the cache without re-running;
overlapping boxes of the same class are merged with non-maximum suppression (NMS: keep the
highest-scoring box, drop others that overlap it by more than IOU).
"""

import torch
from PIL import Image
from torchvision.ops import batched_nms
from transformers import Owlv2ForObjectDetection, Owlv2Processor

from ml.clues import Clue
from ml.extractors.base import Extractor
from ml.extractors.streetclip import pick_device

MODEL_ID = "google/owlv2-base-patch16-ensemble"
QUERIES = {  # clue name -> text query sent to OWLv2
    "bollard": "a roadside bollard",
    "utility_pole": "a utility pole",
    "license_plate": "a car license plate",
    "road_sign": "a road sign",
    "street_name_sign": "a street name sign",
    "shop_sign": "a shop sign with text",
    "text": "text",
    "chevron": "a chevron sign on a curve",
    "guardrail": "a guardrail",
    "car": "a car",
}
# Score from which boxes are mostly the real object, read off contact sheets of dev crops
# (scripts/clue_sheets.py). The cache keeps everything down to MIN_SCORE; use kept() to filter.
# "chevron" has no threshold: the query mostly finds painted road lines, and real chevron
# signs already come through "road_sign".
THRESHOLDS = {
    "bollard": 0.30, "utility_pole": 0.20, "license_plate": 0.25, "road_sign": 0.30,
    "street_name_sign": 0.20, "shop_sign": 0.15, "text": 0.15, "guardrail": 0.30, "car": 0.30,
}
TEXT_CLASSES = {"street_name_sign", "shop_sign", "text", "road_sign"}  # boxes sent to OCR in 1d
MIN_SCORE = 0.05
IOU = 0.5
MAX_PER_CLASS = 15


def kept(clues: list[Clue]) -> list[Clue]:
    """Boxes at or above their class threshold."""
    return [c for c in clues if c.type == "box" and c.raw in THRESHOLDS and c.score >= THRESHOLDS[c.raw]]


class OWLv2Extractor(Extractor):
    name = "owlv2"
    version = "1"

    def __init__(self):
        self.device = pick_device()
        self.model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID).to(self.device).eval()
        self.processor = Owlv2Processor.from_pretrained(MODEL_ID)
        self.labels = list(QUERIES)
        self.text = self.processor(text=[list(QUERIES.values())], return_tensors="pt").to(self.device)

    @torch.no_grad()
    def __call__(self, image: Image.Image, upstream=None) -> list[Clue]:
        px = self.processor(images=image, return_tensors="pt").to(self.device)
        out = self.model(**self.text, **px)
        # OWLv2 pads the image to a square (bottom/right) before resizing, so boxes are in the
        # padded square's coordinates: scale to max(w, h) on both axes.
        side = max(image.size)
        res = self.processor.image_processor.post_process_object_detection(
            out, threshold=MIN_SCORE, target_sizes=torch.tensor([[side, side]], device=self.device))[0]
        boxes, scores, labels = res["boxes"].cpu(), res["scores"].cpu(), res["labels"].cpu()
        keep = batched_nms(boxes, scores, labels, IOU)
        clues, per_class = [], {}
        w, h = image.size
        for k in keep.tolist():  # batched_nms returns indices sorted by score
            lab = self.labels[labels[k]]
            if per_class.get(lab, 0) >= MAX_PER_CLASS:
                continue
            per_class[lab] = per_class.get(lab, 0) + 1
            x0, y0, x1, y1 = boxes[k].clamp(min=0).tolist()
            clues.append(Clue(type="box", source=self.name, probs=None, raw=lab, score=round(float(scores[k]), 4),
                              box=(round(x0, 1), round(y0, 1), round(min(x1, w), 1), round(min(y1, h), 1))))
        return clues
