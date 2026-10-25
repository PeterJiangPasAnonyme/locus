"""Whole-scene specialist, Phase 1 version: StreetCLIP zero-shot (tagged BASELINE).

StreetCLIP (geolocal/StreetCLIP, CC BY-NC 4.0) is OpenAI's CLIP ViT-L/14-336 further trained on
1.1M street-level photos with captions naming their city/region/country.

CLIP has two encoders that map an image and a sentence to vectors in the same space; matching
pairs point in similar directions. Zero-shot classification (no training on our data):
  1. Once: encode one sentence per country, "A Street View photo in France." etc.
  2. Per photo: encode the image, take the cosine similarity to every country sentence.
  3. Multiply by the model's learned scale (~100) and softmax -> probability per country.

The normalized image embedding is kept in the clue (`extra["emb"]`), so prompt variants can be
re-scored later from the cache without re-running the image encoder.
"""

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from ml.clues import Clue, countries
from ml.data.country_names import country_name
from ml.extractors.base import Extractor

MODEL_ID = "geolocal/StreetCLIP"
TEMPLATE = "A Street View photo in {}."
# Prompt-only names. StreetCLIP's captions name US states, so "Georgia" means the state:
# on dev, 29 of 140 US photos (all 14 from the state of Georgia) were called the country.
PROMPT_NAMES = {"GE": "Georgia, the Caucasus"}


def pick_device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


class StreetCLIPExtractor(Extractor):
    name = "streetclip"
    version = "2"

    def __init__(self, template: str = TEMPLATE):
        self.device = pick_device()
        self.model = CLIPModel.from_pretrained(MODEL_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(MODEL_ID)
        self.scale = self.model.logit_scale.exp().item()
        names = [PROMPT_NAMES.get(c, country_name(c)) for c in countries()]
        self.text_emb = self.encode_text([template.format(n) for n in names])

    @torch.no_grad()
    def encode_text(self, prompts: list[str]) -> torch.Tensor:
        t = self.processor(text=prompts, return_tensors="pt", padding=True).to(self.device)
        e = self.model.get_text_features(**t)
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        return torch.nn.functional.normalize(e, dim=-1)

    @torch.no_grad()
    def encode_image(self, image: Image.Image) -> torch.Tensor:
        x = self.processor(images=image, return_tensors="pt").to(self.device)
        e = self.model.get_image_features(**x)
        e = e if isinstance(e, torch.Tensor) else e.pooler_output
        return torch.nn.functional.normalize(e, dim=-1)[0]

    def __call__(self, image: Image.Image, upstream=None) -> list[Clue]:
        emb = self.encode_image(image)
        probs = (self.scale * self.text_emb @ emb).softmax(dim=0).cpu().double().numpy()
        return [Clue(type="scene", source=self.name, probs=probs / probs.sum(),
                     extra={"emb": np.round(emb.cpu().numpy(), 4).tolist()})]
