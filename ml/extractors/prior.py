"""Sanity-check extractor: ignores the photo and returns the train country frequencies.

Scored on its own its top guess is always the US, so it must reproduce the `always_us`
baseline from Phase 0d exactly. If it doesn't, the pipeline plumbing is broken.
"""

from PIL import Image

from ml.clues import Clue, country_table
from ml.extractors.base import Extractor


class PriorExtractor(Extractor):
    name = "prior"
    version = "1"

    def __init__(self):
        n = country_table().n_train
        self.probs = (n / n.sum()).to_numpy()

    def __call__(self, image: Image.Image, upstream=None) -> list[Clue]:
        return [Clue(type="prior", source=self.name, probs=self.probs)]
