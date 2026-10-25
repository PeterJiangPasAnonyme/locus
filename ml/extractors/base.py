"""What every specialist looks like from the outside: photo in, list of Clues out.

Subclasses set `name` (used for the cache file) and `version` (bump it whenever the
extractor's behaviour changes, so stale cached outputs get recomputed), and implement
`__call__`. Heavy models should be loaded in `__init__`, once, not per image.
"""

from PIL import Image

from ml.clues import Clue


class Extractor:
    name: str = "base"
    version: str = "0"

    def __call__(self, image: Image.Image) -> list[Clue]:
        raise NotImplementedError
