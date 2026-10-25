"""What every specialist looks like from the outside: photo in, list of Clues out.

Subclasses set `name` (used for the cache file) and `version` (bump it whenever the
extractor's behaviour changes, so stale cached outputs get recomputed), and implement
`__call__`. Heavy models should be loaded in `__init__`, once, not per image.

`needs` names upstream extractors whose clues this one reads, e.g. the text specialist needs
the detector's boxes (step 1 -> step 2). The runner passes those clues in as `upstream`.
"""

from PIL import Image

from ml.clues import Clue


class Extractor:
    name: str = "base"
    version: str = "0"
    needs: tuple[str, ...] = ()

    def __call__(self, image: Image.Image, upstream: list[Clue] | None = None) -> list[Clue]:
        raise NotImplementedError
