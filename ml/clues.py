"""The one output format every specialist shares (DESIGN.md §0.1).

A Clue says *what kind of evidence* it is, *where* in the image it was found, *what* was seen,
and a probability distribution over countries. Fusion only ever reads `probs`, so any
specialist (borrowed now, ours later) can be swapped in without touching the rest.
Detector boxes (step 1) are Clues with probs=None: they say "there's a bollard here" but
nothing about the country yet.

Countries are indexed in a fixed order: COUNTRIES[i] is the code for probs[i]. The order is
the sorted list of countries in our train split (data/derived/countries.parquet), so a model
can only ever predict a country it could have learned.
"""

import json
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


@cache
def country_table() -> pd.DataFrame:
    """One row per train country, indexed by code, sorted (see scripts/make_country_table.py)."""
    return pd.read_parquet(ROOT / "data/derived/countries.parquet").set_index("country").sort_index()


@cache
def countries() -> tuple[str, ...]:
    return tuple(country_table().index)


def country_index(code: str) -> int:
    return countries().index(code)


@dataclass
class Clue:
    type: str                                   # "scene", "text_language", "phone_number", "prior", ...
    source: str                                 # extractor that produced it, e.g. "streetclip"
    probs: np.ndarray | None                    # (len(countries()),) sums to 1; None = no country vote
    box: tuple[float, float, float, float] | None = None   # (x0, y0, x1, y1) in pixels; None = whole image
    raw: str | None = None                      # what was seen: OCR text, detected label, ...
    score: float | None = None                  # detector / reader confidence, if any
    extra: dict = field(default_factory=dict)   # anything else worth keeping (top language, ...)

    def __post_init__(self):
        if self.probs is None:
            return
        self.probs = np.asarray(self.probs, dtype=np.float64)
        assert self.probs.shape == (len(countries()),), "probs must cover every country"
        assert abs(self.probs.sum() - 1) < 1e-4, "probs must sum to 1"

    def top(self, k: int = 3) -> list[tuple[str, float]]:
        idx = np.argsort(-self.probs)[:k]
        return [(countries()[i], float(self.probs[i])) for i in idx]

    def to_json(self) -> dict:
        d = asdict(self)
        d["probs"] = None if self.probs is None else np.round(self.probs, 7).tolist()
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Clue":
        d = dict(d)
        if d.get("box") is not None:
            d["box"] = tuple(d["box"])
        return cls(**d)


def dist_from_scores(scores: dict[str, float]) -> np.ndarray:
    """{country: weight} -> normalized distribution over countries() (missing countries get 0)."""
    p = np.zeros(len(countries()))
    for c, w in scores.items():
        if c in countries():
            p[country_index(c)] += w
    assert p.sum() > 0, "no known country in scores"
    return p / p.sum()


def dumps(clues: list[Clue]) -> str:
    return json.dumps([c.to_json() for c in clues])
