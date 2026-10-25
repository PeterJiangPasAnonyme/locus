"""Find image files and the image ids of each evaluation set."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IMAGE_ROOT = ROOT / "data/osv5m/images"


@cache
def image_paths() -> dict[str, Path]:
    """id -> jpg path, over every downloaded shard (train/NN and test/NN)."""
    return {p.stem: p for p in IMAGE_ROOT.glob("*/*/*.jpg")}


def set_ids(name: str, limit: int | None = None, seed: int = 0) -> list[str]:
    """Image ids of a set that have pixels on disk.

    name: "dev", or a split name (val / test_unseen / test_official). For splits, a fixed
    random sample of `limit` on-disk images is taken (same seed -> same images every run).
    """
    paths = image_paths()
    if name == "dev":
        ids = (ROOT / "data/splits/dev.txt").read_text().split()
    else:
        ids = (ROOT / f"data/splits/{name}.txt").read_text().split()
    ids = sorted(i for i in ids if i in paths)
    if limit is not None and limit < len(ids):
        ids = sorted(np.random.default_rng(seed).choice(ids, size=limit, replace=False))
    return ids


def load_meta(ids: list[str]) -> pd.DataFrame:
    """True lat/lon/country for the given ids, in the same order."""
    cols = ["id", "latitude", "longitude", "country"]
    meta = pd.concat([pd.read_parquet(ROOT / f"data/osv5m/{f}.parquet", columns=cols) for f in ("train", "test")])
    return meta.set_index("id").loc[ids]
