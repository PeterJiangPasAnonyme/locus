"""Turn a fused country distribution into one map point (the end of step 3).

Two rules:
  country point   the top country's representative point (the medoid in countries.parquet).
  expected score  the point with the highest *expected* GeoGuessr score under the distribution:

      pin = argmax_j  sum_c P(c) * E[score(d(x, point_j)) | x in country c]

The second is a Bayes decision: it maximizes the average score rather than the chance of
naming the right country. If fusion says "Argentina 50%, Paraguay 45%", the best pin can sit
near the border instead of deep in Argentina. And because the inner expectation averages over
real photo locations *inside* each country and the score falls off exponentially, even a sure
"Canada" lands where Canada's photos cluster (near Toronto), not at the medoid (Lake Superior).

Both the candidate points and the per-country photo locations are a fixed sample of up to
PER_COUNTRY train photos per country (seed 0), cached in data/derived/pin_points.parquet.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ml.clues import countries, country_table
from ml.data.geo import haversine_km
from ml.eval.metrics import geoguessr_score

ROOT = Path(__file__).resolve().parents[2]
POINTS_PATH = ROOT / "data/derived/pin_points.parquet"
PER_COUNTRY = 50


def sample_points() -> pd.DataFrame:
    """Up to PER_COUNTRY train photo locations per country (cached)."""
    if POINTS_PATH.exists():
        return pd.read_parquet(POINTS_PATH)
    splits = pd.read_parquet(ROOT / "data/splits/splits.parquet", columns=["id", "split"])
    tr = pd.read_parquet(ROOT / "data/osv5m/train.parquet", columns=["id", "country", "latitude", "longitude"])
    tr = tr.merge(splits[splits.split == "train"], on="id")
    tr = tr[tr.country.isin(countries())]
    pts = (tr.sample(frac=1, random_state=0).groupby("country").head(PER_COUNTRY)
             [["country", "latitude", "longitude"]].sort_values("country").reset_index(drop=True))
    pts.to_parquet(POINTS_PATH, index=False)
    return pts


class Pinner:
    def __init__(self):
        pts = sample_points()
        self.lat, self.lon = pts.latitude.to_numpy(), pts.longitude.to_numpy()
        # S[c, j] = mean GeoGuessr score of pin j for photos in country c
        self.S = np.zeros((len(countries()), len(pts)))
        for c, g in pts.groupby("country"):
            d = haversine_km(g.latitude.to_numpy()[:, None], g.longitude.to_numpy()[:, None],
                             self.lat[None, :], self.lon[None, :])
            self.S[countries().index(c)] = geoguessr_score(d).mean(axis=0)
        t = country_table()
        self.c_lat, self.c_lon = t.lat.to_numpy(), t.lon.to_numpy()

    def __call__(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, C) distributions -> (N,) lat, lon of the expected-score pin."""
        j = (np.atleast_2d(P) @ self.S).argmax(axis=1)
        return self.lat[j], self.lon[j]

    def country_point(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.c_lat[idx], self.c_lon[idx]
