"""Evaluation metrics shared by every phase.

Two families:
  * country accuracy: top-1 / top-5 (is the true country the first / among the first five guesses)
    and macro top-1 (accuracy averaged over countries, so the US can't dominate)
  * distance: great-circle km between predicted and true point, reported as median km,
    % within 25 / 200 / 750 / 2500 km (street / city / region / country / continent, the
    standard thresholds in geolocation papers), and the mean GeoGuessr score.
"""

import numpy as np
import pandas as pd

from ml.data.geo import haversine_km
from ml.eval.continents import REGION

THRESHOLDS_KM = (25, 200, 750, 2500)
GEOGUESSR_SCALE_KM = 1492.7  # world-map constant: score = 5000 * exp(-d / 1492.7)


def geoguessr_score(d_km):
    return 5000 * np.exp(-np.asarray(d_km) / GEOGUESSR_SCALE_KM)


def summarize(true_lat, true_lon, pred_lat, pred_lon, true_country=None, topk_countries=None) -> dict:
    """All metrics for one set of predictions.

    topk_countries: (N, k) array of predicted country codes, best first (k >= 1).
    """
    d = haversine_km(np.asarray(true_lat), np.asarray(true_lon), np.asarray(pred_lat), np.asarray(pred_lon))
    out = {"n": len(d), "median_km": float(np.median(d))}
    out.update({f"within_{t}km": float((d <= t).mean()) for t in THRESHOLDS_KM})
    out["geoguessr"] = float(geoguessr_score(d).mean())
    if topk_countries is not None:
        truth = np.asarray(true_country)
        topk = np.asarray(topk_countries).reshape(len(truth), -1)
        hit1 = topk[:, 0] == truth
        out["top1"] = float(hit1.mean())
        out["top5"] = float((topk[:, :5] == truth[:, None]).any(axis=1).mean())
        out["top1_macro"] = float(pd.Series(hit1).groupby(truth).mean().mean())
    return out


def by_group(groups, true_lat, true_lon, pred_lat, pred_lon, true_country=None, topk_countries=None) -> pd.DataFrame:
    """summarize() per group (e.g. region), one row per group."""
    groups = np.asarray(groups)
    rows = {}
    for g in pd.unique(groups):
        m = groups == g
        rows[g] = summarize(np.asarray(true_lat)[m], np.asarray(true_lon)[m], np.asarray(pred_lat)[m],
                            np.asarray(pred_lon)[m],
                            None if true_country is None else np.asarray(true_country)[m],
                            None if topk_countries is None else np.asarray(topk_countries)[m])
    return pd.DataFrame(rows).T.sort_values("n", ascending=False)


def region_of(countries) -> np.ndarray:
    return np.array([REGION.get(c, "Other") for c in countries])
