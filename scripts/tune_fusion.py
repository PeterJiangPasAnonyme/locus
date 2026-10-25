"""Phase 1e: pick fusion v0's settings on dev by hand-inspected grid search, then print an ablation.

    python -m scripts.tune_fusion

Fusion v0 (ml/fusion/v0.py) has a few knobs:
  alpha     prior strength: log prior = alpha * log(train share). 0 = flat, 1 = full train mix.
  w_<type>  weight of each clue type ("scene" = StreetCLIP, "text_language", "phone_number").
  pin       how the fused distribution becomes one map point: the top country's point, or the
            point with the highest *expected* GeoGuessr score (ml/fusion/pin.py).

Dev follows the official test's country mix (more even than train). test_unseen follows the
train mix, so every setting is also scored with dev reweighted to the train mix (each photo
weighted by train_share / dev_share of its country): an estimate of how it would do there.

Only cached clues are used (data/runs/dev/*.jsonl); nothing is re-run on images.
"""

import itertools

import numpy as np
import pandas as pd

from ml.clues import countries, country_table
from ml.data.geo import haversine_km
from ml.data.images import load_meta
from ml.eval.metrics import geoguessr_score
from ml.fusion.pin import Pinner
from ml.fusion.v0 import EPS, PRIOR_ALPHA, WEIGHTS
from scripts.score import load_clues

TYPES = ("scene", "text_language", "phone_number")


def clue_logs(clues_by_id) -> dict[str, np.ndarray]:
    """type -> (N, C) log-probs, 0 where the photo has no clue of that type (0 = no effect on fusion)."""
    ids = list(clues_by_id)
    out = {t: np.zeros((len(ids), len(countries()))) for t in TYPES}
    for n, i in enumerate(ids):
        for c in clues_by_id[i]:
            if c.type in out:
                out[c.type][n] = np.log(c.probs + EPS)
    return out


def evaluate(logits, truth_idx, lat, lon, pinner, w=None, pin="country") -> dict:
    """Metrics for (N, C) fused logits. w: per-photo weights (None = plain average)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    P = np.exp(logits)
    P /= P.sum(axis=1, keepdims=True)
    w = np.full(len(P), 1 / len(P)) if w is None else w / w.sum()
    order = np.argsort(-P, axis=1)
    hit1 = order[:, 0] == truth_idx
    plat, plon = pinner(P) if pin == "expected" else pinner.country_point(order[:, 0])
    d = haversine_km(lat, lon, plat, plon)
    return {"top1": float(w @ hit1),
            "top5": float(w @ (order[:, :5] == truth_idx[:, None]).any(axis=1)),
            "macro": float(pd.Series(hit1).groupby(truth_idx).mean().mean()),
            "nll": float(w @ -np.log(P[np.arange(len(P)), truth_idx] + 1e-12)),
            "median_km": float(np.median(d)),
            "geoguessr": float(w @ geoguessr_score(d))}


def main() -> None:
    clues = load_clues("dev", ["streetclip", "text"])
    ids = list(clues)
    meta = load_meta(ids)
    C = list(countries())
    truth = np.array([C.index(c) for c in meta.country])
    lat, lon = meta.latitude.to_numpy(), meta.longitude.to_numpy()
    L = clue_logs(clues)
    share = country_table().train_share.to_numpy()
    log_train = np.log(share)
    dev_share = np.bincount(truth, minlength=len(C)) / len(truth)
    w_train_mix = share[truth] / dev_share[truth]  # reweight dev to the train mix
    pinner = Pinner()

    def fused(alpha, ws):
        return alpha * log_train + sum(ws.get(t, 0) * L[t] for t in TYPES)

    def run(alpha, ws, pin="country"):
        z = fused(alpha, ws)
        a = evaluate(z, truth, lat, lon, pinner, None, pin)
        b = evaluate(z, truth, lat, lon, pinner, w_train_mix, pin)
        return a, b

    # 1. prior strength x StreetCLIP weight (temperature), scored with the expected-score pin
    #    (which reads the probabilities, so confidence matters, not just the ranking). With a flat
    #    prior the weight only changes confidence; with a prior, the ratio alpha / w_scene also
    #    changes the ranking.
    rows = []
    for alpha, w_sc in itertools.product([0, 0.25, 0.5, 0.625, 0.75, 1.0], [0.75, 1.0, 1.25, 1.5]):
        a, b = run(alpha, {"scene": w_sc}, "expected")
        rows.append({"alpha": alpha, "w_scene": w_sc, **{k: a[k] for k in ("top1", "macro", "nll", "geoguessr")},
                     "tm_top1": b["top1"], "tm_nll": b["nll"], "tm_geoguessr": b["geoguessr"]})
    grid = pd.DataFrame(rows)
    print("## prior strength x StreetCLIP weight (dev, expected-score pin; tm_ = dev reweighted to train mix)")
    print(grid.round(3).to_markdown(index=False))

    # 2. text weights, at the chosen prior / scene setting
    base = {"alpha": ALPHA, "scene": W_SCENE}
    rows = []
    for w_lang, w_ph in itertools.product([0, 0.1, 0.25, 0.5, 1.0], [0, 0.5, 1.0]):
        a, b = run(base["alpha"], {"scene": base["scene"], "text_language": w_lang, "phone_number": w_ph}, "expected")
        rows.append({"w_text_language": w_lang, "w_phone": w_ph, **{k: a[k] for k in ("top1", "nll", "geoguessr")},
                     "tm_top1": b["top1"], "tm_nll": b["nll"]})
    print("\n## text weights (alpha, w_scene =", ALPHA, W_SCENE, ")")
    print(pd.DataFrame(rows).round(4).to_markdown(index=False))

    # 3. ablation at the chosen settings
    full = {"scene": W_SCENE, "text_language": W_LANG, "phone_number": W_PHONE}
    configs = {
        "train prior only": (1.0, {}, "country"),
        "StreetCLIP, flat prior": (0.0, {"scene": 1.0}, "country"),
        "StreetCLIP, full train prior": (1.0, {"scene": 1.0}, "country"),
        "StreetCLIP, tuned prior + weight": (ALPHA, {"scene": W_SCENE}, "country"),
        "+ text language": (ALPHA, {**full, "phone_number": 0}, "country"),
        "+ phone number (all clues)": (ALPHA, full, "country"),
        "all clues, expected-score pin": (ALPHA, full, "expected"),
        "  minus StreetCLIP": (ALPHA, {**full, "scene": 0}, "expected"),
        "  minus text": (ALPHA, {"scene": W_SCENE}, "expected"),
        "  minus prior": (0.0, full, "expected"),
    }
    rows = []
    for name, (alpha, ws, pin) in configs.items():
        a, b = run(alpha, ws, pin)
        rows.append({"config": name, **a, "tm_top1": b["top1"], "tm_geoguessr": b["geoguessr"]})
    print("\n## ablation (dev, n =", len(ids), ")")
    print(pd.DataFrame(rows).set_index("config").round(3).to_markdown())


# the chosen settings live in ml/fusion/v0.py; tables 2-3 are computed at them
ALPHA, W_SCENE, W_LANG, W_PHONE = PRIOR_ALPHA, WEIGHTS["scene"], WEIGHTS["text_language"], WEIGHTS["phone_number"]

if __name__ == "__main__":
    main()
