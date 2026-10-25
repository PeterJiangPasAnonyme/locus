"""Score cached Clues: fuse each image's clues into one distribution, then compute metrics.

    python -m scripts.score --set dev --extractors prior --prior none --pin country
    python -m scripts.score --set dev --extractors streetclip text          # 1e defaults

Prediction per image: top-5 countries of the fused distribution (weights from ml/fusion/v0.py);
map point = the expected-score pin (ml/fusion/pin.py) or the top country's point. Prints
overall metrics and a per-continent table; results worth keeping go into EXPERIMENTS.md.
"""

import argparse
import json

import numpy as np
import pandas as pd

from ml.clues import Clue, countries, country_table
from ml.data.images import load_meta
from ml.eval.metrics import by_group, region_of, summarize
from ml.fusion.pin import Pinner
from ml.fusion.v0 import PRIOR_ALPHA, WEIGHTS, fuse
from scripts.run_extractors import cache_path


def load_clues(set_name: str, extractors: list[str]) -> dict[str, list[Clue]]:
    """id -> all clues from the chosen extractors (only ids every extractor has finished)."""
    per = []
    for name in extractors:
        rows = map(json.loads, cache_path(set_name, name).read_text().splitlines())
        per.append({r["id"]: [Clue.from_json(c) for c in r["clues"]] for r in rows})
    common = set.intersection(*(set(d) for d in per))
    return {i: [c for d in per for c in d[i]] for i in sorted(common)}


def log_prior(kind: str) -> np.ndarray | None:
    if kind == "none":
        return None
    if kind == "flat":
        return np.full(len(countries()), -np.log(len(countries())))
    n = country_table().n_train.to_numpy()
    alpha = PRIOR_ALPHA if kind == "tuned" else 1.0  # "train" = full train mix
    return alpha * np.log(n / n.sum())


def predict(clues_by_id: dict[str, list[Clue]], weights=WEIGHTS, prior="tuned", pin="expected", k=5):
    """Returns ids, (N, k) top-k country codes, (N,) predicted lat, lon."""
    lp = log_prior(prior)
    ids = list(clues_by_id)
    has_vote = {i: any(c.probs is not None for c in cs) for i, cs in clues_by_id.items()}
    P = np.stack([fuse(clues_by_id[i], weights, lp) if has_vote[i] or lp is not None
                  else np.full(len(countries()), 1 / len(countries())) for i in ids])
    order = np.argsort(-P, axis=1)
    topk = np.array(countries())[order[:, :k]]
    pinner = Pinner()
    lat, lon = pinner(P) if pin == "expected" else pinner.country_point(order[:, 0])
    return ids, topk, lat, lon


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="dev")
    p.add_argument("--extractors", nargs="+", required=True)
    p.add_argument("--prior", choices=["tuned", "flat", "train", "none"], default="tuned")
    p.add_argument("--pin", choices=["expected", "country"], default="expected")
    args = p.parse_args()

    clues = load_clues(args.set, args.extractors)
    ids, topk, lat, lon = predict(clues, prior=args.prior, pin=args.pin)
    meta = load_meta(ids)
    truth = (meta.latitude.to_numpy(), meta.longitude.to_numpy(), lat, lon, meta.country.to_numpy(), topk)
    print(f"{args.set} · {'+'.join(args.extractors)} · prior={args.prior} · pin={args.pin} · n={len(ids)}")
    print(pd.Series(summarize(*truth)).round(3).to_string())
    print(by_group(region_of(meta.country), *truth)[["n", "top1", "top5", "median_km", "geoguessr"]].round(3).to_markdown())


if __name__ == "__main__":
    main()
