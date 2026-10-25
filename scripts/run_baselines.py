"""Phase 0d reference points: four predictors that never look at a pixel.

  always_us           guess the most common train country (US) at its representative point
  prior_sample        draw a country at random in proportion to train frequencies
  contributor_oracle  guess where this photographer usually shoots in train (the shortcut;
                      falls back to always_us for contributors train has never seen)
  true_country_point  told the true country, guess its representative point. The ceiling on
                      km metrics for any Phase 1 model that only outputs a country.

Run on val, test_unseen, test_official and dev. Writes data/derived/baselines.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.eval.metrics import summarize

ROOT = Path(__file__).resolve().parents[1]
SETS = ("val", "test_unseen", "test_official", "dev")
COLS = ["id", "latitude", "longitude", "country", "creator_id"]


def main() -> None:
    meta = pd.concat([pd.read_parquet(ROOT / f"data/osv5m/{f}.parquet", columns=COLS) for f in ("train", "test")])
    meta = meta.drop(columns=["creator_id", "country"]).merge(pd.read_parquet(ROOT / "data/splits/splits.parquet"), on="id")
    countries = pd.read_parquet(ROOT / "data/derived/countries.parquet").set_index("country")
    train = meta[meta.split == "train"]

    prior = countries.n_train / countries.n_train.sum()
    top5_train = prior.sort_values(ascending=False).index[:5].to_numpy()
    # contributor -> countries ranked by image count, and their median position in the top one
    per = train.groupby(["creator_id", "country"]).size().rename("n").reset_index().sort_values(
        ["creator_id", "n"], ascending=[True, False])
    contrib_rank = per.groupby("creator_id").country.apply(lambda s: list(s)[:5])
    top = per.drop_duplicates("creator_id").set_index("creator_id").country
    home = train[train.country.to_numpy() == train.creator_id.map(top).to_numpy()]
    contrib_pt = home.groupby("creator_id")[["latitude", "longitude"]].median()

    def pt(cs):
        """Country codes -> representative points (countries absent from train fall back to the US point)."""
        p = countries[["lat", "lon"]].reindex(cs).fillna(countries.loc["US", ["lat", "lon"]])
        return p.lat.to_numpy(), p.lon.to_numpy()

    rng = np.random.default_rng(0)
    results = {}
    for name in SETS:
        df = meta[meta.dev] if name == "dev" else meta[meta.split == name]
        n = len(df)

        us = np.tile(top5_train, (n, 1))
        sampled = np.stack([rng.choice(prior.index, size=5, replace=False, p=prior.values) for _ in range(n)])
        seen = df.creator_id.isin(contrib_rank.index).to_numpy()
        oracle = np.array([(contrib_rank.get(c, []) + [x for x in top5_train if x not in contrib_rank.get(c, [])])[:5]
                           for c in df.creator_id])
        o_lat, o_lon = pt(oracle[:, 0])
        cp = contrib_pt.reindex(df.creator_id)
        o_lat = np.where(seen, cp.latitude.to_numpy(), o_lat)
        o_lon = np.where(seen, cp.longitude.to_numpy(), o_lon)

        res = {
            "always_us": summarize(df.latitude, df.longitude, *pt(us[:, 0]), df.country, us),
            "prior_sample": summarize(df.latitude, df.longitude, *pt(sampled[:, 0]), df.country, sampled),
            "contributor_oracle": summarize(df.latitude, df.longitude, o_lat, o_lon, df.country, oracle),
            "true_country_point": summarize(df.latitude, df.longitude, *pt(df.country), df.country,
                                            df.country.to_numpy()[:, None]),
        }
        res["contributor_oracle"]["seen_contributor_frac"] = float(seen.mean())
        results[name] = res

    (ROOT / "data/derived/baselines.json").write_text(json.dumps(results, indent=2))
    for name, res in results.items():
        print(f"\n### {name} (n={res['always_us']['n']:,})")
        print(pd.DataFrame(res).T[["top1", "top5", "top1_macro", "median_km", "within_25km", "within_200km",
                                    "within_750km", "within_2500km", "geoguessr"]].round(3).to_markdown())


if __name__ == "__main__":
    main()
