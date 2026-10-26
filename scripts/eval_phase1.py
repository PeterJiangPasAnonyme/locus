"""Phase 1f: score the Phase 1 system on both test sets, side by side with the baselines.

    python -m scripts.run_extractors --set test_unseen --limit 1000 --extractors streetclip owlv2 text
    python -m scripts.run_extractors --set test_official --limit 1000 --extractors streetclip owlv2 text
    python -m scripts.eval_phase1

Every setting was chosen on dev (1e); nothing here is tuned. For each set, on the same 1,000
sampled photos:
  always_us            no-pixel floor (0d)
  true_country_point   ceiling for a country-only guess (0d)
  streetclip           StreetCLIP alone: flat prior, top country's point (1b)
  phase1               fusion v0 with the 1e settings and the expected-score pin (1e)
plus the contributor oracle on the full set from data/derived/baselines.json (it needs train
contributor tables, and the full-set always_us there shows how typical the sample is).
Intervals are 95% bootstrap intervals over photos (2,000 resamples).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml.clues import country_table
from ml.data.geo import haversine_km
from ml.data.images import load_meta
from ml.eval.metrics import by_group, geoguessr_score, region_of, summarize
from scripts.score import load_clues, predict

ROOT = Path(__file__).resolve().parents[1]
RUNS = {"dev": "dev", "test_unseen": "test_unseen_1000", "test_official": "test_official_1000"}
COLS = ["top1", "top5", "top1_macro", "median_km", "within_25km", "within_200km", "within_750km",
        "within_2500km", "geoguessr"]


def bootstrap(hit, score, n=2000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(hit), (n, len(hit)))
    lo_h, hi_h = np.percentile(hit[idx].mean(1), [2.5, 97.5])
    lo_s, hi_s = np.percentile(score[idx].mean(1), [2.5, 97.5])
    return f"top-1 [{lo_h:.1%}, {hi_h:.1%}], GeoGuessr [{lo_s:,.0f}, {hi_s:,.0f}]"


def main() -> None:
    full = json.loads((ROOT / "data/derived/baselines.json").read_text())
    t = country_table()
    us_top5 = t.n_train.sort_values(ascending=False).index[:5].to_numpy()
    out = {}
    for name, run in RUNS.items():
        clues = load_clues(run, ["streetclip", "text"])
        ids = list(clues)
        m = load_meta(ids)
        truth = (m.latitude.to_numpy(), m.longitude.to_numpy())
        pt = t[["lat", "lon"]].reindex(m.country).fillna(t.loc["US", ["lat", "lon"]])  # 3 test-only countries
        rows = {
            "always_us": summarize(*truth, t.loc["US", "lat"], t.loc["US", "lon"], m.country, np.tile(us_top5, (len(m), 1))),
            "true_country_point": summarize(*truth, pt.lat, pt.lon, m.country, m.country.to_numpy()[:, None]),
        }
        sc_only = {i: [c for c in cs if c.source == "streetclip"] for i, cs in clues.items()}
        _, topk, lat, lon = predict(sc_only, weights={}, prior="flat", pin="country")
        rows["streetclip"] = summarize(*truth, lat, lon, m.country, topk)
        _, topk, lat, lon = predict(clues)
        rows["phase1"] = summarize(*truth, lat, lon, m.country, topk)
        if name != "dev":
            rows["always_us (full set)"] = full[name]["always_us"]
            rows["contributor_oracle (full set)"] = full[name]["contributor_oracle"]
        table = pd.DataFrame(rows).T[COLS]
        hit = topk[:, 0] == m.country.to_numpy()
        score = geoguessr_score(haversine_km(*truth, lat, lon))
        rare = t.rare.reindex(m.country).fillna(True).to_numpy()
        out[name] = table
        print(f"\n### {name} (n = {len(ids):,}; full-set rows n = {full.get(name, {}).get('always_us', {}).get('n', '-')})")
        print(table.round(3).to_markdown())
        print("phase1 95%:", bootstrap(hit, score))
        print(f"phase1 top-1 on rare countries (<1,000 train photos): {hit[rare].mean():.1%} (n = {rare.sum()}), "
              f"common: {hit[~rare].mean():.1%} (n = {(~rare).sum()})")
        print(by_group(region_of(m.country), *truth, lat, lon, m.country, topk)[["n", "top1", "top5", "median_km", "geoguessr"]]
              .round(3).to_markdown())
    side = pd.DataFrame({s: out[s].loc["phase1", ["top1", "top5", "top1_macro", "median_km", "geoguessr"]] for s in out}).T
    print("\n### phase1 side by side\n" + side.round(3).to_markdown())


if __name__ == "__main__":
    main()
