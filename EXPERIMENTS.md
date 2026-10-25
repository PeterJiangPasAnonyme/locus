# Experiments

One entry per run: date, change, numbers, takeaway. Newest at the top.

## How to read the metrics
Every model outputs a ranked list of countries (best guess first) and one map point. Each metric compares those with the photo's true country and true GPS. All are averaged over the images in a set.

| Metric | What it measures | Example |
|---|---|---|
| **top-1** | % of images where the *first* guessed country is right | guesses [FR, BE, CH], truth FR → hit |
| **top-5** | % where the true country is *anywhere* in the first five guesses. Rewards "close, but second choice" | [BE, FR, CH, …], truth FR → hit for top-5, miss for top-1 |
| **macro top-1** | top-1 computed *per country*, then averaged with every country weighted equally. Plain top-1 is dominated by the US (25% of train); macro shows whether small countries are learned too | 100% on the US and 0% on 100 other countries → plain top-1 can look fine, macro ≈ 1% |
| **median km** | Distance from the guessed point to the true location, along the Earth's surface (*haversine* great-circle distance). We report the middle value: half the images are closer than this, half farther. The median isn't wrecked by a few wild misses the way an average would be | |
| **≤25 / ≤200 / ≤750 / ≤2500 km** | % of images guessed within that distance. Roughly street / city / region / country / continent level. The standard thresholds in geolocation papers, so our numbers are comparable | |
| **GeoGuessr** | Mean points per image, using the game's world-map formula `5000 · exp(−km / 1492.7)`. 5000 = perfect; ~1,830 at 1,500 km; ~0 beyond ~10,000 km. A single "how good would this be in the game" number | |

**Which set to read:**
- **test_official** is comparable with published OSV-5M results, but photographers overlap with train, so shortcuts help.
- **test_unseen** has only new photographers, so it's the honest score.
- **val / dev** are for tuning and never count as the final result.

## 2026-10-25: Phase 0d reference baselines (no pixels)
- **Change:** first entry (metrics explained at the top of this file). Four predictors that never look at the image (`scripts/run_baselines.py`):
  - `always_us`: guess the most common train country at its representative point (top-5 = the five most common).
  - `prior_sample`: draw countries at random in proportion to train frequencies.
  - `contributor_oracle`: guess where this photographer mostly shoots in train (country ranking + their median position there); unseen photographers fall back to `always_us`.
  - `true_country_point`: given the true country, guess its representative point (image medoid, `data/derived/countries.parquet`).
- **Data:** splits from `scripts/make_splits.py` (seed 0): train 4,464,771 · val 172,410 · test_unseen 172,031 · test_official 210,122 · dev 1,000 (val images with pixels on disk, ~test country mix). 85,472 train images dropped by the 250 m buffer.
- **Numbers:**

**test_official** (n = 210,122)

|                    | top-1   | top-5   | macro top-1   |   median km | ≤25 km   | ≤200 km   | ≤750 km   | ≤2500 km   |   GeoGuessr |
|:-------------------|:--------|:--------|:--------------|------------:|:---------|:----------|:----------|:-----------|------------:|
| always_us          | 11.4%   | 21.1%   | 0.5%          |       8,899 | 0.0%     | 0.1%      | 2.4%      | 15.2%      |         366 |
| prior_sample       | 4.0%    | 15.5%   | 0.4%          |       8,212 | 0.0%     | 0.2%      | 1.9%      | 13.0%      |         336 |
| contributor_oracle | 68.3%   | 85.2%   | 43.7%         |         508 | 8.7%     | 33.0%     | 56.5%     | 75.2%      |       2,883 |
| true_country_point | 100.0%  | 100.0%  | 100.0%        |         543 | 2.4%     | 20.2%     | 61.2%     | 94.7%      |       3,247 |

**test_unseen** (n = 172,031)

|                    | top-1   | top-5   | macro top-1   |   median km | ≤25 km   | ≤200 km   | ≤750 km   | ≤2500 km   |   GeoGuessr |
|:-------------------|:--------|:--------|:--------------|------------:|:---------|:----------|:----------|:-----------|------------:|
| always_us          | 22.8%   | 44.3%   | 0.6%          |       7,392 | 0.0%     | 0.5%      | 7.2%      | 23.9%      |         646 |
| prior_sample       | 7.5%    | 27.6%   | 0.6%          |       7,507 | 0.0%     | 0.7%      | 6.6%      | 24.9%      |         650 |
| contributor_oracle | 22.8%   | 44.3%   | 0.6%          |       7,392 | 0.0%     | 0.5%      | 7.2%      | 23.9%      |         646 |
| true_country_point | 100.0%  | 100.0%  | 100.0%        |         316 | 3.5%     | 34.6%     | 75.6%     | 96.1%      |       3,680 |

**val** (n = 172,410)

|                    | top-1   | top-5   | macro top-1   |   median km | ≤25 km   | ≤200 km   | ≤750 km   | ≤2500 km   |   GeoGuessr |
|:-------------------|:--------|:--------|:--------------|------------:|:---------|:----------|:----------|:-----------|------------:|
| always_us          | 22.2%   | 41.6%   | 0.5%          |       7,509 | 0.0%     | 0.1%      | 2.6%      | 19.8%      |         516 |
| prior_sample       | 7.3%    | 26.8%   | 0.5%          |       7,510 | 0.0%     | 0.5%      | 5.3%      | 24.3%      |         624 |
| contributor_oracle | 22.2%   | 41.6%   | 0.5%          |       7,509 | 0.0%     | 0.1%      | 2.6%      | 19.8%      |         516 |
| true_country_point | 100.0%  | 100.0%  | 100.0%        |         309 | 3.0%     | 33.7%     | 71.0%     | 95.0%      |       3,612 |

**dev** (n = 1,000)

|                    | top-1   | top-5   | macro top-1   |   median km | ≤25 km   | ≤200 km   | ≤750 km   | ≤2500 km   |   GeoGuessr |
|:-------------------|:--------|:--------|:--------------|------------:|:---------|:----------|:----------|:-----------|------------:|
| always_us          | 14.0%   | 25.8%   | 1.0%          |       8,327 | 0.0%     | 0.0%      | 2.0%      | 18.8%      |         461 |
| prior_sample       | 5.1%    | 19.8%   | 0.8%          |       7,917 | 0.0%     | 0.1%      | 2.3%      | 16.6%      |         414 |
| contributor_oracle | 14.0%   | 25.8%   | 1.0%          |       8,327 | 0.0%     | 0.0%      | 2.0%      | 18.8%      |         461 |
| true_country_point | 100.0%  | 100.0%  | 100.0%        |         400 | 2.8%     | 25.0%     | 67.4%     | 97.2%      |       3,500 |

- **Takeaways:**
  - **Floors:** a real model must clearly beat `always_us` / `prior_sample` on every set. On test_official that's 11.4% top-1 and ~370 GeoGuessr points.
  - **The shortcut is huge on the official test:** knowing only *who took the photo* gives **68.3% top-1 and 2,883 points** (87% of test_official images come from contributors in our train split). It even beats "true country" on ≤25 km and ≤200 km, because a contributor's home area is more specific than a country point. A model scoring in this range on test_official may just be recognising cameras.
  - **On test_unseen the oracle collapses to `always_us`** (by construction: none of those contributors are in train). Score above the floor there must come from the scene. Report test_official and test_unseen side by side from now on; their gap measures shortcut use.
  - **Ceiling for country-only predictors** (Phase 1): even a perfect country classifier gets a median error of 316–543 km and ~3,250–3,680 points, because one point per country is coarse. Beating this needs sub-country predictions (Phase 2 geocells).
  - Test_official contains 155 images (KY, TO, TV) from countries that never appear in train.

<!-- template
## YYYY-MM-DD: <short title>
- **Change:**
- **Data:** (split, size)
- **Numbers:**
- **Takeaway:**
-->
