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

## 2026-10-25: Phase 1c OWLv2 clue detector (step 1)
- **Change:** `ml/extractors/owlv2.py`. OWLv2 (google/owlv2-base-patch16-ensemble, Apache 2.0), an open-vocabulary detector: text queries in, scored boxes out. 10 queries (bollard, utility pole, license plate, road sign, street name sign, shop sign, text, chevron, guardrail, car). Boxes are cached down to score 0.05; per-class thresholds were chosen by eye from contact sheets of dev crops (`scripts/clue_sheets.py`). Boxes carry no country vote yet (probs = None), so this step adds no accuracy on its own.
- **Data:** dev (1,000). 0.95 s per photo on MPS.
- **Numbers:**

| Clue | Threshold | Photos with ≥1 box | Notes from the contact sheets |
|:--|--:|--:|:--|
| utility_pole | 0.20 | 71.0% | clean from 0.20 |
| car | 0.30 | 54.8% | not a clue itself |
| **any text-bearing** (road / street-name / shop sign, text) | | **50.1%** | candidates for OCR in 1d |
| road_sign | 0.30 | 33.9% | give-way, no-parking, chevron arrows |
| street_name_sign | 0.20 | 25.1% | some readable (Turkmen "TÜRKMENBAŞY"), most too small |
| guardrail | 0.30 | 20.5% | clean from 0.30 |
| shop_sign | 0.15 | 17.0% | text-heavy even at low scores; some graffiti |
| bollard | 0.30 | 10.7% | below 0.30 mostly tiny dark junk |
| license_plate | 0.25 | 10.6% | **blurred by Mapillary**: only colour and shape usable |
| text | 0.15 | 2.4% | a bare word makes a weak query |
| chevron | — | — | **query fails**: finds painted road lines instead |

  Per continent, text-bearing boxes: Asia 57%, North America 56%, South America 53%, Oceania 47%, Europe 44%, Africa 37%.

- **Takeaways:**
  - **Clue crops are tiny:** median box ≈ 0.1–0.2% of the photo (~20–30 px across), because OSV-5M photos are only ~512 px tall. This limits OCR (1d) and the Phase 4 clue classifiers. Some may need to work from the full-resolution Mapillary image.
  - **Text has the best coverage of the "hard" clues** (half of photos), but most signs are illegible. Expect OCR to fire on far fewer than 50%.
  - **Africa has the fewest clues** of every kind, and it's also StreetCLIP's weakest continent (32% top-1).
  - **License plates are blurred** in Mapillary (and Google) imagery, so a plate classifier can only use colour and shape (e.g. yellow rear plates in NL/UK/LU).
  - **Road-line colour is a free bonus:** the failed "chevron" query found yellow centre lines and dashes, which GeoGuessr players use. A candidate class for Phase 4/5 with a better query ("road marking").
  - Oversized boxes are rare (<1% of kept boxes over 10% of the photo, except guardrails, which really are long).

## 2026-10-25: Phase 1b StreetCLIP zero-shot (whole-scene specialist)
- **Change:** first model that looks at the photo. `ml/extractors/streetclip.py`: StreetCLIP (CLIP ViT-L/14-336 trained on street photos, CC BY-NC 4.0) compares each photo with 222 sentences "A Street View photo in {country}." and softmaxes the similarities into country probabilities. No training on our data (zero-shot). No prior (`--prior none`).
- **Data:** dev (1,000 val images, ~test country mix). 0.37 s per image on the M1 GPU (MPS).
- **Numbers:**

| dev | top-1 | top-5 | macro top-1 | median km | ≤25 km | ≤200 km | ≤750 km | ≤2500 km | GeoGuessr |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| always_us (0d) | 14.0% | 25.8% | 1.0% | 8,327 | 0.0% | 0.0% | 2.0% | 18.8% | 461 |
| StreetCLIP, plain prompts (v1) | 58.1% | 84.8% | 46.1% | 831 | 1.5% | 14.4% | 46.5% | 80.9% | 2,681 |
| **StreetCLIP, Georgia fix (v2)** | **60.7%** | **84.8%** | **46.3%** | **824** | 1.5% | 14.4% | 46.8% | 83.6% | **2,753** |
| v2 + train prior (preview of 1e) | 68.8% | 91.3% | 41.4% | 814 | 1.3% | 13.1% | 47.8% | 85.3% | 2,809 |
| true_country_point (0d ceiling) | 100% | 100% | 100% | 400 | 2.8% | 25.0% | 67.4% | 97.2% | 3,500 |

  Per continent (v2, top-1): Oceania 84%, North America 78%, Asia 64%, South America 52%, Europe 51%, Africa 32%.

- **Takeaways:**
  - **One model gets most of the way:** 461 → 2,753 points, about 79% of the 3,500-point ceiling for a country-only guess.
  - **Georgia bug:** with plain prompts, 29 of 140 US photos (all 14 from the US state of Georgia, plus neighbouring states) were called the country Georgia. StreetCLIP's captions name US states, so "Georgia" means the state. Renaming the prompt to "Georgia, the Caucasus" removed all 29 errors (+2.6 pts top-1, +72 points). Rewording ("a photo taken in…", bare names) was worse. Dev has only 1 photo from the country Georgia, so the fix's effect on real Georgian photos is untested.
  - **Remaining confusions are neighbours:** AR→PY (12), RU→BY / FI / UA (22 total), US↔CA (17), FR→CH, NO→SE, DE→AT. That's the gap text clues (1d) should close: language and phone numbers separate exactly these pairs.
  - **Africa is weakest** (32% top-1). StreetCLIP's training data leans western.
  - **Calibrated:** when it says 80% it's right 86% of the time; at 40% it's right 39%. Slightly under-confident overall (mean confidence 59% vs 61% accuracy), so fusion can use its probabilities about as they are.
  - **The train prior** adds 8 pts top-1 but costs 5 pts macro top-1 (it pushes guesses toward big countries). Which prior to use is decided in 1e.
  - Not yet measured on test_unseen / test_official, so we don't know yet whether StreetCLIP uses photographer shortcuts (1f).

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
