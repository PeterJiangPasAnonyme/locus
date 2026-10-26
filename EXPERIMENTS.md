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

## 2026-10-25: Exploration: one-knob weight sweeps (no settings changed)
- **Change:** none. How each fusion v0 weight changes results, on cached dev clues.
- **Weight sweeps** (dev, expected-score pin, one knob moved, others at the 1e defaults; "changed" = photos whose top country differs from the default):

| Knob | Values tried | Best GeoGuessr | What happens |
|:--|:--|:--|:--|
| text_language | 0 – 8 | 0 – 0.25 (2,938) | Top-1 on the 21 photos with text falls 66.7% → 61.9% (w 1) → 42.9% (w 4) → 28.6% (w 8); all dev 68.8% → 68.0% |
| scene | 0.25 – 4 | 1 (2,938) | Below 1 the prior takes over (w 0.25: 46.4% top-1). Above 1 top-1 falls but macro rises (42.7% → 47.5% at w 4) |
| alpha | 0 – 2 | 0.75 (2,938) | Mirror image of scene: α 0.5 changes the same 77 photos as scene 1.5, since only α / w_scene sets the ranking |
| phone_number | 0, 1, 4 | 1 (2,938) | Fires on one photo; 0 loses it (−3 points) |

- **Takeaways:**
  - **Trusting text more makes it worse, steadily.** It's not just too weak to help: it is wrong often enough that at weight 8 it drags its own photos from 67% to 29%. Weight ≤ 0.25 is right for OSV-5M resolution.
  - **The scene weight and the prior trade off against each other.** A stronger StreetCLIP helps small countries (macro) and a stronger prior helps big ones (top-1); 1e's setting sits where GeoGuessr peaks.

## 2026-10-25: Phase 1f full Phase 1 evaluation (test_unseen + test_official)
- **Change:** none to the system. The 1e settings (prior α 0.75, weights scene 1 / text_language 0.25 / phone 1, expected-score pin) run unchanged on both test sets (`scripts/eval_phase1.py`). Test image shard 00 downloaded (50,000 official test photos; its country mix is within 1.6% total variation of the full test).
- **Data:** 1,000 photos sampled (seed 0) from each test set's on-disk images. StreetCLIP + OWLv2 + text run on all 2,000 (~30 min per set). Baselines recomputed on the same photos, plus the contributor oracle on the full set.
- **Numbers:**

| | test_unseen top-1 | top-5 | macro | median km | GeoGuessr | test_official top-1 | top-5 | macro | median km | GeoGuessr |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Always US | 23.3% | 43.3% | 1.1% | 7,250 | 687 | 12.1% | 21.2% | 0.7% | 8,998 | 403 |
| Contributor oracle (full set) | 22.8% | 44.3% | 0.6% | 7,392 | 646 | 68.3% | 85.2% | 43.7% | 508 | 2,883 |
| StreetCLIP alone (flat prior, country point) | 65.7% | 88.9% | 46.9% | 462 | 3,178 | 52.6% | 80.5% | 39.2% | 995 | 2,455 |
| **Phase 1 system** | **75.7%** | **93.3%** | **49.9%** | **386** | **3,363** | **58.2%** | **84.1%** | **35.1%** | **1,116** | **2,365** |
| True country's point (ceiling) | 100% | 100% | 100% | 333 | 3,665 | 100% | 100% | 100% | 534 | 3,265 |

  Phase 1 95% bootstrap: test_unseen top-1 [73.1%, 78.3%], GeoGuessr [3,274, 3,452]; test_official top-1 [55.0%, 61.3%], GeoGuessr [2,274, 2,456]. **Paired, Phase 1 − StreetCLIP:** test_unseen **+184 points [+129, +241]**, +10.0 top-1; test_official **−90 points [−156, −24]**, +5.6 top-1.

  Prior × pin on test_official (GeoGuessr): flat/country 2,457, flat/expected 2,397, α 0.75/country 2,361, α 0.75/expected 2,365. Rare countries (<1,000 train photos; 59 of the 1,000 official photos, 1 in unseen, 8 in dev): top-1 34% with a flat prior → 15% with α 0.75.

  Per continent, Phase 1 top-1 (unseen / official): North America 91% / 81%, Oceania 97% / 79%, Asia 84% / 46%, Europe 65% / 65%, South America 69% / 57%, Africa 47% / 32%.

- **Takeaways:**
  - **On new photographers (the honest set) Phase 1 works as designed:** 75.7% top-1 and 3,363 points, 92% of the country-only ceiling, and dev's reweighted estimate (75.5% top-1) was right. The contributor shortcut is worth nothing here.
  - **On the official test, the 1e settings lose points (−90) while gaining top-1 (+5.6).** Cause: the official test is spread more evenly across the map, *within* countries too (US photos west of −100°: 49% vs 32% in train; Alaska + Hawaii 6.7% vs 0.4%), and has 6% rare-country photos. The prior ("big countries are common") and the pin ("photos cluster near Toronto / Ohio / Moscow") both encode train's clustering. Dev copied the official test's *country* mix but its photos come from val, so their *spread* is train-like: **dev predicted test_unseen, not test_official.**
  - **We didn't re-tune on test.** The settings stay as chosen. The fix belongs in later phases: a second dev set resampled to be spatially even (built from val the way the official test was built), and settings picked per target (the GeoGuessr product targets an even world map, like the official test).
  - **Phase 1 is still below the contributor oracle on test_official (58.2% vs 68.3%),** which is why published OSV-5M numbers need the test_unseen column next to them.
  - **Weakest areas are the same everywhere:** Africa (32–47%) and rare countries. Phase 2 (our scene model, trained with balanced geocells) targets them.

## 2026-10-25: Phase 1e fusion v0 (prior strength, clue weights, map pin)
- **Change:** chose fusion v0's settings on dev (`scripts/tune_fusion.py`, cached clues only) and added a second way to place the map pin (`ml/fusion/pin.py`). Fused log-probability = α · log(train share) + Σ w_type · log P_clue. The **expected-score pin** picks, from 50 sampled train photo locations per country (11k candidates), the point with the highest *expected* GeoGuessr score under the fused distribution, instead of the top country's single point. **NLL** (negative log-likelihood, the average of −log P(true country)) is the tuning yardstick for confidence: lower = more probability on the right answer. It punishes confident mistakes, which top-1 ignores.
- **Data:** dev (1,000). `tm_` columns reweight dev photos so the country mix matches train (each photo × train_share / dev_share): a stand-in for test_unseen, which follows the train mix, while dev follows the official test mix.
- **Numbers** (prior strength × StreetCLIP weight, expected-score pin; extract):

| α | w_scene | top-1 | macro | NLL | GeoGuessr | tm top-1 | tm NLL | tm GeoGuessr |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 0 (flat) | 1 | 60.7% | 46.3% | 1.445 | 2,756 | 62.4% | 1.286 | 3,006 |
| 0.25 | 1 | 66.2% | 47.1% | 1.221 | 2,863 | 70.3% | 1.025 | 3,096 |
| 0.5 | 1 | 68.2% | 46.5% | 1.121 | 2,925 | 73.2% | 0.891 | 3,128 |
| **0.75** | **1** | **68.8%** | 42.7% | **1.092** | **2,935** | 75.5% | 0.821 | **3,145** |
| 1 (train mix) | 1 | 68.8% | 41.4% | 1.114 | 2,924 | 77.4% | 0.794 | 3,127 |
| 1 | 1.25 | 68.5% | 42.1% | 1.155 | 2,942 | 75.5% | 0.848 | 3,129 |

  Text weights at α = 0.75: every w_text_language in {0, 0.1, 0.25, 0.5} gives top-1 68.7–68.8% and NLL 1.090–1.092; w = 1 is slightly worse (NLL 1.092 → 1.093, GeoGuessr −4). Phone weight 1 adds +3 points (one photo).

  Ablation at the chosen settings (α 0.75; weights scene 1, text_language 0.25, phone 1):

| Config | top-1 | top-5 | macro | NLL | median km | GeoGuessr | tm GeoGuessr |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Train prior only | 14.0% | 25.8% | 1.0% | 4.316 | 8,327 | 461 | 634 |
| StreetCLIP, flat prior | 60.7% | 84.8% | 46.3% | 1.445 | 824 | 2,753 | 2,959 |
| StreetCLIP, full train prior | 68.8% | 91.3% | 41.4% | 1.114 | 814 | 2,809 | 3,036 |
| StreetCLIP, α 0.75 | 68.8% | 90.5% | 42.7% | 1.092 | 812 | 2,835 | 3,048 |
| + text language | 68.8% | 90.5% | 42.7% | 1.091 | 812 | 2,835 | 3,048 |
| + phone number | 68.8% | 90.5% | 42.7% | 1.090 | 811 | 2,838 | 3,049 |
| **+ expected-score pin (final v0)** | **68.8%** | **90.5%** | **42.7%** | **1.090** | **603** | **2,938** | **3,145** |
| Final minus StreetCLIP | 13.9% | 25.8% | 1.0% | 4.222 | 7,097 | 538 | 1,154 |
| Final minus text | 68.8% | 90.5% | 42.7% | 1.092 | 603 | 2,935 | 3,145 |
| Final minus prior | 60.7% | 84.8% | 46.3% | 1.443 | 680 | 2,759 | 3,007 |

  Paired bootstrap on dev (5,000 resamples, 95% interval): prior α 0.75 vs flat **+82 points [+28, +137]**, +8.1 top-1 [+5.8, +10.6]; expected-score vs country pin **+100 points [+53, +148]**, top-1 unchanged by construction; text + phone **+3 points [−0.5, +9]**, changes 3 photos.

- **Takeaways:**
  - **The prior is worth ~8 top-1 points even on a test-mix set.** Only the ratio α / w_scene changes the ranking; w_scene alone is a temperature (it changes confidence, not order). StreetCLIP at weight 1 is already best calibrated, so the choice is α. NLL is flat-bottomed between 0.5 and 1; 0.75 has the best dev NLL and is near the top on both mixes. **Cost: macro top-1 46% → 43%**, since the prior pulls small countries toward big neighbours (PY → AR). The train mix itself would prefer α = 1.
  - **The pin was the biggest free win.** Same countries, better points: median error 812 → 603 km, +100 points. Two effects: when fusion is torn between neighbours the pin hedges between them, and even for a sure country it moves toward where photos cluster, because the score falls off exponentially with distance (a certain US pin goes to Ohio instead of the Missouri medoid, Canada to near Toronto instead of Lake Superior, Russia to Moscow). It can't land in the sea between two far-apart guesses (Spain or Argentina): candidates are real train photo locations, not an average of coordinates, and since the score falls off exponentially a mid-ocean point earns little whichever is right, so it commits to one side. It only hedges between neighbours, where a border point loses little either way.
  - **Text adds nothing measurable on dev** (as 1d predicted): weight 0.25 keeps it in for high-resolution photos later without letting a coin-flip clue move StreetCLIP. The "minus StreetCLIP" row shows text alone barely beats the prior.
  - **Settings were chosen on dev's 1,000 photos with a coarse grid** (30 cells), so they may be slightly fit to dev; 1f's test sets are the check. Learned weights (logistic regression) come in Phase 6.

## 2026-10-25: Phase 1d text specialists (OCR → language → country, phone numbers)
- **Change:** `ml/extractors/text.py` (needs the OWLv2 boxes). Sign boxes (`TEXT_CLASSES`, ≤8 per photo) are padded, upscaled to ≥64 px tall, and read by EasyOCR (Apache 2.0): one text detector, then 12 script recognizers, and the best-confidence script whose letters are mostly its own wins. Lines with confidence ≥0.3 and ≥3 letters are kept. Dashcam overlay text (speed, coordinates, times, dates, camera labels, or boxes in the bottom 15% of the frame) is set aside. All kept text in a photo → fastText lid.176 (lowercased) → CLDR language→country table (`ml/data/languages.py`, official languages weighted over speaker share) → **one** `text_language` clue per photo, mixed with uniform by (1 − language confidence). Digit runs without `.`, `:` or `/` → libphonenumber → `phone_number` clue.
- **Data:** dev (1,000). 0.23 s per photo on average (most crops have no readable text).
- **Numbers:**

| | v1 (no overlay filter) | **v2** |
|:--|--:|--:|
| Photos with ≥1 OCR line from a sign | 4.4% | 2.6% |
| Photos with dashcam overlay text | (mixed in) | 1.8% |
| `text_language` fires | 3.9% | **2.1%** (21 photos) |
| `phone_number` fires | 1.1% (10 of 11 were timestamps / coordinates) | 0.1% (1 photo, correct: Zimbabwe) |
| StreetCLIP top-1 on photos with a language clue → fused (weight 1) | 59.0% → 59.0% (3 fixed, 3 broken) | 61.9% → 52.4% (0 fixed, 2 broken) |
| All dev top-1, StreetCLIP → StreetCLIP + text | 60.7% → 60.7% | 60.7% → 60.5% |

  Mean log-likelihood ratio, log(P(true country) × 222), where above 0 means the clue points toward the truth: **StreetCLIP +3.96** (helps on 96% of photos), **text_language −0.23** (helps on 52%), phone_number +1.76 (n = 1).

- **Takeaways:**
  - **Text is too rare and too noisy at OSV-5M resolution to help in Phase 1.** Only 2.6% of photos have any readable sign text, and what's read is mostly brand names ("UHaul", "Cuci Motor", "Ville Santé" in Brazil), OCR misreads ("TÜRKMENBAŞY" losing its Ş → Czech), or one or two words. On average the language clue points slightly *away* from the true country. 1e should give it a low weight, and the number above is the yardstick.
  - **Dashcam overlays are a second text source, and a shortcut.** Cameras burn speed, timestamps and labels ("PAPAGO! S37", "MIC OFF/HDR") into frames; before filtering they were half of all "text" and 10 of 11 phone fires. One Thai camera burns in its **own GPS coordinates** ("N14.547990 E100.182389"), which a trained model could learn to read. That matters for Phase 2.
  - **Script is more reliable than language.** The correct reads were mostly non-Latin (Arabic → Morocco region) or long Spanish phrases. A future version could vote on script alone (Thai, Hangul, Georgian, Cyrillic) and only trust Latin-script language ID on longer text.
  - **Known gaps:** EasyOCR has no Georgian, Armenian, Greek, Hebrew, Khmer, Lao, Burmese, Sinhala or Ethiopic model, and its Tamil model is broken. CLDR can't separate countries sharing an official language (Argentina vs Paraguay are both Spanish).
  - Fixes on the way: CLDR lists dozens of regional languages for Russia (Russian came out 6% → fixed by one shared regional budget), and `hi_Latn` overwrote `hi` (Hindi → Fiji → fixed by merging script variants).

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
