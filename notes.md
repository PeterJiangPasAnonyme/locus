## PROGRESS

### Phase 0: Setup + Data Exploration
In this step we build test sets, metrics, and baseline scores on the OSV-5M dataset so we have a consistent measure for future builds. We conduct a detailed analysis on the data to understand shortcuts that our models might take advantage of.

- **0a Initiation.** Sets up git repo and codebase.

- **0b Data Download.** Fetches OSV-5M's two metadata CSVs from Hugging Face and converts them to Parquet (a compressed, column-based table format that loads ~10× faster than CSV):
  - `data/osv5m/train.parquet` (4,894,684 images)
  - `data/osv5m/test.parquet` (210,122 images)
  - Image shards: `data/osv5m/images/train/00`, `01` and `02` (150k photos).

- **0c Notebook Analysis** (`notebooks/osv5m_analysis.ipynb`). Important findings:
  1. **Imbalance.** 222 countries, but the US is 25% of train and 7 countries cover half the data. 80 countries have under 1,000 images. The official test is deliberately more even (US 11.4%), so "learn that the US is common" approach works on train but not on test.
  2. **Sequence / contributor organization.**
     - A *sequence* is one contributor's upload chunk.
     - Long drives get chopped into several sequences: 32% of the time, a contributor's next sequence starts within 5 min and 2 km of the previous one.
     - Each sequence has exactly one contributor.
     - Train and test share no sequences, but 98% of test images come from contributors who also appear in train.
  3. **Shortcut risks.** A model can score well without learning geography:
     - Single contributors dominate some countries (Trinidad 98%, Pakistan 95%).
     - Some cameras have burned-in watermarks or a visible car hood. 7–12% of train sits in flagged contributor×country groups.
     - Metadata like `road_index` is a pure function of country.

- **0d Splits, Metrics, and Baselines.**
  1. **Splits.** First, sequences are grouped into *drives*: a contributor's sequences that follow each other within 5 min and 2 km. Then whole contributors are assigned to sets, so no photographer appears in two sets (drives stay together automatically).

     | Set | Size | Goal |
     |---|---|---|
     | train | 4.46M | Model training |
     | val | 172k | Tuning choices (thresholds, weights) |
     | dev | 1,000 | Small slice of val on-disk |
     | test_official | 210k | OSV-5M's test set - provides direct comparison to published papers, but photographers overlap with train |
     | test_unseen | 172k | Photographers never seen in train |

  2. **Metrics** (`ml/eval/metrics.py`, definitions in `EXPERIMENTS.md`):
     - Country: top-1, top-5, macro top-1.
     - Distance: median km error, % within 25/200/750/2500 km.
     - GeoGuessr score.

  3. **Baselines** (Strategies that don't look at the photo at all):
     - *Always guess US:* 11.4% on test_official.
     - *Guess the photographer's usual country:* 68.3% on test_official, but only 22.8% on test_unseen. That gap is the shortcut.
     - *Know the true country, guess its centre point:* a ceiling of ~3,250–3,680 GeoGuessr points. A country-only model (Phase 1) can't beat this.

### Phase 1: Rough End-to-End Version
In this step we build all three steps (find clues, ask specialists, combine) from borrowed models and get a first real score on photos. Every specialist outputs the same thing: a probability for each of the 222 countries, so later phases can swap in our own models without changing anything else.

- **1a Pipeline Skeleton.** The plumbing every specialist plugs into. No ML yet.
  1. **Clue** (`ml/clues.py`): the shared output format - type, box, what was seen, and a country distribution.

  2. **Runner with cache** (`scripts/run_extractors.py`): runs specialists over an image set once and saves their clues to `data/runs/`. Models take seconds per image; fusion and scoring take milliseconds, so we can re-tune fusion without re-running models.

  3. **Scoring** (`scripts/score.py`): combines each image's clues with fusion v0 and scores them with the 0d metrics, overall and per continent.

  4. **Sanity check:** a fake specialist that always returns train frequencies reproduces the 0d always-US baseline exactly (14.0% top-1, 461 points on dev).

- **1b StreetCLIP** (`ml/extractors/streetclip.py`). The whole-scene specialist, borrowed for now (tagged BASELINE; our Phase 2 model must beat it).
  1. **How it works:** StreetCLIP turns a photo and a sentence into vectors in the same space. We compare each photo with 222 sentences ("A Street View photo in France.") and turn the similarities into country probabilities. No training on our data (zero-shot).

  2. **Result on dev:** 60.7% top-1 and 2,753 GeoGuessr points, up from 14.0% and 461 for always-US. That's ~79% of the 3,500-point ceiling for a country-only guess.

  3. **Georgia bug:** 29 of 140 US photos were called the country Georgia, because StreetCLIP's training captions use "Georgia" for the US state. Renaming the prompt to "Georgia, the Caucasus" fixed all 29.

  4. **Findings:** remaining mistakes are mostly neighbours (Argentina→Paraguay, Russia→Belarus, US↔Canada), which text clues should fix. Africa is weakest (32% top-1). Its confidence is honest - when it says 80% it's right ~86% of the time.

- **1c OWLv2** (`ml/extractors/owlv2.py`). Step 1, finding clues, borrowed for now (tagged TOOL; the baseline for our Phase 5 detector).
  1. **How it works:** OWLv2 takes text queries ("a roadside bollard", "a street name sign") and draws scored boxes around matches. Boxes don't vote on a country yet - text boxes go to OCR in 1d, the rest seed the Phase 3 clue dataset.

  2. **Thresholds:** picked per clue type by looking at contact sheets of crops grouped by score (`scripts/clue_sheets.py`), e.g. bollards are real from 0.30, poles from 0.20.

  3. **How often clues appear on dev:** utility poles 71%, any text-bearing sign 50%, road signs 34%, bollards 11%, plates 11%.

  4. **Findings:** crops are tiny (~20–30 px, since photos are only ~512 px tall), so most signs are unreadable. Plates are blurred by Mapillary. Africa has the fewest clues. The "chevron" query failed but found painted road lines instead - a useful clue for later.

- **1d Text Specialists** (`ml/extractors/text.py`). Read the sign boxes from 1c, guess the language, and turn it into countries. All borrowed (tagged TOOL).
  1. **How it works:** EasyOCR reads each sign crop in 12 scripts and keeps the best one. All the photo's text goes to fastText language ID, then a lookup table (`ml/data/languages.py`, built from Unicode CLDR data) turns the language into country probabilities. Digit runs go to a phone-number parser.

  2. **Result on dev:** the language clue fires on only 2.1% of photos and slightly hurts when added to StreetCLIP (top-1 60.7% → 60.5%). Its average log-likelihood ratio is −0.23, against +3.96 for StreetCLIP.

  3. **Why:** photos are too small to read most signs (2.6% have any readable sign text), and what's read is mostly brand names, misreads, or one or two words.

  4. **Findings:** half of the raw "text" was dashcam overlay (speed, timestamps, camera labels), now filtered out. One Thai camera burns its own GPS coordinates into the frame - a cheat a trained model could learn. Script (Thai, Arabic, Cyrillic) is a more reliable clue than language.

- **1e Fusion v0** (`ml/fusion/v0.py`, `ml/fusion/pin.py`, tuning in `scripts/tune_fusion.py`). Step 3, combining, with hand-picked settings.
  1. **Prior strength:** multiply in the train country mix raised to the power 0.75, a softened version of "the US is common". Worth +8 top-1 points (60.7% → 68.8%), at a cost of 3 points of macro top-1 because small countries get pulled toward big neighbours.

  2. **Clue weights:** StreetCLIP 1 (already well calibrated), language 0.25 (a coin flip on dev, kept small for sharper photos later), phone 1. Text changes only 3 dev photos.

  3. **Map pin:** instead of the top country's centre, pick the point with the best *expected* GeoGuessr score over all likely countries. Same countries, median error 812 → 603 km, +100 points.

  4. **Result on dev:** 68.8% top-1, 90.5% top-5, 2,938 GeoGuessr points (StreetCLIP alone: 60.7% and 2,753). Settings were picked on dev, so 1f checks them on the test sets.

- **1f Full Evaluation** (`scripts/eval_phase1.py`, numbers in `EXPERIMENTS.md`). The 1e system, unchanged, on 1,000 photos from each test set.

  | Set | Top-1 | GeoGuessr | vs StreetCLIP alone |
  |---|---|---|---|
  | test_unseen | 75.7% | 3,363 | +10 top-1, +184 points |
  | test_official | 58.2% | 2,365 | +6 top-1, −90 points |

  1. **test_unseen (the honest score):** works as designed - 92% of the country-only ceiling, and dev predicted it correctly.

  2. **test_official:** more right countries but fewer points. Its photos are spread evenly across the map, even inside countries (half of its US photos are in the west vs a third in train), so the prior and the pin, which both learned "where photos usually are" from train, pull guesses the wrong way. Dev didn't catch this because its photos come from val, which clusters like train.

  3. **Lesson:** a dev set has to match the target in *where photos are*, not just in which countries. We didn't re-tune on test; a spatially even dev set is a fix for later.

  4. **Still weakest:** Africa (32–47%) and rare countries - the targets for Phase 2.

---

## FILES

Committed code (the `data/` folder is generated and never committed):

- **`CLAUDE.md`**: instructions for Claude sessions (working style, rules, current status). Local only - gitignored. *All phases.*
- **`DESIGN.md`**: architecture, three-step model, roadmap, detailed progress log. *All phases.*
- **`EXPERIMENTS.md`**: lab notebook with one entry per run, plus metric definitions. *0d onward.*
- **`notes.md`**: this file.
- **`requirements.txt`**: Python packages to install. *0a.*
- **`.gitignore`**: keeps `data/`, weights, `.venv/` and caches out of git. *0a.*
- **`scripts/`**: runnable programs, each producing files in `data/`.
  - **`run_extractors.py`**: runs specialists over a set and caches their clues. *1a.* Uses `ml/data/images.py` and `ml/extractors/registry.py`; writes `data/runs/<set>/<extractor>.jsonl`, read by `score.py`. Extractors that need another's output (text needs owlv2) get it from that cache.
    - Pick image ids (dev, or a fixed sample of a split's on-disk images with `--limit`).
    - Skip images already in the cache with the same extractor version; delete lines from older versions.
    - For each remaining image: open it, call the extractor, append one JSON line (id, version, seconds, clues).
  - **`clue_sheets.py`**: contact sheets of detector crops for picking thresholds by eye. *1c.* Reads `data/runs/<set>/owlv2.jsonl`; writes `data/derived/clue_sheets/<set>/`.
    - Per clue type: one row per score band, random crops from that band with their score.
    - `--examples N`: draws the kept boxes on the N photos with the most clue types.
  - **`score.py`**: scores cached clues. *1a onward.* Reads `data/runs/`; uses `ml/fusion/v0.py` and `ml/eval/metrics.py`.
    - Load every image's clues from the chosen extractors.
    - Fuse them into one distribution with the 1e settings (or a flat, full-train, or no prior).
    - Top-5 countries = prediction; map point = expected-score pin (or the top country's point); print metrics overall and per continent.
  - **`tune_fusion.py`**: picks fusion settings on dev and prints the ablation table. *1e.* Reads `data/runs/dev/`; uses `ml/fusion/`.
    - Precompute each clue type's log probabilities once, so every setting is a matrix sum.
    - Grid over prior strength × StreetCLIP weight, then text weights; score each on dev and on dev reweighted to the train mix.
    - Ablation: add one piece at a time, then remove one at a time from the final setup.
  - **`eval_phase1.py`**: the Phase 1 report on dev, test_unseen and test_official. *1f.* Reads `data/runs/` and `data/derived/baselines.json`; uses `score.py`'s `predict`.
    - On the same sampled photos: always-US, true country's point, StreetCLIP alone, and the full Phase 1 system; plus the full-set contributor oracle.
    - 95% bootstrap intervals, rare vs common countries, per-continent table.
  - **`download_osv5m.py`**: downloads metadata and image shards. *0b.* Produces `data/osv5m/`; everything else reads it.
    - Download `train.csv` / `test.csv` from Hugging Face.
    - Stream each CSV in 500k-row chunks into Parquet with a fixed schema (IDs stay text); delete the CSV.
    - For each requested shard: download the zip, extract it to `images/<split>/<NN>/`, delete the zip.
  - **`scan_overlays.py`**: finds watermarks and car hoods without ML. *0c.* Reads train metadata and shard 00; writes `data/derived/overlay_scan.parquet` and `overlay_maps.npz` (used by the notebook).
    - Group images by contributor×country; shrink up to 60 per group to 256×144.
    - Per pixel: variation across the group's photos, and edge sharpness of the group's average photo.
    - Mark pixels that are unusually constant or unusually sharp; score the top and bottom bands; flag groups above a threshold.
  - **`make_splits.py`**: builds the five sets. *0d.* Reads both Parquets and uses `ml/data/drives.py` and `ml/data/geo.py`; writes `data/splits/`, which `make_country_table.py` and `run_baselines.py` read.
    - Give each contributor a home country (where they shoot most). Contributors with >5,000 images stay in train.
    - Per country, shuffle eligible contributors with a fixed hash; add them to val until it holds 3% of the country, then to test_unseen until it holds 3%. Skip any contributor that would push a set above 6%.
    - Drop train images within 250 m of a val/test_unseen image (BallTree nearest-neighbour search).
    - Tag every image with its drive ID.
    - Pick dev: val images with photos on disk, per-country quotas following the official test's mix.
  - **`make_country_table.py`**: one row per country. *0d.* Reads splits and train metadata; writes `data/derived/countries.parquet`, used by `run_baselines.py` and later by Phase 1 to turn a country guess into a map point.
    - Count images per split; flag countries with <1,000 train images as rare.
    - Representative point = medoid: of up to 2,000 sampled photos, the one with the smallest average distance to the others.
    - Drive side from a fixed list of left-hand-traffic countries (fixes the dataset's wrong labels).
  - **`run_baselines.py`**: scores four no-pixel predictors on val, dev, test_unseen and test_official. *0d.* Reads splits, metadata and the country table; uses `ml/eval/metrics.py`; writes `data/derived/baselines.json`. Results are copied into `EXPERIMENTS.md`.
    - Build each predictor's guesses (top-5 countries plus a map point): always-US, random-by-frequency, contributor's usual country, true country's point.
    - Call `summarize()` for each predictor and set, then print the tables.
- **`ml/`**: the reusable library (imported by scripts and, later, models).
  - **`clues.py`**: the `Clue` record and the fixed country order (`countries()`, from `data/derived/countries.parquet`). *1a.* Used by every extractor, fusion and scoring.
    - Checks a clue's distribution covers every country and sums to 1.
    - Converts clues to and from JSON for the cache.
  - **`data/`**
    - **`quadtree.py`**: rebuilds OSV-5M's `quadtree_10_N` map cells exactly. *0c.* Used in the notebook; Phase 2 geocell classes.
      - Start with a box around all points; if it holds ≥ N images and depth < 10, cut it into 4 at the midpoints.
      - Recurse in order SW, SE, NW, NE; number the leaf boxes in visiting order; drop empty boxes.
    - **`drives.py`**: groups sequences into drives. *0d.* Used by `make_splits.py`.
      - Per sequence: contributor, first/last time and position.
      - Sort by (contributor, start time); a sequence continues the previous drive if it starts within 5 min (≤5 min overlap allowed) and 2 km of it.
      - Drive ID = running count of "new drive" starts.
    - **`languages.py`**: language → country lookup table from Unicode CLDR data (via `babel`). *1d.* Used by `text.py`.
      - Per country, weight each language by official status (official 1.0, regional 0.3 shared, other 0.05 × speaker share); normalize.
      - Merge script variants ("hi" + "hi_Latn"); P(country | language) ∝ P(language on signs | country), no country-size factor.
    - **`country_names.py`**: country code → everyday English name for text prompts ("Russia", not "Russian Federation"). *1b.*
    - **`images.py`**: finds image files on disk and the ids in each set. *1a.* Used by `run_extractors.py` and `score.py`.
    - **`geo.py`**: `haversine_km`, the great-circle distance between two lat/lon points. *0d.* Used by drives, splits, the country table and metrics.
  - **`eval/`**
    - **`metrics.py`**: all scoring. *0d onward.* Used by `run_baselines.py` and every future model.
      - `summarize()`: distance per image → median, % within each threshold, mean GeoGuessr score; top-k country hits → top-1, top-5, macro top-1.
      - `by_group()`: the same metrics per group (e.g. continent).
    - **`continents.py`**: country code → continent table for per-region breakdowns. *0d.*
  - **`extractors/`**: the specialists. *1a onward.*
    - **`base.py`**: the interface - photo in, list of Clues out; `name` and `version` drive the cache.
    - **`registry.py`**: extractor name → class, so scripts pick extractors by name.
    - **`prior.py`**: fake specialist that ignores the photo and returns train frequencies. Sanity check for the pipeline.
    - **`text.py`**: OCR + language + phone-number specialists. *1d.* Needs the `owlv2` boxes (passed in as `upstream`); uses `ml/data/languages.py`; downloads fastText lid.176 to `data/models/` on first use.
      - Crop each sign box, upscale to ≥64 px tall, find text lines, read them with each script's recognizer; keep the best script whose letters are mostly its own.
      - Set aside dashcam overlay lines (speed, coordinates, times, dates, camera labels, or bottom 15% of the frame).
      - Join the photo's text → language probabilities → country distribution, softened by language confidence → one `text_language` clue.
      - Digit runs → libphonenumber → countries where the number is valid → one `phone_number` clue.
    - **`owlv2.py`**: OWLv2 clue detector. *1c.* Runs on the Mac GPU (MPS); `kept()` filters boxes by `THRESHOLDS`, used by scoring and 1d.
      - Send 10 text queries with each photo; keep every box scoring ≥ 0.05.
      - Merge overlapping boxes of the same type (non-maximum suppression); keep at most 15 per type.
      - Save each as a `box` clue (type, score, pixel coordinates, no country vote).
    - **`streetclip.py`**: StreetCLIP zero-shot scene specialist. *1b.* Uses `ml/data/country_names.py`; runs on the Mac GPU (MPS).
      - Once: encode one sentence per country ("A Street View photo in {name}."), with "Georgia, the Caucasus" for GE.
      - Per photo: encode the image, cosine similarity to every sentence, ×100, softmax → one `scene` clue.
      - Keeps the image embedding in the clue, so prompt variants can be re-scored without re-running the model.
  - **`fusion/`**: step 3. *1a, 1e.*
    - **`v0.py`**: `fuse()` - log prior + weighted sum of each clue's log probabilities, back to probabilities. Holds the 1e settings (`PRIOR_ALPHA`, `WEIGHTS`).
    - **`pin.py`**: turns a country distribution into one map point. Used by `score.py` and `tune_fusion.py`.
      - Once: sample 50 train photo locations per country; for every (country, candidate point) pair, the average GeoGuessr score of that pin for that country's photos.
      - Per photo: expected score of each candidate = country probabilities × that table; pick the best.
  - **`models/`, `training/`**: empty placeholders for Phases 2–6.
- **`notebooks/osv5m_analysis.ipynb`**: the Phase 0c analysis, one numbered section per column group, ending in a summary table. *0c.* Reads `data/osv5m/` and `data/derived/`.
- **`tests/`**: run with `python -m pytest tests`.
  - **`test_metrics.py`**: checks haversine (Paris→London ≈ 343 km, across the date line), the GeoGuessr formula, top-k logic and continent coverage. *0d.*
  - **`test_pipeline.py`**: checks Clue JSON round-trip, building distributions, that fusion sharpens agreeing clues and ignores zero-weight ones, that the cache drops lines from old extractor versions, OWLv2 thresholds, that fusion skips boxes, script detection, phone parsing, overlay patterns, the language table, and the map pin. *1a, 1c, 1d, 1e.*

Generated data (not in git):
- **`data/osv5m/`**: `train.parquet`, `test.parquet`, `images/train/{00,01,02}/*.jpg`, `images/test/00/*.jpg`.
- **`data/splits/`**
  - `splits.parquet` (id → set, dev flag, drive, contributor, country)
  - one `.txt` ID list per set
  - `summary.json`
- **`data/runs/<set>/<extractor>.jsonl`**: cached clues, one line per image (`dev`, `test_unseen_1000`, `test_official_1000`).
- **`data/models/lid.176.bin`**: fastText language-ID model (downloaded automatically).
- **`data/derived/clue_sheets/<set>/`**: contact sheets per clue type and example photos with boxes drawn.
- **`data/derived/`**
  - `countries.parquet`
  - `baselines.json`
  - `quadtree_cells.parquet`
  - `overlay_scan.parquet`
  - `overlay_maps.npz`
  - `pin_points.parquet` (map-pin candidates)
