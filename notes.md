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
  - **`data/`**
    - **`quadtree.py`**: rebuilds OSV-5M's `quadtree_10_N` map cells exactly. *0c.* Used in the notebook; Phase 2 geocell classes.
      - Start with a box around all points; if it holds ≥ N images and depth < 10, cut it into 4 at the midpoints.
      - Recurse in order SW, SE, NW, NE; number the leaf boxes in visiting order; drop empty boxes.
    - **`drives.py`**: groups sequences into drives. *0d.* Used by `make_splits.py`.
      - Per sequence: contributor, first/last time and position.
      - Sort by (contributor, start time); a sequence continues the previous drive if it starts within 5 min (≤5 min overlap allowed) and 2 km of it.
      - Drive ID = running count of "new drive" starts.
    - **`geo.py`**: `haversine_km`, the great-circle distance between two lat/lon points. *0d.* Used by drives, splits, the country table and metrics.
  - **`eval/`**
    - **`metrics.py`**: all scoring. *0d onward.* Used by `run_baselines.py` and every future model.
      - `summarize()`: distance per image → median, % within each threshold, mean GeoGuessr score; top-k country hits → top-1, top-5, macro top-1.
      - `by_group()`: the same metrics per group (e.g. continent).
    - **`continents.py`**: country code → continent table for per-region breakdowns. *0d.*
  - **`extractors/`, `models/`, `training/`, `fusion/`**: empty placeholders for Phases 1–6.
- **`notebooks/osv5m_analysis.ipynb`**: the Phase 0c analysis, one numbered section per column group, ending in a summary table. *0c.* Reads `data/osv5m/` and `data/derived/`.
- **`tests/test_metrics.py`**: checks haversine (Paris→London ≈ 343 km, across the date line), the GeoGuessr formula, top-k logic and continent coverage. *0d.* Run with `python -m pytest tests`.

Generated data (not in git):
- **`data/osv5m/`**: `train.parquet`, `test.parquet`, `images/train/{00,01,02}/*.jpg`.
- **`data/splits/`**
  - `splits.parquet` (id → set, dev flag, drive, contributor, country)
  - one `.txt` ID list per set
  - `summary.json`
- **`data/derived/`**
  - `countries.parquet`
  - `baselines.json`
  - `quadtree_cells.parquet`
  - `overlay_scan.parquet`
  - `overlay_maps.npz`
