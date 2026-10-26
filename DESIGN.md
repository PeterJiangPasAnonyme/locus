# Locus — Design Document (v1)

> A geolocation helper and GeoGuessr trainer. Give it an image, a Street View link, or a random scene, and it finds the clues in the image, circles them, lists the possible answers with confidence levels, and builds **personalized drills** so you get better at spotting those clues yourself.

This is a living document. Every phase in the roadmap (§5) ends with an update here.

**Changelog**
- v2.5: Phase 1f: Phase 1 evaluated on both test sets; Phase 1 complete. Finding: dev predicts test_unseen but not test_official (spatial spread).
- v2.4: Phase 1a–1e: pipeline + cache, StreetCLIP, OWLv2, text specialists, fusion v0 settings and expected-score map pin (§5.1, EXPERIMENTS.md).
- v2.3: Phase 0d done: contributor-disjoint splits + dev set, drive IDs, country table (medoids, drive-side fix), metrics module, no-pixel baselines (§5.1, EXPERIMENTS.md). Phase 0 complete.
- v2.2: Phase 0c analysis (`notebooks/osv5m_analysis.ipynb`): quadtree reproduced, overlay scan, contributor leakage in official test (§5.1).
- v2.1: Phase 0a/0b done. Repo skeleton, venv, OSV-5M download script (§5.1).
- v2: Added the three-step framing (§0.0). The roadmap now builds a rough end-to-end version first, then replaces one box at a time.
- v1: Each ML component is now tagged **TOOL / BASELINE / BUILD**. The plan now centers on a self-built clue dataset. "Learn" is now an adaptive drill system instead of a link library. The roadmap has been reordered.
- v0: Initial design.

---

## 0. Core ideas

### 0.0 The three steps (the mental model for everything)
When an image comes in:
1. **Find clues.** A detector draws boxes: sign, plate, bollard, text. *Built from:* OWLv2 at first (borrowed), later your own fine-tuned YOLO.
2. **Ask specialists.** A lookup table (not ML) sends each box to the right model: text → OCR + language ID, plate → plate classifier, bollard → bollard classifier. A **whole-scene specialist** handles things that aren't neat objects (vegetation, buildings, terrain). *Built from:* tools for solved problems; models you train on OSV-5M clue crops for the rest.
3. **Combine.** Fusion merges every specialist's country probabilities into a final answer plus certainty. *Built from:* weights learned on held-out OSV-5M photos.

**OSV-5M** (street photos with true GPS) feeds every step: it's the source of clue crops, of their free country labels, of training data for the scene model, and of the final test set. Each use draws on a separate split.

### 0.1 Clues are evidence, fusion is inference
Every clue extractor outputs the same thing: **where the clue is in the image, what it saw, and a probability distribution over regions.**

```
Clue {
  id, type            # "text_language", "phone_number", "plate", "bollard", "pole", "sign_style", "driving_side", ...
  region_px           # bbox or polygon in image coordinates (what we circle)
  raw                 # what was seen: OCR text, crop reference, ...
  candidates: [ {label: "FR", level: "country", p: 0.71}, {label: "BE", p: 0.12}, ... ]
  explanation         # "Red-and-white bollard with black band; common in France"
  drill_link          # → Learn drill for this clue type/region
}
```
A **fusion** step combines all clues plus a whole-image prior into one final, calibrated distribution.

### 0.2 Every ML component has one of three roles

| Tag | Meaning | Rule |
|---|---|---|
| **TOOL** | Pretrained model or library used as-is | Only for solved problems (OCR, segmentation masks, phone parsing). Retraining these would teach little. |
| **BASELINE** | Pretrained model used **as the number to beat** | Your own model must be compared against it in the eval harness. |
| **BUILD** | You make it: data, model, training, evaluation | This is the core of the project. |

### 0.3 The key data trick: labels for free
OSV-5M images (and Mapillary images) come with GPS coordinates. If an auto-detector finds a bollard in a Norwegian image, that crop is labeled **"bollard, Norway"** without any manual work. This is called *weak supervision*. It lets you build a large clue dataset that doesn't exist publicly, and that dataset powers both your models (§2) and the Learn drills (§1.4).

---

## 1. UI structure

### 1.1 Top-level navigation

```
┌──────────────────────────────────────────────────────────────────┐
│  LOCUS        [ Analyze ]   [ Play ]   [ Learn ]       (profile) │
└──────────────────────────────────────────────────────────────────┘
```

| Mode | Purpose | Input |
|---|---|---|
| **Analyze** | "Where is this?" helper | Pasted/uploaded image, Street View URL, Mapillary URL |
| **Play** | Full GeoGuessr-style rounds with a clue breakdown after each guess | Random scene (Mapillary / OSV-5M pool) |
| **Learn** | Short drills targeting one skill, adapted to your weak spots | Generated from the Locus clue dataset |

Play and Learn feed the same **skill profile**: every guess or drill answer updates your estimated mastery for each (clue type × region).

### 1.2 Analyze page

```
┌───────────────────────────────────────────┬──────────────────────────┐
│                                           │  TOP GUESSES             │
│        IMAGE CANVAS                       │  1. France      71% ███▋ │
│   (zoom/pan; SVG overlay on top)          │  2. Belgium     12% ▋    │
│                                           │  3. Switzerland  6% ▎    │
│     ①◯ sign        ②◯ bollard             │  ─────────────────────── │
│                                           │  CLUES (sorted by impact)│
│              ③◯ license plate             │  ① Text: French    [on]  │
│                                           │     → FR / BE / CH       │
│   [toggle overlays] [show heatmap]        │     🎯 Drill this →      │
│                                           │  ② Bollard: FR     [on]  │
├───────────────────────────────────────────┤  ③ Plate: EU, F band [on]│
│  MAP: choropleth of fused probability     │  ④ Drives on right       │
└───────────────────────────────────────────┴──────────────────────────┘
```
- **Hover on a clue card**: its circle is highlighted and the map shows only that clue's distribution.
- **Toggle a clue on or off**: the fused map updates live. Fusion runs client-side.
- **"Drill this"**: opens a Learn session for that clue type and region (e.g. "French vs Belgian bollards").
- **Streaming**: clue cards appear as each extractor finishes.

### 1.3 Play page

```
Round 3/5   ⏱ 1:42                                   Score: 11,840
┌─────────────────────────────────────────┐ ┌─────────────────────┐
│   Scene viewer (image or panorama via   │ │   Guess map         │
│   Mapillary JS / Pannellum)             │ │   (click to place)  │
│   [💡 Hint: reveal 1 clue (-500 pts)]   │ │   [ GUESS ]         │
└─────────────────────────────────────────┘ └─────────────────────┘
After guessing → Analyze-style breakdown + "the clue you missed was ②"
               + "Add a drill on ② to your queue?"
```
Settings: region filter, time limit, "only scenes containing clue type X".

### 1.4 Learn page: adaptive drills
The user picks a goal, or accepts the suggested one. Locus then generates short sessions (about 10 exercises, 3–5 minutes).

**Choosing a goal**
```
What do you want to train?
  [ Bollards — Europe ]  [ Plates — South America ]  [ Scripts: Cyrillic languages ]
  [ Road lines — Americas ] [ Canadian provinces ]   [ My weak spots (recommended) ]
```

**Exercise types** (all generated automatically from the clue dataset and scene pool):

| Exercise | What the user does | What it trains |
|---|---|---|
| **Crop ID** | See one cropped clue (a bollard) → choose a country from 4 options | Recognizing a single clue |
| **Pair discrimination** | Two lookalike options (Slovakia vs Czechia plates; Norway vs Sweden bollards) | Telling apart pairs you confuse |
| **Spot the clue** | Full scene → click the most informative object. Compared against detector boxes | Knowing *where to look* |
| **Narrow down** | Full scene with progressive reveals → pick a region, then refine | Combining several clues |
| **Side-by-side review** | After a mistake: your answer vs the correct one, with example crops from both countries | Fixing a specific confusion |

**How exercises are chosen (the adaptive part)**
- Each (clue type × region) is a **skill**. Each exercise item has a **difficulty**.
- An Elo-style model updates both after every answer. Your skill goes up when you beat hard items, and an item's difficulty goes up when many users miss it.
- New items start with a difficulty from **your clue classifier's confidence**: crops the model finds ambiguous start out "hard".
- Session builder: about 70% items near your current level, 20% review of items due under spaced repetition, and 10% stretch items. It also targets your top **confusion pairs** from Play mode.
- One external link (Wikipedia / Plonk It) appears after the review step, for optional further reading. It isn't the main content.

**Progress view**: a mastery heatmap (clue types × regions), your most common confusion pairs, and a streak/history chart.

### 1.5 Frontend tech
Next.js (React + TypeScript), Tailwind, MapLibre GL or Leaflet with OSM tiles, and an SVG/Konva overlay for circles. Mapillary JS for panoramas.

---

## 2. ML process

### 2.1 Pipeline overview

```
input → 0. Ingest      EXIF GPS, URL parsing (lat/lng/heading), fetch image + metadata
      → 1. Perception  global embedding · detection (your fine-tuned detector) · OCR · masks
      → 2. Extractors  each → Clue{candidates}   (run in parallel)
      → 3. Fusion      prior × Π clue likelihoods^w → calibrated distribution
      → 4. Refine      (stretch) retrieval kNN / street-name lookup → lat/lng
      → 5. Explain     explanations + drill links
```

### 2.2 Component table

| Component | Role | Pretrained / external piece | What you build |
|---|---|---|---|
| **Whole-image geolocation** | BUILD (StreetCLIP, GeoCLIP = BASELINE) | Frozen CLIP/SigLIP image encoder | Linear probe → country; then a **geocell classification head** trained on OSV-5M; later partial fine-tuning |
| **Clue dataset ("Locus-Clues")** | BUILD | OWLv2 / Grounding DINO for auto-boxes (TOOL) | Mining pipeline, crop extraction, inherited country labels, dedup, filtering, hand-corrected subset, dataset card |
| **Clue detector** | BUILD (OWLv2 = BASELINE) | YOLO architecture + COCO weights | Fine-tune on your corrected boxes for classes like bollard, utility pole, plate, chevron, road sign, road line. Compare mAP/speed vs OWLv2 |
| **Clue classifiers** (bollard, pole, plate, sign style, road line → country) | BUILD | Pretrained CNN/ViT backbone (for the fine-tuned version) | v1 a small CNN from scratch (learn the training loop); v2 fine-tuned backbone. Handle label noise and class imbalance |
| **Driving side** | BUILD | — | Classifier on scene / road-region crops. Labels come free from country → driving side (Wikidata) |
| **Text language** | TOOL | PaddleOCR + fastText language ID | Language → country mapping, handling short and noisy text |
| **Phone numbers** | TOOL | libphonenumber | Regex candidate extraction from OCR text |
| **EXIF GPS** | TOOL | — | Read metadata, strip it before storage |
| **Masks for circles** | TOOL | SAM 2 (prompted with detector boxes) | — |
| **Fusion + calibration** | BUILD | — | Product of experts → learned weights → temperature scaling. Reliability diagrams, ablations |
| **Learn skill model** | BUILD | — | Elo-style user ability / item difficulty, spaced-repetition scheduler, exercise generator |
| **Retrieval refinement** | BUILD (stretch) | FAISS (TOOL) | Embedding index over OSV-5M, kNN → lat/lng |
| **Vegetation, sun** | Stretch | BioCLIP, GBIF, pysolar | Only if time allows; weak signals |

About 60–70% of the ML is your own work (data, trained models, fusion, evaluation, skill modeling). Pretrained models do the solved sub-tasks and act as the baselines your models must beat.

### 2.3 Clue dataset pipeline (the centerpiece)

```
OSV-5M / Mapillary images (with GPS)
   │
   ├─▶ OWLv2 prompts: "bollard", "utility pole", "license plate", "road sign", ...
   │       → boxes + scores
   ├─▶ filter: score threshold, min size, blur/occlusion check
   ├─▶ crop + store:  crop_id, image_id, class, box, lat, lng, country (inherited)
   ├─▶ dedup: perceptual hash / embedding similarity (same bollard from 5 frames)
   ├─▶ hand-correct ~500–1000 boxes in Label Studio  → gold set for detector training + eval
   └─▶ splits: by geography/sequence, not random (avoid leaking the same street into test)
```
Main issues you'll face and write up:
- **Label noise.** A crop labeled "Norway" might be an unusual Swedish-style bollard, or a detector false positive.
- **Class imbalance.** There are far more images from the US than from Bhutan.
- **Leakage.** Neighboring frames look nearly identical, so splits must be by geography or sequence.

### 2.4 Fusion
1. **v0**: `log P(r) = log prior(r) + Σ_i w_i · log P_i(r) + const`, with hand-set weights.
2. **v1**: learn `w_i` + temperature on a validation set (logistic regression over clue log-probs).
3. **v2**: calibration. Expected Calibration Error (ECE) and reliability diagrams, so that "71%" means right about 71% of the time.
4. **v3 (stretch)**: a small learned model over clue features, to capture interactions.

### 2.5 Evaluation (built in Phase 1, used in every phase)
- Data: a held-out OSV-5M split plus a fixed dev subset for quick runs.
- Geolocation: country top-1/top-5, median distance (km), % within 25/200/750/2500 km, GeoGuessr score `5000·exp(−d/1492.7)`.
- Detector: mAP@0.5 on the gold set.
- Classifiers: accuracy, confusion matrix, coverage (how often the clue fires) × accuracy when it fires.
- Fusion: ECE, plus an **ablation table** (accuracy with and without each clue).
- Keep `EXPERIMENTS.md`: one entry per run (date, change, numbers, takeaway).

---

## 3. System design

### 3.1 Architecture

```
┌──────────────────────────┐        ┌───────────────────────────────────────────┐
│  Next.js frontend        │  HTTPS │  FastAPI — API service                    │
│  Analyze / Play / Learn  │───────▶│  /analyze /jobs /games /drills /me        │
│  client-side fusion      │◀─SSE───│  validation, rate limit, URL parsing      │
└──────────────────────────┘        └──────┬───────────────┬────────────────────┘
                                           │ enqueue        │ read/write
                                           ▼                ▼
                               ┌────────────────────┐  ┌───────────────────────────┐
                               │ Redis              │  │ Postgres + PostGIS        │
                               │ job queue, cache,  │  │ users, games, analyses,   │
                               │ pub/sub → SSE      │  │ clue_crops, drill_items,  │
                               └─────────┬──────────┘  │ attempts, skill_state,    │
                                         ▼             │ region polygons           │
                               ┌──────────────────────┐└───────────────────────────┘
                               │ Inference worker(s)  │──▶ Object storage (crops, images)
                               │ models loaded once   │
                               └──────────┬───────────┘
                                          ▼ (cached, rate-limited)
                    Mapillary · Street View Static · Nominatim/Overpass · Wikidata

Offline (your laptop / Colab / Kaggle):
   dataset mining jobs → training scripts → eval harness → versioned model weights
```

### 3.2 Key decisions
- **API and inference worker are separate.** Inference is slow and memory-heavy; a queue keeps the API responsive and lets workers scale on their own.
- **SSE** streams clue results one by one.
- **Offline and online are separate.** Dataset mining and training are batch jobs. The server only loads finished, versioned weights.
- **Learn mostly doesn't need the GPU.** Drill items are pre-generated from the clue dataset and stored in Postgres, so serving a drill is just a database query plus the skill-model update.
- **Caching** by image hash, and for all third-party lookups (rate limits, $0 budget).

### 3.3 Data model (Learn-related)

```
clue_crops   (id, image_id, class, bbox, country, admin1, model_conf, verified)
drill_items  (id, exercise_type, skill_key, payload_json, difficulty, n_attempts)
attempts     (user_id, item_id, correct, answer, response_ms, ts)
skill_state  (user_id, skill_key, rating, last_seen, next_due)
confusions   (user_id, true_label, guessed_label, count)
```

### 3.4 API sketch

```
POST /api/analyze                {image | sv_url | mapillary_id}  → {job_id}
GET  /api/jobs/{id}/stream       SSE clue events → final
POST /api/games                  {settings}                        → round 1
POST /api/games/{id}/guess       {lat, lng, hints_used}            → truth, score, clues
POST /api/drills/sessions        {goal | "weak_spots"}             → 10 items
POST /api/drills/attempts        {item_id, answer, ms}             → correct?, review payload
GET  /api/me/skills                                                → mastery heatmap, confusions
```

### 3.5 Scene and data sources
- **OSV-5M**: training, evaluation, clue mining, and the offline Play pool. Derived from Mapillary (CC-BY-SA); attribute it.
- **Mapillary API**: fresh scenes for Play, more mining. Free with a token.
- **Google Street View**: Analyze-mode links and display only. **Google's terms forbid training on its imagery or building datasets from it.**

### 3.6 Repo layout

```
locus/
  apps/web/                 Next.js
  services/api/             FastAPI
  services/worker/          inference pipeline
  ml/
    data/                   OSV-5M loaders, clue mining pipeline
    models/                 geolocation head, classifiers, detector configs
    training/               training scripts + notebooks
    extractors/             one module per clue type (shared interface)
    fusion/
    eval/                   metrics, baselines, ablations
  learn/                    exercise generators, skill model, scheduler
  data/                     (gitignored) datasets, indexes, weights
  infra/                    docker-compose, deploy
  DESIGN.md  EXPERIMENTS.md
```

### 3.7 Deployment
Develop locally (`docker compose` for Postgres/Redis/MinIO). Train on Colab/Kaggle free GPUs. Demo: frontend on Vercel, ML backend on a Hugging Face Space. Check free-tier limits when we get there.

---

## 4. Additional suggestions
1. **Evaluate before building.** Every model change should show up as a number in `EXPERIMENTS.md`.
2. **Split by geography.** Near-duplicate frames make random splits look far better than reality.
3. **Show weak clues as weak.** The UI should label low-information clues as such.
4. **Big VLMs are not the predictor.** At most they could write explanation text.
5. **Résumé story**: "Built a weakly supervised dataset of N geo-clue crops; trained clue classifiers and a fine-tuned detector; designed calibrated probabilistic fusion; beat StreetCLIP by X pts on country accuracy; built an adaptive drill system using Elo-style skill modeling."
6. **Respect sources**: Mapillary attribution, Nominatim's 1 req/s limit, no Google imagery for training.

---

## 5. Roadmap

Strategy: first build a **rough end-to-end version** of all three steps from borrowed parts, with a score. Then **replace one box at a time** with your own, and each replacement should raise the score.

| # | Phase | Which box | Output |
|---|---|---|---|
| 0 | Setup + data exploration | — | Repo, env, a small OSV-5M slice, exploration notebook |
| 1 | Rough end-to-end version + eval harness | All 3, borrowed | OWLv2 → lookup table → OCR/language/phone + StreetCLIP → simple averaging; script scores against true GPS (baseline numbers) |
| 2 | Your whole-scene model | Step 2 (scene) | Linear probe → geocell head on frozen CLIP; beats StreetCLIP (**M1**) |
| 3 | Clue dataset mining | Data for step 2 | Phase 1 detector crops thousands of clues; country labels inherited from GPS; dedup; geographic splits (Locus-Clues v1) |
| 4 | Clue classifiers | Step 2 (objects) | Bollard/plate/pole/driving side: from-scratch CNN vs fine-tuned backbone |
| 5 | Your own detector | Step 1 | ~500–1000 hand-corrected boxes; fine-tuned YOLO vs OWLv2 (mAP, speed) |
| 6 | Learned fusion + calibration | Step 3 | Learned weights, temperature scaling, ECE, ablation table (**M2**) |
| 7 | API + Analyze UI | Product | FastAPI + Next.js: circles, clue cards, map, toggles |
| 8 | Learn: drills + skill model | Product | Exercise generators, Elo skill model, spaced repetition |
| 9 | Play mode | Product | Scene pool, scoring, hints, feeds skill profile (**M3**) |
| 10 | Production-ize | Product | Redis queue, workers, SSE, caching, deploy |
| S | Stretch | — | Retrieval kNN, admin-1 level, partial fine-tuning, vegetation, sun |

### 5.1 Progress log
**Phase 0 ✅ done**
- 0a ✅ git repo, `ml/` skeleton, `.gitignore` (`data/`, weights, `.venv/`). Env = plain `venv` + `requirements.txt` (`python3 -m venv .venv`, Python 3.11). Conda was dropped: the base Anaconda's libmamba solver is broken and the classic solver hung. Jupyter kernel: "Python (locus)".
- 0b ✅ `scripts/download_osv5m.py` fetches `train.csv`/`test.csv` → Parquet (drops `thumb_original_url`; IDs kept as strings) plus image shards (default: `images/train/00`), then deletes the CSVs. Current slice on disk (2.8 GB): `data/osv5m/{train,test}.parquet` (4,894,684 / 210,122 rows) + `images/train/00/*.jpg` (50,000 images, all matched to metadata by `id`).
  - OSV-5M facts: train = 98 zips × ~2.5 GB (~250 GB total), test = 5 zips (~9.4 GB). Metadata columns include `country`, `sequence`, `captured_at`, `drive_side`, `climate`, `land_cover`, `road_index`, `dist_sea`, `region`/`sub-region`/`city`, `quadtree_10_1000`, `creator_id`.
  - Hardware: M1, 8 GB RAM, ~50 GB free disk, so work on slices and stream large files.
- 0c ✅ `notebooks/osv5m_analysis.ipynb`: OSV-5M metadata analysis, one numbered section per column group (§12 = summary table). Key findings:
  - **Imbalance:** 222 countries; US = 24.9% of train; 7 countries cover 50%, 49 cover 90%; 80 countries have <1000 images. 87.5% of images are in the northern hemisphere.
  - **Train ≠ test mix:** the official test is resampled to be more even (US 11.4%, DE 5.6% → 0.6%; small countries ~7× more common). Trivial baseline = 24.9% train / **11.4% test**. A prior learned from train is wrong for test, which matters for fusion (§2.4).
  - **Quadtree:** `quadtree_10_N` = adaptive quadtree, split while a cell has >N images, max depth 10 (≈0.18° lat). 7 nested resolutions (N = 500…50000 → 18,201…268 cells). Cells over N are all depth-10 city cells. Balanced vs the fixed 100×100 `cell` grid. Ready-made geocell classes for Phase 2.
  - **Sequences:** 1.39M sequences, 45% single-image, median consecutive gap 222 m / 21 s. **0 sequences shared between train and official test**. Shards are random samples (shard 00 country mix matches full train to 3 decimals).
  - **Label bug:** `drive_side` (1 = left, 0 = right) is **wrong for GB** (all 138k coded right). Rebuild from country → side for Phase 4.
  - **Shortcut risk:** single creators take >80% of images in some countries (TT, PK, RW, …), and some have burned-in watermarks (Swedish Motormännen/roadroid banner). The model may learn the photographer instead of the place.
  - Codes `land_cover`/`climate`/`soil` have undocumented meanings. `dist_sea` units are unresolved (not km; lakes seem to count). Low priority.
- Deeper findings (same notebook, §5, §8–11):
  - **road_index** = one constant per country (139 have it, 83 missing), matching the WEF "quality of road infrastructure" 1–7 score. It's a pure function of country, so never use it as a feature or target.
  - **Sequence** = one contributor's upload chunk, cut by Mapillary's tools on time/distance gaps. Long drives get split: 32% of a contributor's next sequences start within 5 min and 2 km. **Test is ~1 km from train**, but 98% of test images share a contributor with train and 29% have a same-contributor, same-hour train neighbour, so official test scores can include photographer/camera shortcuts. **Plan: add a contributor-disjoint dev split in 0d.**
  - **Quadtree** reproduced exactly (100% of IDs, all 7 N) by `ml/data/quadtree.py`: root = data bbox, split at **≥ N** images, max depth 10, midpoint cuts, children SW→SE→NW→NE, DFS-numbered leaves (Z-order), empty children dropped. Test uses the train tree. IDs encode nothing on their own, so look up boxes in `data/derived/quadtree_cells.parquet`. Dense cities hit depth 10 (~25×14 km in Paris), which caps cell precision.
  - **Overlays:** `scripts/scan_overlays.py` (no ML: per contributor×country average photo, static + sharp pixels in the top/bottom bands). Flags 70–124 groups = **7–12% of train** (60% of train scanned); worst-hit countries are KW 95%, RW 92%, QA 73%, SV 71%. Cropping the top 12% + bottom 25% removes a median 81% of overlay pixels but fully cleans only ~40% of groups. Deleting `creator_id` doesn't help (the model sees pixels). Plan: crop and/or mask, cap per-contributor share, contributor-disjoint eval, saliency checks in Phase 2. Clue-crop classifiers (Phase 4) are mostly unaffected.
- 0d ✅ splits, dev set, metrics, baselines.
  - **Drives** (`ml/data/drives.py`): sequences sorted per contributor; a sequence continues the previous drive if it starts ≤5 min after it ended (≤5 min overlap allowed) and ≤2 km from its last frame. 1.47M sequences → 975k drives. **10.8% of official test images share a drive with a train image** (another leakage measure).
  - **Splits** (`scripts/make_splits.py` → `data/splits/`: `splits.parquet` with id/split/dev/drive, one `.txt` id list per set, `summary.json`). Unit = contributor. Contributors with >5,000 images (143 accounts, 51% of train) always stay in train. Per home country, contributors in hashed order fill val to 3%, then test_unseen to 3%, never letting a set exceed 6% of a country. Train images within **250 m** of val/test_unseen are dropped (1 km, the official gap, would cost 9% of train and half of HK/SG). Result: train 4.46M, val 172k (182 countries), test_unseen 172k (164 countries), test_official 210k unchanged, dropped 85k. **40 / 58 countries have no val / test_unseen** images: they're dominated by big contributors (TT, PK, KW, …). Report them as a known gap.
  - **Dev** = 1,000 val images with pixels on disk, per-country quotas following the official test mix (US 14% vs 11.4% in test; 102 countries). Needed more pixels: train image shards 00–02 are now on disk (150k images, 7.5 GB).
  - **Country table** (`scripts/make_country_table.py` → `data/derived/countries.parquet`): representative point = image medoid of train photos; counts per split; `rare` = <1000 train images (82 countries); `drive_side` from a fixed left-hand list. The dataset column is wrong for **8 left-hand countries**: GB, TZ, BN, VG, MO, FK, VI, CX. KY, TO, TV appear only in test.
  - **Metrics** (`ml/eval/metrics.py`, tests in `tests/`): top-1/top-5/macro top-1, median km, % within 25/200/750/2500 km, GeoGuessr score; `by_group` + `region_of` for per-region breakdowns (`ml/eval/continents.py`).
  - **Baselines** (`scripts/run_baselines.py`, EXPERIMENTS.md): test_official floor = 11.4% top-1 / 366 pts; contributor oracle = **68.3% / 2,883 pts** on test_official but floor-level on test_unseen; perfect-country ceiling = 3,247 (official) / 3,680 (unseen) pts.

**Rule from here on:** tune on val/dev only; report test_official and test_unseen side by side.

**Phase 1 ✅ done**
- 1a ✅ pipeline skeleton. `ml/clues.py` (`Clue` dataclass; probs over `countries()` = sorted train countries from `countries.parquet`, 222). `ml/extractors/base.py` (`Extractor`: `name`, `version`, `__call__(PIL image) -> list[Clue]`), `registry.py` (lazy imports), `prior.py` (sanity check). `ml/data/images.py` (`image_paths()` over `images/*/*/*.jpg`, `set_ids(name, limit, seed)`, `load_meta`). `scripts/run_extractors.py` caches to `data/runs/<set>[_<limit>]/<extractor>.jsonl`, resumable, keyed on extractor version. `ml/fusion/v0.py` `fuse(clues, weights by clue type, log_prior)` with EPS = 1e-6. `scripts/score.py --prior flat|train|none` → top-5 + top-country medoid → metrics + per-continent table. Prior extractor reproduces 0d `always_us` on dev exactly. Tests: `tests/test_pipeline.py`. The runner deletes cache lines from other extractor versions, so each cache file holds one version.
- 1b ✅ StreetCLIP zero-shot (`ml/extractors/streetclip.py`, v2). geolocal/StreetCLIP, **CC BY-NC 4.0** (fine for this non-commercial project; Phase 2 replaces it). Prompt "A Street View photo in {name}." (`ml/data/country_names.py` = pycountry + web-style overrides), logit scale 100, softmax over 222. Image embedding stored in `extra["emb"]` for offline prompt tests. 0.37 s/img on MPS. **Dev: 60.7% top-1, 84.8% top-5, 46.3% macro, median 824 km, 2,753 pts** (v1 plain prompts: 58.1% / 2,681). Fix: `PROMPT_NAMES = {"GE": "Georgia, the Caucasus"}`. Plain "Georgia" took 29 of 140 US dev photos (all 14 from the US state). Other templates were worse; US-state aliases only half-fixed it. Calibrated (40% → 39% right, 80% → 86%). Weak on Africa (32%). Main confusions are neighbours (AR→PY, RU→BY/FI/UA, US↔CA). A train prior gives +8 top-1 / −5 macro (decision in 1e). Not yet run on test sets (1f).
- 1c ✅ OWLv2 detector (`ml/extractors/owlv2.py`). google/owlv2-base-patch16-ensemble (Apache 2.0), 0.95 s/img on MPS. 10 queries (`QUERIES`); cache keeps boxes ≥ 0.05 after per-class NMS (IoU 0.5, ≤15 per class); boxes are `Clue(type="box", probs=None)`, which fusion skips. Box coordinates: OWLv2 pads to a square, so post-process with target size (max side, max side); checked visually. `THRESHOLDS` set by eye from `scripts/clue_sheets.py` contact sheets: bollard 0.30, utility_pole 0.20, license_plate 0.25, road_sign 0.30, street_name_sign 0.20, shop_sign 0.15, text 0.15, guardrail 0.30, car 0.30; `chevron` has none (it finds road markings). `TEXT_CLASSES` = road/street-name/shop sign + text → OCR in 1d. Dev coverage: poles 71%, any text-bearing 50%, road sign 34%, bollard 11%, plate 11%; Africa lowest everywhere. Median kept box ≈ 0.1–0.2% of the photo (~20–30 px; photos ~512 px tall), so most text is illegible. Mapillary blurs plates. Road-marking query idea for Phase 4/5.
- 1d ✅ text specialists (`ml/extractors/text.py` v2, `needs = ("owlv2",)`; the runner passes upstream cached clues). **EasyOCR** instead of PaddleOCR (PyTorch + MPS, no second framework on 8 GB). One CRAFT detector + 12 script recognizers (Tamil dropped: published weights don't match the model, an EasyOCR bug); a non-Latin script wins only if ≥50% of its letters are its own (all recognizers know English letters). Crops padded 10%, upscaled to ≥64 px; lines with confidence ≥0.3 and ≥3 letters kept. Overlay filter `OSD_RE` + bottom 15% → `overlay` clues. fastText **lid.176** (CC BY-SA 3.0, `data/models/`, auto-download) on the lowercased joined text (case matters: all-caps Turkmen read as Russian). `ml/data/languages.py`: CLDR via `babel`; official/de facto 1.0, regional 0.3 shared budget, other 0.05 × share; script variants merged. Clue = conf·p_lang + (1−conf)·uniform, one per photo. Phones: `phonenumbers`, no `.:/` in candidates; +CC → regions for that code, local → all regions where valid; 0.9/0.1 mix with uniform. **Dev: language clue fires on 2.1%, mean LLR −0.23 (StreetCLIP +3.96); weight-1 fusion 60.7% → 60.5% top-1.** Readable sign text on only 2.6% of photos (resolution); reads are brand names / misreads / short. Overlay text on 1.8% of photos; one Thai dashcam burns GPS coordinates into frames (a Phase 2 leak to mask). Ideas: script-only vote; Latin language ID only on longer text; full-res Mapillary crops.
- 1e ✅ fusion v0 settings (`scripts/tune_fusion.py`, cached dev clues only). Prior = **α · log(train share), α = 0.75** (`PRIOR_ALPHA` in `ml/fusion/v0.py`); `WEIGHTS` scene 1, text_language 0.25, phone_number 1. Only α / w_scene changes the ranking; w_scene alone is a temperature, and 1 has the best NLL. NLL flat between α 0.5 and 1; 0.75 is best on dev and near-best on dev reweighted to the train mix (the test_unseen proxy). New **expected-score pin** (`ml/fusion/pin.py`): candidates = 50 sampled train locations per country (`data/derived/pin_points.parquet`), S[c, j] = mean GeoGuessr score of pin j for country c's photos, pin = argmax P @ S; `scripts/score.py` defaults to `--prior tuned --pin expected`. **Dev: 68.8% top-1, 90.5% top-5, 42.7% macro, median 603 km, 2,938 pts** (StreetCLIP flat + country pin: 60.7% / 824 km / 2,753). Bootstrap 95%: prior +82 pts [+28, +137], pin +100 [+53, +148], text+phone +3 [−0.5, +9]. Prior costs macro (46.3% → 42.7%). Settings fit on 1,000 dev photos, coarse 30-cell grid; 1f checks them.
- 1f ✅ evaluation (`scripts/eval_phase1.py`; runs cached in `data/runs/test_unseen_1000/`, `test_official_1000/`; test image shard 00 on disk, 50k photos, country mix within 1.6% TV of the full test). 1,000 photos per set, seed 0, nothing re-tuned. **test_unseen: 75.7% top-1, 93.3% top-5, 49.9% macro, median 386 km, 3,363 pts** (StreetCLIP alone 65.7% / 3,178; paired +184 pts [+129, +241]; ceiling 3,665). **test_official: 58.2% / 84.1% / 35.1% / 1,116 km / 2,365 pts** (StreetCLIP alone 52.6% / 2,455; paired **−90 pts [−156, −24]**; contributor oracle 68.3% / 2,883; ceiling 3,265). Cause of the official drop: the official test is spatially even *within* countries (US west of −100°: 49% vs 32% in train; AK+HI 6.7% vs 0.4%) and has 6% rare-country photos; the prior and the expected-score pin both encode train's clustering (rare top-1 34% → 15% with the prior; flat/country pin is the best official setting at 2,457). Dev has the official *country* mix but val's *spatial* spread, so it predicts test_unseen, not test_official. Not re-tuned on test. Follow-ups: a spatially even dev set (resample val like the official test) and per-target fusion settings (Phase 6); Africa (32–47%) and rare countries are Phase 2 targets.
