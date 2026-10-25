"""Phase 0d: build the four evaluation sets plus the dev subset.

Sets (written to data/splits/):
  train          fits model weights
  val            our tuning decisions (thresholds, fusion weights, which run to keep)
  test_unseen    final report on contributors the model has never seen
  test_official  OSV-5M's own test.parquet, unchanged (comparable to published numbers)
  dev            ~1,000 val images that have pixels on disk (downloaded train shards), sampled to
                 follow the official test's country mix; used for fast iteration in Phase 1

How train.parquet is cut into train / val / test_unseen:
  1. The unit is the contributor (creator_id): all of a contributor's images go to one set.
  2. Contributors with more than MAX_HOLDOUT_IMGS images always stay in train.
  3. Each contributor gets a "home" country (the one they photograph most). Per home
     country, eligible contributors are put in a fixed pseudo-random order (hash of
     seed + creator_id) and added to val until val holds VAL_FRAC of that country, then to
     test_unseen until it holds TEST_FRAC. A contributor is skipped if adding them would push
     that set above MAX_FRAC of the country (protects train in contributor-dominated countries).
  4. Buffer: train images within BUFFER_KM of any val/test_unseen image are dropped, so the
     same street corner shot by two different people can't sit on both sides. (The official
     test keeps ~1 km from train; matching that would cost 9% of train, mostly city-states.)
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from ml.data.drives import assign_drives, sequence_table
from ml.data.geo import EARTH_RADIUS_KM

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/splits"
SEED = 0
MAX_HOLDOUT_IMGS = 5000
VAL_FRAC, TEST_FRAC, MAX_FRAC = 0.03, 0.03, 0.06
BUFFER_KM = 0.25  # 1 km (the official gap) drops 9% of train and half of HK/SG; 250 m drops 1.7%
DEV_SIZE = 1000
COLS = ["id", "latitude", "longitude", "country", "sequence", "captured_at", "creator_id"]


def stable_hash(s: str) -> int:
    return int(hashlib.md5(f"{SEED}:{s}".encode()).hexdigest()[:12], 16)


def assign_contributors(tr: pd.DataFrame) -> pd.Series:
    """creator_id -> 'val' | 'test_unseen' (contributors not in the result stay in train)."""
    per = tr.groupby(["creator_id", "country"]).size().rename("n").reset_index()
    total = per.groupby("creator_id").n.sum()
    home = per.sort_values("n", ascending=False).drop_duplicates("creator_id").set_index("creator_id").country
    country_n = tr.country.value_counts()
    # how many images each contributor would move out of each country
    moves = per.set_index("creator_id")
    eligible = total[total <= MAX_HOLDOUT_IMGS].index
    order = pd.DataFrame({"home": home[eligible]})
    order["h"] = [stable_hash(c) for c in order.index]
    held = pd.Series(0, index=country_n.index, dtype=float)  # per set, reset below
    out = {}
    for split, frac in (("val", VAL_FRAC), ("test_unseen", TEST_FRAC)):
        held[:] = 0
        for country, grp in order.sort_values("h").groupby("home", sort=False):
            for cid in grp.index:
                if cid in out:
                    continue
                if held[country] >= frac * country_n[country]:
                    break
                m = moves.loc[[cid]]
                if (held[m.country] + m.n.values > MAX_FRAC * country_n[m.country]).any():
                    continue
                out[cid] = split
                held[m.country] += m.n.values
    return pd.Series(out, name="split")


def buffer_mask(train_pts: np.ndarray, held_pts: np.ndarray) -> np.ndarray:
    """True for train points within BUFFER_KM of any held-out point."""
    tree = BallTree(np.radians(held_pts), metric="haversine")
    d, _ = tree.query(np.radians(train_pts), k=1)
    return d[:, 0] * EARTH_RADIUS_KM < BUFFER_KM


def pick_dev(df: pd.DataFrame, test_mix: pd.Series, on_disk: set) -> pd.Series:
    """~DEV_SIZE val ids with images on disk, following the official test's country mix.

    Quota per country = test_share * N, capped at what's available; N is the largest value
    whose quotas sum to <= DEV_SIZE. Big countries get exactly the test mix; small ones get
    every image we have.
    """
    pool = df[(df.split == "val") & df.id.isin(on_disk)]
    avail = pool.country.value_counts().reindex(test_mix.index).fillna(0)
    quota = lambda n: np.minimum(np.floor(test_mix * n), avail)
    lo, hi = DEV_SIZE, 100 * DEV_SIZE
    while lo < hi:  # binary search for the largest feasible N
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if quota(mid).sum() <= DEV_SIZE else (lo, mid - 1)
    q = quota(lo).astype(int)
    picked = [g.sample(q[c], random_state=SEED).id for c, g in pool.groupby("country") if q.get(c, 0) > 0]
    return pd.concat(picked)


def main() -> None:
    tr = pd.read_parquet(ROOT / "data/osv5m/train.parquet", columns=COLS)
    te = pd.read_parquet(ROOT / "data/osv5m/test.parquet", columns=COLS)
    tr["creator_id"] = tr.creator_id.fillna("unknown")
    te["creator_id"] = te.creator_id.fillna("unknown")

    held = assign_contributors(tr)
    tr["split"] = tr.creator_id.map(held).fillna("train")
    is_held = tr.split != "train"
    near = buffer_mask(tr.loc[~is_held, ["latitude", "longitude"]].to_numpy(),
                       tr.loc[is_held, ["latitude", "longitude"]].to_numpy())
    tr.loc[tr.index[~is_held][near], "split"] = "dropped_buffer"
    te["split"] = "test_official"

    both = pd.concat([tr, te], ignore_index=True)
    both["drive"] = both.sequence.map(assign_drives(sequence_table(both)))

    on_disk = {p.stem for p in (ROOT / "data/osv5m/images/train").glob("*/*.jpg")}
    dev_ids = set(pick_dev(both, te.country.value_counts(normalize=True), on_disk))
    both["dev"] = both.id.isin(dev_ids)

    OUT.mkdir(parents=True, exist_ok=True)
    both[["id", "split", "dev", "drive", "creator_id", "country"]].to_parquet(OUT / "splits.parquet", index=False)
    for name in ("train", "val", "test_unseen", "test_official"):
        (OUT / f"{name}.txt").write_text("\n".join(both.id[both.split == name]) + "\n")
    (OUT / "dev.txt").write_text("\n".join(sorted(dev_ids)) + "\n")

    summary = {
        "seed": SEED, "params": dict(MAX_HOLDOUT_IMGS=MAX_HOLDOUT_IMGS, VAL_FRAC=VAL_FRAC, TEST_FRAC=TEST_FRAC,
                                     MAX_FRAC=MAX_FRAC, BUFFER_KM=BUFFER_KM, DEV_SIZE=DEV_SIZE),
        "images": both.split.value_counts().to_dict(), "dev": len(dev_ids),
        "contributors": both.groupby("split").creator_id.nunique().to_dict(),
        "countries": both.groupby("split").country.nunique().to_dict(),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
