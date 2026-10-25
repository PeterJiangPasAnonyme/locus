"""Phase 0d: one row per country, used by evaluation and later phases.

Columns:
  n_train / train_share / test_share   image counts in our train split and the official test mix
  rare                                 fewer than RARE_N train images (report these separately)
  lat, lon                             representative point = image medoid: the train photo with
                                       the smallest mean distance to the country's other photos.
                                       Phase 1 predicts countries; this turns "France" into a
                                       coordinate so km-based metrics work. A medoid sits on a real
                                       road and can't land on the wrong side of the 180° line.
  drive_side                           'left'/'right' from a fixed list, replacing the dataset
                                       column (which codes GB as right-hand).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ml.data.geo import haversine_km

ROOT = Path(__file__).resolve().parents[1]
RARE_N = 1000
MEDOID_SAMPLE = 2000
LEFT_HAND = set("""AG AI AU BB BD BM BN BS BT BW CC CK CX CY DM FJ FK GB GD GG GY HK ID IE IM IN JE JM
JP KE KI KN KY LC LK LS MO MS MT MU MV MW MY MZ NA NF NP NR NU NZ PG PK PN SB SC SG SH SR SZ TC
TH TK TL TO TT TV TZ UG VC VG VI WS ZA ZM ZW""".split())


def medoid(lat: np.ndarray, lon: np.ndarray, rng) -> tuple[float, float]:
    if len(lat) > MEDOID_SAMPLE:
        i = rng.choice(len(lat), MEDOID_SAMPLE, replace=False)
        lat, lon = lat[i], lon[i]
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    j = d.mean(axis=1).argmin()
    return float(lat[j]), float(lon[j])


def main() -> None:
    splits = pd.read_parquet(ROOT / "data/splits/splits.parquet", columns=["id", "split"])
    tr = pd.read_parquet(ROOT / "data/osv5m/train.parquet", columns=["id", "country", "latitude", "longitude", "drive_side"])
    te = pd.read_parquet(ROOT / "data/osv5m/test.parquet", columns=["country"])
    tr = tr.merge(splits, on="id")
    train = tr[tr.split == "train"]

    rng = np.random.default_rng(0)
    rows = []
    for c, g in train.groupby("country"):
        lat, lon = medoid(g.latitude.to_numpy(), g.longitude.to_numpy(), rng)
        rows.append({"country": c, "n_train": len(g), "lat": lat, "lon": lon,
                     "drive_side": "left" if c in LEFT_HAND else "right",
                     "dataset_drive_side": "left" if g.drive_side.mean() > 0.5 else "right"})
    t = pd.DataFrame(rows).set_index("country")
    t["train_share"] = t.n_train / t.n_train.sum()
    t["test_share"] = te.country.value_counts(normalize=True).reindex(t.index).fillna(0)
    t["rare"] = t.n_train < RARE_N
    for s in ("val", "test_unseen"):
        t[f"n_{s}"] = tr[tr.split == s].country.value_counts().reindex(t.index).fillna(0).astype(int)
    out = ROOT / "data/derived/countries.parquet"
    t.reset_index().to_parquet(out, index=False)

    bad = t[t.drive_side != t.dataset_drive_side]
    print(f"wrote {out}: {len(t)} countries, {t.rare.sum()} rare")
    print("drive_side disagreements (ours vs dataset):", bad[["drive_side", "dataset_drive_side", "n_train"]].to_dict("index"))
    print("test countries missing from train:", sorted(set(te.country) - set(t.index)))


if __name__ == "__main__":
    main()
