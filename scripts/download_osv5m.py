"""Download a small OSV-5M slice for Phase 0 exploration.

What it fetches (into data/osv5m/):
  - train.csv, test.csv      full metadata for all ~5M images (no pixels)
  - images/train/<NN>/       one image shard per --train-shards entry (~2.5 GB, ~50k images each)
  - images/test/<NN>/        optional test shards (--test-shards)

Then it converts each CSV to Parquet without the long `thumb_original_url` column,
reading in chunks so the 2.9 GB train.csv fits in 8 GB of RAM.

Usage:
  python scripts/download_osv5m.py                       # metadata + train shard 00
  python scripts/download_osv5m.py --train-shards 00 01 --test-shards 04
"""

import argparse
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "osv5m/osv5m"
ROOT = Path(__file__).resolve().parents[1] / "data" / "osv5m"
DROP_COLS = ["thumb_original_url"]
# Text columns. IDs stay strings: they're 15-16 digit numbers that must match image filenames exactly.
STR_COLS = [
    "id", "country", "sequence", "cell", "region", "sub-region", "city",
    "unique_city", "unique_sub-region", "unique_region", "unique_country",
    "creator_username", "creator_id",
]


def fetch(filename: str) -> Path:
    """Download one file from the HF dataset repo (skips if already cached)."""
    return Path(hf_hub_download(repo_id=REPO, filename=filename, repo_type="dataset", local_dir=ROOT))


def fetch_shard(split: str, shard: str) -> None:
    out_dir = ROOT / "images" / split / shard
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] {split}/{shard} already extracted")
        return
    zip_path = fetch(f"images/{split}/{shard}.zip")
    print(f"[extract] {zip_path.name} -> {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir.parent)  # each zip already contains a top-level "<NN>/" folder
    zip_path.unlink()  # keep only the extracted images to save disk


def csv_to_parquet(name: str) -> None:
    pq_path = ROOT / f"{name}.parquet"
    if pq_path.exists():
        print(f"[skip] {pq_path.name} exists")
        return
    csv_path = fetch(f"{name}.csv")
    print(f"[convert] {csv_path.name} -> {pq_path.name}")
    # Stream chunk by chunk so we never hold all ~5M rows as Python objects at once.
    tmp_path = pq_path.with_suffix(".parquet.tmp")  # rename at the end so a crash never leaves a half file
    writer = None
    for chunk in pd.read_csv(csv_path, dtype={c: str for c in STR_COLS}, chunksize=500_000):
        chunk = chunk.drop(columns=DROP_COLS)
        if writer is None:
            # Fixed schema: text columns -> string, everything else -> float64 (NaN-safe).
            schema = pa.schema(
                [(c, pa.string() if c in STR_COLS else pa.float64()) for c in chunk.columns]
            )
            writer = pq.ParquetWriter(tmp_path, schema)
        writer.write_table(pa.Table.from_pandas(chunk, schema=schema, preserve_index=False))
    writer.close()
    tmp_path.rename(pq_path)
    csv_path.unlink()  # the Parquet copy replaces it (2.7 GB -> ~300 MB)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--train-shards", nargs="*", default=["00"])
    p.add_argument("--test-shards", nargs="*", default=[])
    args = p.parse_args()

    ROOT.mkdir(parents=True, exist_ok=True)
    for name in ["test", "train"]:
        csv_to_parquet(name)
    for s in args.train_shards:
        fetch_shard("train", s)
    for s in args.test_shards:
        fetch_shard("test", s)
    print("done:", ROOT)


if __name__ == "__main__":
    main()
