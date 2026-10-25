"""Run specialists over an image set and cache their Clues on disk.

    python -m scripts.run_extractors --set dev --extractors prior
    python -m scripts.run_extractors --set test_unseen --limit 1000 --extractors streetclip

Output: data/runs/<set>/<extractor>.jsonl, one line per image:
    {"id": ..., "version": ..., "seconds": ..., "clues": [Clue, ...]}
The models are slow and fusion/scoring are fast, so every model runs once per image and
scoring re-reads the cache. The file is appended to as it goes: if the run is stopped, rerunning
skips images already done (with the same extractor version).
"""

import argparse
import json
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from ml.clues import Clue
from ml.data.images import image_paths, set_ids
from ml.extractors.registry import get_extractor

ROOT = Path(__file__).resolve().parents[1]


def cache_path(set_name: str, extractor: str) -> Path:
    return ROOT / "data/runs" / set_name / f"{extractor}.jsonl"


def done_ids(path: Path, version: str) -> set[str]:
    """Ids already cached with this version. Lines from other versions are deleted, so the
    cache file only ever holds one version (the scorer can then read it without checking)."""
    if not path.exists():
        return set()
    lines = path.read_text().splitlines()
    keep = [l for l in lines if json.loads(l)["version"] == version]
    if len(keep) < len(lines):
        print(f"[cache] dropping {len(lines) - len(keep)} lines from other versions of {path.name}")
        path.write_text("".join(l + "\n" for l in keep))
    return {json.loads(l)["id"] for l in keep}


def load_upstream(set_name: str, names: tuple[str, ...]) -> dict[str, list[Clue]]:
    """id -> clues from the extractors this one needs (they must have been run on the set first)."""
    out: dict[str, list[Clue]] = {}
    for n in names:
        path = cache_path(set_name, n)
        if not path.exists():
            raise SystemExit(f"run '{n}' on {set_name} first: this extractor needs its output")
        for r in map(json.loads, path.read_text().splitlines()):
            out.setdefault(r["id"], []).extend(Clue.from_json(c) for c in r["clues"])
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="dev")
    p.add_argument("--limit", type=int, default=None, help="sample this many on-disk images (not for dev)")
    p.add_argument("--extractors", nargs="+", required=True)
    args = p.parse_args()

    set_name = args.set if args.limit is None else f"{args.set}_{args.limit}"
    ids = set_ids(args.set, args.limit)
    paths = image_paths()
    print(f"{set_name}: {len(ids)} images on disk")

    for name in args.extractors:
        ex = get_extractor(name)
        out = cache_path(set_name, name)
        out.parent.mkdir(parents=True, exist_ok=True)
        upstream = load_upstream(set_name, ex.needs)
        todo = [i for i in ids if i not in done_ids(out, ex.version)]
        with out.open("a") as f:
            for i in tqdm(todo, desc=name):
                t = time.perf_counter()
                clues = ex(Image.open(paths[i]).convert("RGB"), upstream.get(i, []))
                rec = {"id": i, "version": ex.version, "seconds": round(time.perf_counter() - t, 3),
                       "clues": [c.to_json() for c in clues]}
                f.write(json.dumps(rec) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
