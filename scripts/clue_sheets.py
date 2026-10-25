"""Contact sheets of detector boxes, for choosing per-class score thresholds by eye.

    python -m scripts.clue_sheets --set dev --source owlv2
    python -m scripts.clue_sheets --set dev --examples 4    # also draw kept boxes on 4 photos

For each clue class: one image with a row per score band (e.g. 0.05-0.10, 0.10-0.15, ...), each
row showing random crops from that band with their score. Where the crops stop being the
object is where the threshold goes. Output: data/derived/clue_sheets/<set>/<class>.jpg
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ml.data.images import image_paths
from scripts.run_extractors import cache_path

ROOT = Path(__file__).resolve().parents[1]
BANDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 1.01]
PER_ROW, CELL, PAD = 8, 150, 0.15  # crops per band, cell size in px, context margin around a box


def crop(img: Image.Image, box, pad=PAD) -> Image.Image:
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad + 4, (y1 - y0) * pad + 4
    c = img.crop((max(0, x0 - dx), max(0, y0 - dy), min(img.width, x1 + dx), min(img.height, y1 + dy)))
    scale = min(CELL / c.width, (CELL - 14) / c.height)  # fit the cell, upscaling small boxes
    return c.resize((max(1, int(c.width * scale)), max(1, int(c.height * scale))))


def draw_examples(rows, n: int, out: Path) -> None:
    """Draw boxes that pass their class threshold on the n photos with the most distinct classes."""
    from ml.clues import Clue
    from ml.extractors.owlv2 import kept
    scored = sorted(rows, key=lambda r: -len({c.raw for c in kept([Clue.from_json(x) for x in r["clues"]])}))
    for r in scored[:n]:
        img = Image.open(image_paths()[r["id"]]).convert("RGB")
        draw = ImageDraw.Draw(img)
        for c in kept([Clue.from_json(x) for x in r["clues"]]):
            if c.raw == "car":
                continue
            draw.rectangle(c.box, outline="yellow", width=2)
            draw.text((c.box[0] + 2, c.box[1] + 1), f"{c.raw} {c.score:.2f}", fill="yellow")
        img.save(out / f"example_{r['id']}.jpg", quality=90)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="dev")
    p.add_argument("--source", default="owlv2")
    p.add_argument("--examples", type=int, default=0)
    args = p.parse_args()

    rows = [json.loads(l) for l in cache_path(args.set, args.source).read_text().splitlines()]
    boxes = []  # (class, score, id, box)
    for r in rows:
        boxes += [(c["raw"], c["score"], r["id"], c["box"]) for c in r["clues"] if c["type"] == "box"]
    out = ROOT / "data/derived/clue_sheets" / args.set
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = image_paths()

    for cls in sorted({b[0] for b in boxes}):
        mine = [b for b in boxes if b[0] == cls]
        sheet = Image.new("RGB", (70 + PER_ROW * CELL, (len(BANDS) - 1) * CELL), "white")
        draw = ImageDraw.Draw(sheet)
        for row, (lo, hi) in enumerate(zip(BANDS, BANDS[1:])):
            band = [b for b in mine if lo <= b[1] < hi]
            draw.text((4, row * CELL + CELL // 2 - 14), f"{lo:.2f}-\n{min(hi, 1):.2f}\nn={len(band)}", fill="black")
            pick = rng.choice(len(band), size=min(PER_ROW, len(band)), replace=False) if band else []
            for col, j in enumerate(pick):
                _, s, i, box = band[j]
                c = crop(Image.open(paths[i]).convert("RGB"), box)
                x, y = 70 + col * CELL, row * CELL
                sheet.paste(c, (x + (CELL - c.width) // 2, y))
                draw.text((x + 4, y + CELL - 13), f"{s:.2f}", fill="black")
        sheet.save(out / f"{cls}.jpg", quality=88)
        print(cls, len(mine), "boxes")
    if args.examples:
        draw_examples(rows, args.examples, out)


if __name__ == "__main__":
    main()
