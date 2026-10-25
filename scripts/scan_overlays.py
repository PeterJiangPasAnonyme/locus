"""Find per-creator static overlays (watermarks, car hoods, dashboards) without any ML.

Idea: a camera mounted in one car shows the same hood / burned-in banner in every frame,
while the scene changes. For each creator, stack up to K of their images (resized to a
small common size) and compute each pixel's standard deviation across the stack.

Raw std isn't enough: road asphalt is also low-variance everywhere. So each creator's std
map is divided by the *typical* std at that pixel (median over all creators). A pixel is
"static" if its ratio < STATIC_RATIO, i.e. far more constant than that spot usually is.
Second signal: in the creator's *average photo*, scenery blurs away but anything fixed to
the camera (text, logo, hood edge, A-pillar) stays sharp. A pixel is "sharp" if the
average photo's edge strength there is > SHARP_RATIO x the typical edge strength.
An overlay pixel is static OR sharp. Where they sit says what they probably are:
top band = banner/OSD text, bottom band = hood/dashboard/timestamp.

Scanning unit = (creator, country), not creator: some accounts (e.g. "roadroid", a
road-survey app) upload for many organisations, and a banner may only appear in one country.

Output (data/derived/): overlay_scan.parquet (one row per creator×country) + overlay_maps.npz
(std and mean image per group).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data/osv5m/images/train/00"
OUT = ROOT / "data/derived"
W, H = 256, 144           # common small size (16:9); aspect distortion is fine for this test
K = 60                    # images per creator
MIN_IMGS = 20             # creators with fewer images in the shard are skipped
STATIC_RATIO = 0.4        # creator std / typical std below which a pixel counts as static
SHARP_RATIO = 4.0         # average-photo edge strength / typical edge strength above which a pixel is "sharp"
MIN_EDGE = 6.0            # ...and at least this strong (0-255 per pixel), so flat regions don't trigger
TOP, BOTTOM = 0.15, 0.30  # band heights as a fraction of the image


def edge_strength(img: np.ndarray) -> np.ndarray:
    """Gradient magnitude of a grayscale version of an (H, W, 3) image."""
    g = img.mean(axis=-1)
    gy, gx = np.gradient(g)
    return np.hypot(gx, gy)


def main() -> None:
    meta = pd.read_parquet(ROOT / "data/osv5m/train.parquet", columns=["id", "creator_id", "country"])
    shard = meta[meta.id.isin({p.stem for p in IMG_DIR.glob("*.jpg")})]
    shard = shard.assign(group=shard.creator_id + "|" + shard.country)
    counts = shard.group.value_counts()
    groups = counts[counts >= MIN_IMGS].index

    stds, means, info = {}, {}, {}
    rng = np.random.default_rng(0)
    for cid in tqdm(groups, desc="creator×country groups"):
        sub = shard[shard.group == cid]
        ids = rng.choice(sub.id.to_numpy(), size=min(K, len(sub)), replace=False)
        stack = np.stack([
            np.asarray(Image.open(IMG_DIR / f"{i}.jpg").convert("RGB").resize((W, H)), dtype=np.float32)
            for i in ids
        ])
        stds[cid] = stack.std(axis=0).mean(axis=-1)   # (H, W): variation across images, averaged over RGB
        means[cid] = stack.mean(axis=0)               # (H, W, 3): the "average photo"
        info[cid] = (len(ids), sub.creator_id.iloc[0], sub.country.iloc[0])

    typical = np.median(np.stack(list(stds.values())), axis=0)
    edges = {c: edge_strength(m) for c, m in means.items()}
    typical_edge = np.median(np.stack(list(edges.values())), axis=0)
    top_rows, bot_rows = int(H * TOP), int(H * (1 - BOTTOM))
    rows = []
    for cid, std in stds.items():
        static = std / typical < STATIC_RATIO
        sharp = (edges[cid] > SHARP_RATIO * typical_edge) & (edges[cid] > MIN_EDGE)
        overlay = static | sharp
        rows.append({
            "group": cid, "creator_id": info[cid][1], "country": info[cid][2], "n_scanned": info[cid][0],
            "static_frac": static.mean(), "sharp_frac": sharp.mean(), "overlay_frac": overlay.mean(),
            "overlay_top": overlay[:top_rows].mean(),
            "overlay_middle": overlay[top_rows:bot_rows].mean(),
            "overlay_bottom": overlay[bot_rows:].mean(),
        })

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(OUT / "overlay_scan.parquet", index=False)
    np.savez_compressed(
        OUT / "overlay_maps.npz", typical=typical, typical_edge=typical_edge,
        **{f"std_{c}": v.astype(np.float16) for c, v in stds.items()},
        **{f"mean_{c}": v.astype(np.uint8) for c, v in means.items()},
    )
    print("wrote", OUT / "overlay_scan.parquet", len(rows), "creator×country groups")


if __name__ == "__main__":
    main()
