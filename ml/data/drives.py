"""Group Mapillary sequences into "drives".

Mapillary's upload tools cut one continuous drive into several sequences (on time/distance
gaps or file-size limits). A drive is our best guess at one continuous trip by one contributor.

Algorithm:
  1. Per sequence: contributor, first/last capture time and the GPS of the first/last frame.
  2. Sort sequences by (contributor, start time).
  3. A sequence continues the previous drive if it is the same contributor, starts no more
     than MAX_GAP_S after the previous sequence ended (a small overlap down to -MAX_OVERLAP_S
     is allowed: two cameras on one car), and its first frame is within MAX_JUMP_KM of the
     previous sequence's last frame.
  4. drive_id = running count of "starts a new drive" flags.
"""

import numpy as np
import pandas as pd

from ml.data.geo import haversine_km

MAX_GAP_S = 300      # 5 minutes
MAX_OVERLAP_S = 300  # sequences may overlap in time by up to 5 minutes
MAX_JUMP_KM = 2.0


def sequence_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per sequence with creator, start/end time (s) and start/end position."""
    d = df[["sequence", "creator_id", "captured_at", "latitude", "longitude"]].sort_values(
        ["sequence", "captured_at"], kind="stable")
    g = d.groupby("sequence", sort=False)
    first, last = g.head(1).set_index("sequence"), g.tail(1).set_index("sequence")
    return pd.DataFrame({
        "creator_id": first.creator_id,
        "t0": first.captured_at / 1000, "t1": last.captured_at / 1000,
        "lat0": first.latitude, "lon0": first.longitude,
        "lat1": last.latitude, "lon1": last.longitude,
        "n": g.size(),
    })


def assign_drives(seqs: pd.DataFrame) -> pd.Series:
    """Map sequence -> integer drive id, given the output of sequence_table."""
    s = seqs.sort_values(["creator_id", "t0"], kind="stable")
    same_creator = s.creator_id.eq(s.creator_id.shift())
    gap = s.t0 - s.t1.shift()
    jump = haversine_km(s.lat1.shift(), s.lon1.shift(), s.lat0, s.lon0)
    continues = same_creator & gap.between(-MAX_OVERLAP_S, MAX_GAP_S) & (jump <= MAX_JUMP_KM)
    return (~continues).cumsum().rename("drive") - 1
