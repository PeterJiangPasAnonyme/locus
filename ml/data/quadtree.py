"""Rebuild OSV-5M's adaptive quadtree geocells from image coordinates.

How it works: start with one box around all training images. While a box holds more
than `max_per_cell - 1` images (i.e. >= max_per_cell) and is shallower than `max_depth`, cut it at its midpoint
into 4 children. Leaves are numbered in depth-first order, which keeps nearby cells
close in ID. Empty children get no ID.
"""

from dataclasses import dataclass

import numpy as np

# Child visiting order: (lat_half, lon_half), 0 = lower half, 1 = upper half.
CHILD_ORDER = [(0, 0), (0, 1), (1, 0), (1, 1)]


@dataclass
class Cell:
    id: int
    depth: int
    lat0: float
    lat1: float
    lon0: float
    lon1: float
    n: int


def build_quadtree(lat, lon, max_per_cell, max_depth=10, child_order=CHILD_ORDER, query=None):
    """Return (labels, cells[, query_labels]).

    labels: leaf ID for every training point. cells: each leaf's box.
    query: optional (lat, lon) of extra points (e.g. test images). They follow the same
    splits but don't count toward them. They get -1 if they land in a box with no training data.
    """
    lat, lon = np.asarray(lat), np.asarray(lon)
    labels = np.full(len(lat), -1, dtype=np.int64)
    cells: list[Cell] = []
    qlat, qlon = (np.asarray(query[0]), np.asarray(query[1])) if query is not None else (np.empty(0), np.empty(0))
    qlabels = np.full(len(qlat), -1, dtype=np.int64)

    def split(idx, qidx, lat0, lat1, lon0, lon1, depth):
        if len(idx) == 0:
            return
        if len(idx) < max_per_cell or depth == max_depth:  # OSV-5M splits at >= N
            labels[idx] = qlabels[qidx] = len(cells)
            cells.append(Cell(len(cells), depth, lat0, lat1, lon0, lon1, len(idx)))
            return
        lat_mid, lon_mid = (lat0 + lat1) / 2, (lon0 + lon1) / 2
        up_lat, up_lon = lat[idx] >= lat_mid, lon[idx] >= lon_mid
        qup_lat, qup_lon = qlat[qidx] >= lat_mid, qlon[qidx] >= lon_mid
        for a, b in child_order:
            mask = (up_lat == bool(a)) & (up_lon == bool(b))
            qmask = (qup_lat == bool(a)) & (qup_lon == bool(b))
            split(idx[mask], qidx[qmask],
                  lat_mid if a else lat0, lat1 if a else lat_mid,
                  lon_mid if b else lon0, lon1 if b else lon_mid,
                  depth + 1)

    split(np.arange(len(lat)), np.arange(len(qlat)), lat.min(), lat.max(), lon.min(), lon.max(), 0)
    return (labels, cells, qlabels) if query is not None else (labels, cells)
