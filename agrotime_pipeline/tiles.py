"""Points, tiles and regions of the data contract (docs/data-schema.md §1).

A point is a node of the 0.1° grid; a tile is a 0.5° × 0.5° square holding 5 × 5 points.
All coordinates are kept as integer tenths of a degree to avoid float drift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

# (name, lat_min, lat_max, lon_min, lon_max) — degrees. Tiles whose SW corner falls inside
# [min, max) are candidates; land filtering happens with the ECMWF land-sea mask.
REGIONS = [
    ("iberia", 35.5, 44.0, -10.0, 4.5),
    ("canarias", 27.5, 29.5, -18.5, -13.0),
    ("madeira", 32.5, 33.5, -17.5, -16.0),
    ("azores", 36.5, 40.0, -31.5, -24.5),
    ("italia", 35.5, 47.5, 6.5, 19.0),
]
TILE_TENTHS = 5          # 0.5°
POINTS_PER_SIDE = 5
LAND_THRESHOLD = 0.3


def _fmt(tenths: int) -> str:
    """Integer tenths -> '42.5', '-2.5', '0.0' (never '-0.0')."""
    s = f"{abs(tenths) // 10}.{abs(tenths) % 10}"
    return ("-" + s) if tenths < 0 else s


def round_tenths(x: float) -> int:
    """Nearest tenth, half away from zero (matches Swift .toNearestOrAwayFromZero)."""
    return int(Decimal(repr(x)).scaleb(1).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def point_id(lat_t: int, lon_t: int) -> str:
    return f"{_fmt(lat_t)}_{_fmt(lon_t)}"


def point_for(lat: float, lon: float) -> str:
    """Id of the point nearest to a parcel."""
    return point_id(round_tenths(lat), round_tenths(lon))


@dataclass(frozen=True, order=True)
class Tile:
    lat0_t: int   # SW corner, tenths of a degree, multiple of 5
    lon0_t: int

    @property
    def id(self) -> str:
        return point_id(self.lat0_t, self.lon0_t)

    @classmethod
    def containing_tenths(cls, lat_t: int, lon_t: int) -> "Tile":
        return cls(math.floor(lat_t / TILE_TENTHS) * TILE_TENTHS, math.floor(lon_t / TILE_TENTHS) * TILE_TENTHS)

    @classmethod
    def from_id(cls, tid: str) -> "Tile":
        a, b = tid.split("_")
        return cls(round_tenths(float(a)), round_tenths(float(b)))

    def points(self) -> list[tuple[int, int]]:
        """(lat_t, lon_t) in contract order k = i*5 + j (south→north rows, west→east columns)."""
        return [(self.lat0_t + i, self.lon0_t + j) for i in range(POINTS_PER_SIDE) for j in range(POINTS_PER_SIDE)]

    def point_ids(self) -> list[str]:
        return [point_id(a, b) for a, b in self.points()]

    def lats(self) -> np.ndarray:
        return np.array([p[0] for p in self.points()], dtype=float) / 10.0

    def lons(self) -> np.ndarray:
        return np.array([p[1] for p in self.points()], dtype=float) / 10.0


def candidate_tiles() -> list[Tile]:
    out = set()
    for _, la0, la1, lo0, lo1 in REGIONS:
        for lat_t in range(round_tenths(la0), round_tenths(la1), TILE_TENTHS):
            for lon_t in range(round_tenths(lo0), round_tenths(lo1), TILE_TENTHS):
                out.add(Tile(lat_t, lon_t))
    return sorted(out)


def land_tiles(lsm_lookup) -> list[Tile]:
    """Keep tiles with at least one point whose land fraction ≥ LAND_THRESHOLD.

    `lsm_lookup(lats, lons) -> land fraction array` (nearest grid value).
    """
    keep = []
    for t in candidate_tiles():
        if np.nanmax(lsm_lookup(t.lats(), t.lons())) >= LAND_THRESHOLD:
            keep.append(t)
    return keep


def grid_index(grid, lats: np.ndarray, lons: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest (row, col) of a RegularGrid for arrays of coordinates (clipped to the grid)."""
    fi = (lats - grid.lat0) / grid.dlat
    dl = lons - grid.lon0
    # Grids may give lon0 in 0–360 (AROME: 348) or -180–180: normalise the offset.
    dl = dl % 360.0 if grid.global_lon else (dl + 180.0) % 360.0 - 180.0
    fj = dl / grid.dlon
    i = np.clip(np.rint(fi).astype(int), 0, grid.nlat - 1)
    j = np.rint(fj).astype(int)
    j = j % grid.nlon if grid.global_lon else np.clip(j, 0, grid.nlon - 1)
    inside = (np.abs(fi - np.rint(fi)) <= 0.5 + 1e-6) & (fi >= -0.5) & (fi <= grid.nlat - 0.5)
    if not grid.global_lon:
        inside &= (fj >= -0.5) & (fj <= grid.nlon - 0.5)
    return np.where(inside, i, -1), np.where(inside, j, -1)
