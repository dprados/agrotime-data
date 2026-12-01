"""Point series container shared by the forecast sources."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..grids import RegularGrid
from ..tiles import grid_index


@dataclass
class PointData:
    """Series for the N coverage points on a source's native time axis.

    times: int64 UNIX seconds (nt,). fields: name -> float32 (N, nt), NaN = missing.
    """
    name: str
    run: str
    times: np.ndarray
    fields: dict[str, np.ndarray]
    static: dict[str, np.ndarray] = field(default_factory=dict)


class Extractor:
    """Caches (row, col) indices of the coverage points for each source grid."""

    def __init__(self, lats: np.ndarray, lons: np.ndarray):
        self.lats = lats
        self.lons = lons
        self._cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def __call__(self, grid: RegularGrid, values: np.ndarray) -> np.ndarray:
        key = grid.signature
        if key not in self._cache:
            self._cache[key] = grid_index(grid, self.lats, self.lons)
        i, j = self._cache[key]
        out = np.full(len(self.lats), np.nan, dtype=np.float32)
        ok = i >= 0
        out[ok] = values[i[ok], j[ok]]
        return out


def stack(per_time: dict[int, dict[str, np.ndarray]], names, n: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    times = np.array(sorted(per_time), dtype=np.int64)
    out = {}
    for name in names:
        arr = np.full((n, len(times)), np.nan, dtype=np.float32)
        for k, t in enumerate(times):
            v = per_time[int(t)].get(name)
            if v is not None:
                arr[:, k] = v
        out[name] = arr
    return times, out
