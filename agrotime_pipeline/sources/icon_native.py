"""DWD ICON-EU on its native grid, resampled to the regular 0.0625° grid the rest of the pipeline expects.

Since 2026 DWD publishes ICON-EU only on the native icosahedral (triangular) grid under
/weather/nwp/v1/m/icon-eu/p/<VAR>/r/<run>/s/PT<step>H00M.grib2; the regular-lat-lon files are gone.
The cell centres come as two fields (CLAT, CLON, degrees). Every cell of the regular grid takes the value of the nearest
native cell (nearest neighbour on the sphere; both grids are ~6.5-7 km, so no detail is lost). Points more than
`MAX_KM` from any native cell (corners outside the domain) stay NaN.
"""
from __future__ import annotations

import datetime as dt
import threading

import numpy as np

from .. import config
from ..grids import RegularGrid
from .base import IO_LOCK, GribField, http_get

STEP_DEG = 0.0625
MAX_KM = 12.0
EARTH_KM = 6371.0

_lock = threading.Lock()
_index_cache: dict[str, np.ndarray] = {}


def regular_grid() -> RegularGrid:
    a, b, c, d = config.ICON_EU_DOMAIN
    return RegularGrid(a, STEP_DEG, int(round((b - a) / STEP_DEG)) + 1, c, STEP_DEG, int(round((d - c) / STEP_DEG)) + 1)


def _flat(message: bytes) -> tuple[str, str, int, np.ndarray]:
    """(shortName, uuidOfHGrid, valid time in UNIX seconds, values) of a native-grid GRIB2 message."""
    import eccodes

    with IO_LOCK:
        h = eccodes.codes_new_from_message(message)
        try:
            vals = eccodes.codes_get_values(h).astype(np.float32)
            if eccodes.codes_get(h, "bitmapPresent"):
                vals[vals == eccodes.codes_get(h, "missingValue")] = np.nan
            vdate, vtime = eccodes.codes_get(h, "validityDate"), eccodes.codes_get(h, "validityTime")
            valid = dt.datetime(vdate // 10000, vdate // 100 % 100, vdate % 100, vtime // 100, vtime % 100,
                                tzinfo=dt.timezone.utc)
            return (eccodes.codes_get(h, "shortName"), eccodes.codes_get(h, "uuidOfHGrid"),
                    int(valid.timestamp()), vals)
        finally:
            eccodes.codes_release(h)


def _field_url(var: str, run: dt.datetime, step: int = 0) -> str:
    return f"{config.ICON_EU_BASE}/{var}/r/{run:%Y-%m-%dT%H}:00/s/PT{step:03d}H00M.grib2"


def build_index(clat: np.ndarray, clon: np.ndarray) -> np.ndarray:
    """Nearest native cell for every cell of the regular grid (row-major); -1 beyond MAX_KM."""
    from scipy.spatial import cKDTree

    def xyz(lat, lon):
        la, lo = np.radians(lat.astype(np.float64)), np.radians(lon.astype(np.float64))
        return np.column_stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)))

    grid = regular_grid()
    lats, lons = np.meshgrid(grid.lats(), grid.lons(), indexing="ij")
    dist, idx = cKDTree(xyz(clat, clon)).query(xyz(lats.ravel(), lons.ravel()), workers=-1)
    idx = idx.astype(np.int64)
    idx[dist * EARTH_KM > MAX_KM] = -1
    return idx


def load_index(run: dt.datetime) -> np.ndarray:
    """Index for the native grid of `run` (cell centres from the CLAT/CLON fields), cached per grid."""
    clat = _flat(http_get(_field_url("CLAT", run)))
    clon = _flat(http_get(_field_url("CLON", run)))
    with _lock:
        if clat[1] not in _index_cache:
            _index_cache[clat[1]] = build_index(clat[3], clon[3])
        return _index_cache[clat[1]]


def decode(message: bytes, index: np.ndarray) -> GribField:
    """Decode a native-grid message and resample it onto the regular grid (GribField like the old regular files)."""
    short, _, valid, vals = _flat(message)
    out = np.full(index.shape, np.nan, dtype=np.float32)
    ok = index >= 0
    out[ok] = vals[index[ok]]
    grid = regular_grid()
    return GribField(short, 0, -1, valid, grid, out.reshape(grid.nlat, grid.nlon))
