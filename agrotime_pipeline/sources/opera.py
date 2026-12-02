"""EUMETNET OPERA radar composites (CC BY 4.0): hourly accumulation `ACRR` on the 2 km LAEA grid.

Files live in an S3 cache that keeps 30 days:
    {base}/YYYY/MM/DD/OPERA/COMP/OPERA@YYYYMMDDTHHMM@0@ACRR.tiff
The time in the name is the END of the 1 h window. A file is produced every 15 min with a moving
window, so the files at :00 give the hourly totals. We read the GeoTIFF (two float32 bands:
`ACRR` in mm and `quality1` in 0–1) with rasterio, already a pipeline dependency; it is identical
to the ODIM HDF5 (checked 2026-12-02: same values, same quality, `undetect` written as NaN and
`nodata` as −9 999 000) and avoids adding h5py.

Grid: 1900 × 2200 pixels of 2000 m, `+proj=laea +lat_0=55 +lon_0=10 +x_0=1950000 +y_0=-2100000
+ellps=WGS84`, upper-left corner at (x, y) = (0, 0); row = floor(−y / 2000), col = floor(x / 2000).
The forward projection is implemented here (Snyder 1987, ellipsoidal oblique LAEA) to avoid pyproj.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import numpy as np

from .. import config
from .base import IO_LOCK, log, session

NX, NY = 1900, 2200
PIXEL_M = 2000.0
NODATA = -9999000.0

# WGS84 and the composite's LAEA parameters.
_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_E = np.sqrt(_E2)
LAT0, LON0, X0, Y0 = 55.0, 10.0, 1950000.0, -2100000.0


def _q(sinphi):
    return (1 - _E2) * (sinphi / (1 - _E2 * sinphi ** 2)
                        - (1 / (2 * _E)) * np.log((1 - _E * sinphi) / (1 + _E * sinphi)))


_QP = _q(1.0)
_RQ = _A * np.sqrt(_QP / 2)
_S1 = np.sin(np.radians(LAT0))
_B1 = np.arcsin(_q(_S1) / _QP)
_D = _A * (np.cos(np.radians(LAT0)) / np.sqrt(1 - _E2 * _S1 ** 2)) / (_RQ * np.cos(_B1))


def laea_xy(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """WGS84 degrees -> composite LAEA metres (with false easting/northing)."""
    lat = np.radians(np.asarray(lat, dtype=float))
    dlon = np.radians(np.asarray(lon, dtype=float) - LON0)
    beta = np.arcsin(_q(np.sin(lat)) / _QP)
    b = _RQ * np.sqrt(2 / (1 + np.sin(_B1) * np.sin(beta) + np.cos(_B1) * np.cos(beta) * np.cos(dlon)))
    x = b * _D * np.cos(beta) * np.sin(dlon)
    y = (b / _D) * (np.cos(_B1) * np.sin(beta) - np.sin(_B1) * np.cos(beta) * np.cos(dlon))
    return x + X0, y + Y0


def pixel_of(lat, lon) -> tuple[np.ndarray, np.ndarray]:
    """(row, col) of the pixel containing each point; −1 when outside the composite."""
    x, y = laea_xy(lat, lon)
    col = np.floor(x / PIXEL_M).astype(int)
    row = np.floor(-y / PIXEL_M).astype(int)
    inside = (row >= 0) & (row < NY) & (col >= 0) & (col < NX)
    return np.where(inside, row, -1), np.where(inside, col, -1)


# ------------------------------------------------------------------ bucket access
def key(end: dt.datetime, product: str = "ACRR", ext: str = "tiff") -> str:
    return f"{end:%Y/%m/%d}/OPERA/COMP/OPERA@{end:%Y%m%dT%H%M}@0@{product}.{ext}"


_KEY_RE = re.compile(r"<Key>([^<]+)</Key>")
_TOKEN_RE = re.compile(r"<NextContinuationToken>([^<]+)</NextContinuationToken>")


def list_keys(base: str, prefix: str) -> set[str]:
    """All keys under `prefix` (anonymous S3 ListObjectsV2, paginated)."""
    keys: set[str] = set()
    token = None
    for _ in range(20):
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = session().get(base, params=params, timeout=30)
        r.raise_for_status()
        keys.update(_KEY_RE.findall(r.text))
        m = _TOKEN_RE.search(r.text)
        if not m or "<IsTruncated>true</IsTruncated>" not in r.text:
            break
        token = m.group(1)
    return keys


def available_hours(hour_ends: list[int], bases: list[str] | None = None) -> dict[int, str]:
    """{hour_end_unix: url} for the hourly ACRR files that exist, first base wins (primary → backup)."""
    bases = bases or config.OPERA_BASES
    days = sorted({dt.datetime.fromtimestamp(t, dt.timezone.utc).date() for t in hour_ends})
    out: dict[int, str] = {}
    for base in bases:
        missing = [t for t in hour_ends if t not in out]
        if not missing:
            break
        for day in days:
            try:
                keys = list_keys(base, f"{day:%Y/%m/%d}/OPERA/COMP/OPERA@{day:%Y%m%d}T")
            except Exception as e:  # noqa: BLE001 — a dead mirror is just skipped
                log.warning("opera: listing %s %s failed: %s", base, day, e)
                continue
            for t in missing:
                end = dt.datetime.fromtimestamp(t, dt.timezone.utc)
                if end.date() == day and key(end) in keys:
                    out[t] = f"{base}/{key(end)}"
    return out


@dataclass
class Window:
    """Pixel window read from each composite: rows r0:r1, cols c0:c1 (clipped to the grid)."""
    r0: int
    r1: int
    c0: int
    c1: int


def decode(raw: bytes, win: Window, min_quality: float = config.OPERA_MIN_QUALITY) -> np.ndarray:
    """GeoTIFF bytes -> float32 mm for `win`: NaN = no coverage or quality < `min_quality`, 0 = dry."""
    from rasterio.io import MemoryFile
    from rasterio.windows import Window as RWindow

    w = RWindow(win.c0, win.r0, win.c1 - win.c0, win.r1 - win.r0)
    with IO_LOCK, MemoryFile(raw) as mf, mf.open() as ds:
        if (ds.width, ds.height) != (NX, NY) or ds.count < 2:
            raise ValueError(f"unexpected OPERA grid {ds.width}x{ds.height}x{ds.count}")
        acrr = ds.read(1, window=w).astype(np.float32)
        qual = ds.read(2, window=w).astype(np.float32)
    nodata = (acrr <= NODATA + 1) | (acrr < -1)
    out = np.where(np.isnan(acrr), np.float32(0.0), acrr)      # NaN in the TIFF = `undetect` = dry
    out[nodata | ~(qual >= min_quality)] = np.nan
    return out
