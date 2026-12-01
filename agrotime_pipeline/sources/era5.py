"""ERA5 / ERA5T hourly reanalysis from Google's public ARCO-ERA5 store (no account needed).

Store: ``gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`` served over plain HTTPS.
Zarr v2, consolidated (``.zmetadata``). Each array chunk is **one hour × the whole globe**
(721 × 1440 float32, latitude 90 → −90, longitude 0 → 359.75), blosc/lz4 with byte shuffle,
≈ 1.9–2.2 MB compressed. Time index = hours since 1900-01-01T00Z. Accumulated fields
(``total_precipitation`` in m, ``surface_solar_radiation_downwards`` in J/m²) hold the
accumulation over the hour *ending* at the time stamp.

Root attributes: ``valid_time_stop`` (last day of final ERA5) and ``valid_time_stop_era5t``
(last day of provisional ERA5T, ~6–8 days behind real time).

**Partial reads.** A blosc chunk is split into independently compressed blocks of 512 KiB
(≈ 91 latitude rows). Our coverage (27.5–48° N) only needs latitude rows 168–251, which live in
2 of the 8 blocks. We therefore fetch the 16-byte header + block-offset table with one Range
request, then only the blocks covering our rows with a second Range request, and let
``blosc_getitem`` (``numcodecs.Blosc.decode_partial``) decompress just those rows. That is
~0.45 MB instead of ~2 MB per chunk. Any surprise in the format falls back to a full download.

Values for each 0.1° point are bilinear interpolations of the four surrounding 0.25° nodes
(weights renormalised if a node is NaN, e.g. soil moisture over sea).

Licence: Copernicus Climate Change Service (C3S) ERA5, CC BY 4.0. Attribution:
"Copernicus/ERA5 (CC BY 4.0)".
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np

from .base import http_get

log = logging.getLogger("agrotime")

BASE_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
EPOCH = dt.datetime(1900, 1, 1, tzinfo=dt.timezone.utc)
NLAT, NLON = 721, 1440
RES = 0.25
ROW_BYTES = NLON * 4

# Our short name -> ARCO variable.
VARIABLES = {
    "t2m": "2m_temperature",                       # K
    "d2m": "2m_dewpoint_temperature",              # K
    "tp": "total_precipitation",                   # m (hour ending at t)
    "u10": "10m_u_component_of_wind",              # m/s
    "v10": "10m_v_component_of_wind",              # m/s
    "ssrd": "surface_solar_radiation_downwards",   # J/m² (hour ending at t)
    "skt": "skin_temperature",                     # K
    "swvl1": "volumetric_soil_water_layer_1",      # m³/m³ (0–7 cm)
}


def hour_index(t: dt.datetime | int) -> int:
    """Zarr time index of a UTC datetime or UNIX seconds."""
    if isinstance(t, (int, np.integer)):
        t = dt.datetime.fromtimestamp(int(t), dt.timezone.utc)
    return int((t - EPOCH).total_seconds() // 3600)


def index_unix(i: int) -> int:
    return int((EPOCH + dt.timedelta(hours=int(i))).timestamp())


# ------------------------------------------------------------------ bilinear
@dataclass(frozen=True)
class Bilinear:
    """Bilinear weights of N points on the global ERA5 grid, relative to a row window."""
    row0: int                 # first latitude row needed
    nrows: int
    rows: np.ndarray          # (N, 2) row indices relative to row0 (north, south)
    cols: np.ndarray          # (N, 2) absolute column indices (west, east), wrapped
    w: np.ndarray             # (N, 4) weights for (r0c0, r0c1, r1c0, r1c1)

    @classmethod
    def for_points(cls, lats: np.ndarray, lons: np.ndarray) -> "Bilinear":
        lats = np.asarray(lats, dtype=float)
        lons = np.asarray(lons, dtype=float)
        fi = (90.0 - lats) / RES                    # row grows southwards
        fj = (lons % 360.0) / RES
        i0 = np.floor(fi + 1e-9).astype(int)
        j0 = np.floor(fj + 1e-9).astype(int)
        di = np.clip(fi - i0, 0.0, 1.0)
        dj = np.clip(fj - j0, 0.0, 1.0)
        i0 = np.clip(i0, 0, NLAT - 2)
        j1 = (j0 + 1) % NLON
        j0 = j0 % NLON
        row0 = int(i0.min())
        nrows = int(i0.max()) + 2 - row0
        rows = np.stack([i0 - row0, i0 + 1 - row0], axis=1)
        cols = np.stack([j0, j1], axis=1)
        w = np.stack([(1 - di) * (1 - dj), (1 - di) * dj, di * (1 - dj), di * dj], axis=1)
        return cls(row0, nrows, rows, cols, w)

    def apply(self, window: np.ndarray) -> np.ndarray:
        """window (nrows, NLON) -> (N,) interpolated, NaN-aware."""
        v = np.stack([window[self.rows[:, 0], self.cols[:, 0]], window[self.rows[:, 0], self.cols[:, 1]],
                      window[self.rows[:, 1], self.cols[:, 0]], window[self.rows[:, 1], self.cols[:, 1]]],
                     axis=1).astype(np.float64)
        ok = np.isfinite(v)
        w = np.where(ok, self.w, 0.0)
        ws = w.sum(axis=1)
        out = np.where(ws > 1e-9, (np.where(ok, v, 0.0) * w).sum(axis=1) / np.maximum(ws, 1e-12), np.nan)
        return out.astype(np.float32)


# ------------------------------------------------------------------ store
@dataclass
class StoreInfo:
    valid_time_stop: dt.date       # last day of final ERA5
    valid_time_stop_era5t: dt.date  # last day of ERA5T
    last_updated: str


class Era5Store:
    """Thread-safe reader of hourly ARCO-ERA5 fields at arbitrary points."""

    def __init__(self, base_url: str = BASE_URL, workers: int = 48, partial: bool = True):
        self.base_url = base_url
        self.workers = workers
        self.partial = partial
        self.bytes = 0
        self.requests = 0
        self._lock = threading.Lock()
        self._info: StoreInfo | None = None

    # -- metadata
    def info(self) -> StoreInfo:
        if self._info is None:
            meta = json.loads(self._get(f"{self.base_url}/.zmetadata"))["metadata"][".zattrs"]
            self._info = StoreInfo(dt.date.fromisoformat(meta["valid_time_stop"][:10]),
                                   dt.date.fromisoformat(meta["valid_time_stop_era5t"][:10]),
                                   str(meta.get("last_updated", "")))
        return self._info

    def source_for(self, day: dt.date) -> str | None:
        """'era5' / 'era5t' for a UTC day, None if ERA5T does not reach it yet."""
        inf = self.info()
        if day <= inf.valid_time_stop:
            return "era5"
        if day <= inf.valid_time_stop_era5t:
            return "era5t"
        return None

    # -- HTTP
    def _get(self, url: str, byte_range: tuple[int, int] | None = None) -> bytes:
        data = http_get(url, byte_range=byte_range, timeout=60.0)
        with self._lock:
            self.bytes += len(data)
            self.requests += 1
        return data

    def read_rows(self, var: str, hidx: int, row0: int, nrows: int) -> np.ndarray:
        """Latitude rows [row0, row0+nrows) of one hourly chunk -> (nrows, NLON) float32."""
        url = f"{self.base_url}/{VARIABLES.get(var, var)}/{hidx}.0.0"
        start, nbytes_need = row0 * ROW_BYTES, nrows * ROW_BYTES
        if self.partial:
            try:
                return self._read_rows_partial(url, start, nbytes_need).reshape(nrows, NLON)
            except Exception as e:  # format surprise -> full chunk
                log.warning("era5 partial read failed for %s (%s); full download", url, e)
        import numcodecs
        full = np.frombuffer(numcodecs.Blosc().decode(self._get(url)), dtype="<f4")
        return full[start // 4:(start + nbytes_need) // 4].reshape(nrows, NLON).copy()

    def _read_rows_partial(self, url: str, start: int, length: int) -> np.ndarray:
        import numcodecs

        head = self._get(url, (0, 16 + 4 * 64 - 1))
        version, _vlz, flags, typesize, nbytes, blocksize, cbytes = struct.unpack("<BBBBiii", head[:16])
        if version != 2 or typesize != 4 or flags & 0x02 or blocksize <= 0:
            raise ValueError(f"unexpected blosc header v{version} flags={flags} ts={typesize}")
        nblocks = -(-nbytes // blocksize)
        if 16 + 4 * nblocks > len(head):
            raise ValueError("block table larger than expected")
        bstarts = list(struct.unpack(f"<{nblocks}i", head[16:16 + 4 * nblocks]))
        # Multithreaded blosc may store blocks out of order: a block ends where the next
        # larger offset starts.
        ordered = sorted(bstarts) + [cbytes]
        ends = {s: ordered[i + 1] for i, s in enumerate(ordered[:-1])}
        b0, b1 = start // blocksize, (start + length - 1) // blocksize
        spans = sorted((bstarts[b], ends[bstarts[b]]) for b in range(b0, b1 + 1))
        merged: list[list[int]] = []
        for lo, hi in spans:
            if merged and merged[-1][1] == lo:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        buf = bytearray(cbytes)
        buf[:16 + 4 * nblocks] = head[:16 + 4 * nblocks]
        for lo, hi in merged:
            body = self._get(url, (lo, hi - 1))
            if len(body) != hi - lo:
                raise ValueError("short range read")
            buf[lo:hi] = body
        out = numcodecs.Blosc().decode_partial(bytes(buf), start // 4, length // 4)
        return np.frombuffer(out, dtype="<f4").copy()

    # -- bulk
    def fetch(self, hours: list[int], variables: list[str], interp: Bilinear,
              progress: bool = False) -> dict[str, np.ndarray]:
        """Hourly values at the points of `interp`.

        Returns {var: (N, len(hours)) float32}. Downloads in parallel threads; each chunk is
        reduced to the N points right away (nothing global is kept in memory).
        """
        n = interp.w.shape[0]
        out = {v: np.full((n, len(hours)), np.nan, dtype=np.float32) for v in variables}
        jobs = [(v, k, h) for v in variables for k, h in enumerate(hours)]
        errors: list[str] = []

        def run(job):
            v, k, h = job
            for attempt in range(3):
                try:
                    out[v][:, k] = interp.apply(self.read_rows(v, h, interp.row0, interp.nrows))
                    return
                except Exception as e:  # http_get already retries; this covers decode/truncation
                    if attempt == 2:
                        errors.append(f"{v}@{h}: {e}")
                    else:
                        time.sleep(2 + 4 * attempt)

        with ThreadPoolExecutor(self.workers) as ex:
            list(ex.map(run, jobs))
        if errors:
            log.warning("era5: %d chunks failed, e.g. %s", len(errors), errors[0])
        return out

    def static(self, var: str, interp: Bilinear, hidx: int | None = None) -> np.ndarray:
        """A time-invariant field (e.g. geopotential_at_surface, land_sea_mask) at the points."""
        if hidx is None:
            hidx = hour_index(dt.datetime.combine(self.info().valid_time_stop, dt.time(),
                                                  tzinfo=dt.timezone.utc))
        return interp.apply(self.read_rows(var, hidx, interp.row0, interp.nrows))
