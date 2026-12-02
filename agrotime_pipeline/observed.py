"""Observed rainfall per point from the OPERA radar composites (contract §8: `obs/{tile}.json`).

Each run:
1. ``update``: downloads the hourly ACRR files of the last ``backfill_hours`` (72 h by default; the
   cache keeps 30 days) that are not stored yet, one at a time, and samples them at our points.
   Only per-point numbers are kept, never a grid: ~0.8 M pixels are read per file and dropped.
2. ``publish``: applies the persistent-clutter mask and the coverage rule over the stored window and
   writes one small JSON per tile.

Per hour and point (``sample_patches``) we look at the 11 × 11 pixels (22 km) around the point:
- pixels without coverage or with OPERA quality < 0.3 are missing; `undetect` is 0 mm;
- core = the 3 × 3 central pixels (~6 km). Our point stands for a 0.1° cell (11 km N–S, ~8 km
  E–W at 40° N) and a parcel anywhere in it, so a single 2 km radar bin is too local and too noisy;
  3 × 3 is the largest odd block that stays inside the cell. 5 × 5 (10 km) would smooth showers
  away and mix in the neighbouring cells;
- a core pixel is rejected if it exceeds ``CAP_MM``, if it is a known persistent-clutter pixel
  (``pixel_clutter_mask``) or if it is an isolated spike: above ``ISO_MIN_MM`` and above
  ``ISO_K`` × p90(neighbourhood) + ``ISO_ADD_MM``. Real showers cover many pixels, so the p90 of
  121 pixels follows them; ground clutter and interference are 1–3 pixels, so p90 stays low;
- value = **median** of the accepted core pixels (≥ 5 of 9), else missing. The median ignores up
  to 4 bad pixels that slip through (clutter that is only moderately above its neighbours), where
  the mean would spread them over the cell; for real rain, smooth at 6 km, both agree;
- the neighbourhood must be ≥ 40 % valid, otherwise the spike test is blind and the hour is missing;
- we also keep the neighbourhood median (``nbm``) and a 9-bit mask (``bits``) of the core pixels
  that were wet (≥ 0.1 mm) while the neighbourhood median was dry, for the clutter masks.

Persistent clutter (needs ≥ ``CLUTTER_MIN_DRY_HOURS`` hours with a dry neighbourhood in the store):
- per pixel: a core pixel wet in more than ``PIX_CLUTTER_FRAC`` of those hours is excluded from
  the following runs (``pixel_clutter_mask``);
- per point: if the point value itself is wet in more than ``CLUTTER_FRAC`` of those hours, the
  published series uses the neighbourhood median instead (``final_series``).

State: ``state/obs/hourly.npz`` = points (ids), times (hour ends, UNIX s, unique and sorted),
v / nbm (int16, 0.01 mm, −1 = missing) and bits (uint16), ≤ 32 days.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from . import config
from .sources import opera
from .sources.base import http_get, log
from .tiles import Tile

TZ = ZoneInfo("Europe/Madrid")
H = 3600

R = 5                      # neighbourhood half-width (11 × 11 pixels)
CORE = 1                   # core half-width (3 × 3 pixels)
MIN_CORE_VALID = 5
MIN_NBR_VALID_FRAC = 0.4
CAP_MM = 120.0             # no 2 km pixel gets more than this in one hour: artefact (hail, interference)
ISO_MIN_MM = 2.0
ISO_K = 4.0
ISO_ADD_MM = 1.0
WET_MM = 0.1
DRY_NBR_MM = 0.05
CLUTTER_MIN_DRY_HOURS = 48     # history needed before judging a pixel or a point as clutter
PIX_CLUTTER_FRAC = 0.3         # pixel wet in > 30 % of the hours with a dry neighbourhood
CLUTTER_FRAC = 0.1             # point value wet in > 10 % of those hours
COVER_FRAC = 0.9               # covered: ≥ 90 % valid hours …
COVER_DAYS = 14                # … over the last 14 days …
HEALTHY_FRAC = 0.7             # … not counting hours when the composite had < 70 % of its usual valid points
DAY_MIN_HOURS = 22
RETAIN_DAYS = 32
BACKFILL_HOURS = 72
N_HOURS_OUT = 48
N_DAYS_OUT = 30
SOURCE = "opera-acrr"

_off = np.arange(-R, R + 1)
OFF_R = np.repeat(_off, 2 * R + 1)          # (121,) row offsets, row-major
OFF_C = np.tile(_off, 2 * R + 1)
CORE_IDX = np.nonzero((np.abs(OFF_R) <= CORE) & (np.abs(OFF_C) <= CORE))[0]   # 9 indices


# ------------------------------------------------------------------ per-hour filter
def row_quantile(p: np.ndarray, q: float) -> np.ndarray:
    """Per-row quantile ignoring NaN (linear, like numpy's default); NaN for empty rows. Fast."""
    s = np.sort(p, axis=1)                      # NaN go last
    n = (~np.isnan(p)).sum(axis=1)
    pos = np.maximum(n - 1, 0) * q
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
    rows = np.arange(p.shape[0])
    out = s[rows, lo] + (s[rows, hi] - s[rows, lo]) * (pos - lo)
    return np.where(n > 0, out, np.nan).astype(np.float32)


def sample_patches(p: np.ndarray, pixel_mask: np.ndarray | None = None):
    """Patches (n, 121) in mm, NaN = missing -> (v, nbm, bits): v/nbm in mm (NaN = missing),
    bits = uint16 mask of the core pixels wet while the neighbourhood median is dry.

    `pixel_mask` (n, 9) bool: core pixels known to be persistent clutter (excluded).
    """
    p = np.asarray(p, dtype=np.float32)
    n = p.shape[0]
    enough = (~np.isnan(p)).sum(axis=1) >= MIN_NBR_VALID_FRAC * p.shape[1]
    q90 = row_quantile(p, 0.9)
    nbm = row_quantile(p, 0.5)
    core = p[:, CORE_IDX]
    dry_nbr = enough & (nbm < DRY_NBR_MM)
    wet_px = (core >= WET_MM) & dry_nbr[:, None]
    bits = (wet_px * (1 << np.arange(9, dtype=np.uint16))).sum(axis=1).astype(np.uint16)
    with np.errstate(invalid="ignore"):
        reject = (core > CAP_MM) | ((core > ISO_MIN_MM) & (core > ISO_K * q90[:, None] + ISO_ADD_MM))
    if pixel_mask is not None:
        reject |= pixel_mask
    acc = np.where(reject, np.nan, core)
    ok = enough & ((~np.isnan(acc)).sum(axis=1) >= MIN_CORE_VALID)
    v = np.full(n, np.nan, dtype=np.float32)
    if ok.any():
        v[ok] = row_quantile(acc[ok], 0.5)
    nbm = np.where(enough, nbm, np.nan).astype(np.float32)
    return v, nbm, bits


class Sampler:
    """Precomputed pixel indices of the 11 × 11 patch of every point inside one read window."""

    def __init__(self, lats: np.ndarray, lons: np.ndarray):
        rows, cols = opera.pixel_of(lats, lons)
        self.inside = rows >= 0
        if not self.inside.any():
            raise ValueError("no point inside the OPERA composite")
        r, c = rows[self.inside], cols[self.inside]
        self.win = opera.Window(max(int(r.min()) - R, 0), min(int(r.max()) + R + 1, opera.NY),
                                max(int(c.min()) - R, 0), min(int(c.max()) + R + 1, opera.NX))
        # Indices into the window padded by R on every side (padding = NaN), so edges need no care.
        self.ir = (rows[:, None] - self.win.r0 + R + OFF_R[None, :])
        self.ic = (cols[:, None] - self.win.c0 + R + OFF_C[None, :])
        self.ir[~self.inside] = 0
        self.ic[~self.inside] = 0

    def patches(self, grid: np.ndarray) -> np.ndarray:
        padded = np.pad(grid, R, constant_values=np.nan)
        p = padded[self.ir, self.ic]
        p[~self.inside] = np.nan
        return p

    def sample(self, grid: np.ndarray, pixel_mask: np.ndarray | None = None):
        return sample_patches(self.patches(grid), pixel_mask)


# ------------------------------------------------------------------ storage
MISSING = -1


def to_i16(mm: np.ndarray) -> np.ndarray:
    """mm -> int16 hundredths of mm (≤ 300 mm), −1 for NaN."""
    mm = np.asarray(mm, dtype=np.float32)
    return np.where(np.isnan(mm), MISSING, np.rint(np.clip(mm, 0, 300) * 100)).astype(np.int16)


@dataclass
class Store:
    points: np.ndarray          # (npts,) str
    times: np.ndarray           # (nh,) int64 hour ends
    v: np.ndarray               # (npts, nh) int16 0.01 mm, −1 missing
    nbm: np.ndarray             # (npts, nh) int16
    bits: np.ndarray            # (npts, nh) uint16: core pixels wet while the neighbourhood is dry

    @classmethod
    def empty(cls, points) -> "Store":
        pts = np.asarray(points, dtype=str)
        z = np.zeros((len(pts), 0), dtype=np.int16)
        return cls(pts, np.zeros(0, dtype=np.int64), z, z.copy(), np.zeros((len(pts), 0), dtype=np.uint16))

    @classmethod
    def load(cls, path: str, points) -> "Store":
        """Load and re-index to `points` (new points get missing values, dropped ones vanish)."""
        if not os.path.exists(path):
            return cls.empty(points)
        z = np.load(path, allow_pickle=False)
        old = cls(z["points"].astype(str), z["times"].astype(np.int64), z["v"], z["nbm"], z["bits"].astype(np.uint16))
        pts = np.asarray(points, dtype=str)
        if len(old.points) == len(pts) and (old.points == pts).all():
            return old
        new = cls.empty(pts)
        nh = len(old.times)
        new.times = old.times
        new.v = np.full((len(pts), nh), MISSING, dtype=np.int16)
        new.nbm = new.v.copy()
        new.bits = np.zeros((len(pts), nh), dtype=np.uint16)
        pos = {p: i for i, p in enumerate(old.points)}
        for i, p in enumerate(pts):
            j = pos.get(p)
            if j is not None:
                new.v[i], new.nbm[i], new.bits[i] = old.v[j], old.nbm[j], old.bits[j]
        return new

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, points=self.points, times=self.times, v=self.v, nbm=self.nbm, bits=self.bits)
        os.replace(tmp, path)

    def add(self, t: int, v_mm: np.ndarray, nbm_mm: np.ndarray, bits: np.ndarray) -> bool:
        """Insert one hour. An hour already stored is left alone. Returns True if added."""
        return self.merge([t], np.asarray(v_mm)[:, None], np.asarray(nbm_mm)[:, None],
                          np.asarray(bits)[:, None]) == 1

    def merge(self, times, v_mm: np.ndarray, nbm_mm: np.ndarray, bits: np.ndarray) -> int:
        """Add hours (columns, values in mm). Hours already stored, or repeated, are skipped.

        Keeps `times` unique and sorted. Returns the number of hours added.
        """
        times = np.asarray(times, dtype=np.int64)
        _, first = np.unique(times, return_index=True)
        sel = np.array(sorted(k for k in first if times[k] not in set(self.times.tolist())), dtype=int)
        if not len(sel):
            return 0
        t = np.concatenate([self.times, times[sel]])
        order = np.argsort(t, kind="stable")
        self.times = t[order]
        self.v = np.concatenate([self.v, to_i16(np.asarray(v_mm, dtype=np.float32)[:, sel])], axis=1)[:, order]
        self.nbm = np.concatenate([self.nbm, to_i16(np.asarray(nbm_mm, dtype=np.float32)[:, sel])], axis=1)[:, order]
        self.bits = np.concatenate([self.bits, np.asarray(bits, dtype=np.uint16)[:, sel]], axis=1)[:, order]
        return len(sel)

    def prune(self, now_ts: int, days: int = RETAIN_DAYS) -> int:
        keep = self.times > now_ts - days * 86400
        n = int((~keep).sum())
        if n:
            self.times, self.v, self.nbm, self.bits = (self.times[keep], self.v[:, keep],
                                                       self.nbm[:, keep], self.bits[:, keep])
        return n


# ------------------------------------------------------------------ clutter masks and final series
def _dry_hours(st: Store) -> np.ndarray:
    """(npts, nh) bool: hours whose neighbourhood median is valid and dry."""
    return (st.nbm >= 0) & (st.nbm < round(DRY_NBR_MM * 100))


def pixel_clutter_mask(st: Store) -> np.ndarray:
    """(npts, 9) bool: core pixels wet in more than PIX_CLUTTER_FRAC of the dry-neighbourhood hours."""
    dry = _dry_hours(st)
    n = dry.sum(axis=1)
    out = np.zeros((len(st.points), 9), dtype=bool)
    if not len(st.times):
        return out
    for b in range(9):
        wet = ((st.bits >> b) & 1).astype(bool) & dry
        out[:, b] = (n >= CLUTTER_MIN_DRY_HOURS) & (wet.sum(axis=1) > PIX_CLUTTER_FRAC * np.maximum(n, 1))
    return out


def final_series(st: Store) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (values int32 0.01 mm with −1 missing (npts, nh), covered (npts,), clutter (npts,)).

    A point whose own value is wet in more than CLUTTER_FRAC of the hours with a dry neighbourhood
    is persistent clutter: its series becomes the neighbourhood median.
    """
    v = st.v.astype(np.int32)
    dry = _dry_hours(st)
    n = dry.sum(axis=1)
    wet = (dry & (v >= round(WET_MM * 100))).sum(axis=1)
    clutter = (n >= CLUTTER_MIN_DRY_HOURS) & (wet > CLUTTER_FRAC * np.maximum(n, 1))
    v[clutter] = st.nbm[clutter]
    return v, coverage(st.times, v), clutter


def coverage(times: np.ndarray, v: np.ndarray) -> np.ndarray:
    """(npts,) bool: ≥ COVER_FRAC valid over the healthy hours of the last COVER_DAYS.

    Coverage is a property of the place, so hours when the composite itself was degraded (fewer
    valid points than HEALTHY_FRAC × the usual share: a missing national network, an empty file)
    do not count against anyone; they only leave holes in `h` and `d`.
    """
    if not len(times) or not v.shape[0]:
        return np.zeros(v.shape[0], dtype=bool)
    sel = times > times[-1] - COVER_DAYS * 86400
    ok = v[:, sel] >= 0
    share = ok.mean(axis=0)
    healthy = share >= HEALTHY_FRAC * np.median(share)
    if not healthy.any():
        return np.zeros(v.shape[0], dtype=bool)
    return ok[:, healthy].mean(axis=1) >= COVER_FRAC


def day_totals(times: np.ndarray, v: np.ndarray, days: list[dt.date]) -> np.ndarray:
    """Local-day totals (0.01 mm, −1 when < DAY_MIN_HOURS valid hours) -> (npts, ndays) int32.

    Hours ending in (D 00:00, D+1 00:00] local belong to day D (as `pr` in history §4).
    """
    out = np.full((v.shape[0], len(days)), MISSING, dtype=np.int32)
    for k, d in enumerate(days):
        a = int(dt.datetime.combine(d, dt.time(), tzinfo=TZ).timestamp())
        b = int(dt.datetime.combine(d + dt.timedelta(days=1), dt.time(), tzinfo=TZ).timestamp())
        sel = (times > a) & (times <= b)
        if not sel.any():
            continue
        w = v[:, sel]
        ok = w >= 0
        tot = np.where(ok, w, 0).sum(axis=1)
        out[:, k] = np.where(ok.sum(axis=1) >= DAY_MIN_HOURS, tot, MISSING)
    return out


def _tenths(a: np.ndarray) -> list:
    return [None if x < 0 else int((int(x) + 5) // 10) for x in a]


# ------------------------------------------------------------------ AEMET rain gauges (merge)
# (a) Mean-field bias of the radar per region, from co-located gauge/radar hourly pairs;
# (b) gauge-only estimate (IDW) at points without reliable radar; (c) leave-one-out check.
BIAS_DAYS = 14                 # pairs from the last 14 days (same window as `covered`)
WET_PAIR_MM = 0.2              # an hourly pair counts if gauge or radar ≥ 0.2 mm (the gauge resolution is 0.1–0.2)
BIAS_MIN_WET_PAIRS = 30        # per region…
BIAS_MIN_STATIONS = 3          # … from at least 3 gauges
BIAS_MIN_RADAR_MM = 5.0        # … and some radar rain to divide by
BIAS_CLAMP = (0.5, 3.0)
BIAS_OUTLIER = np.log(4.0)     # a gauge whose own ratio is > 4× off the regional median is left out
REGION_DEGREES = (1, 2)        # 1° box, else the aligned 2° box, else the whole domain
APPLY_KM = 50.0                # the ratio only applies within 50 km of a gauge that went into it
FILL_IDW_KM = 25.0
FILL_MIN_GAUGES = 2
FILL_NEAREST_KM = 10.0
LOO_MIN_HOURS = 12             # a gauge-day counts in the check with ≥ 12 hours valid on both sides
GAUGE_SOURCE_RADAR, GAUGE_SOURCE_MIXED, GAUGE_SOURCE_GAUGES = "radar", "radar+gauges", "gauges"


def gauge_store_path(state_dir: str) -> str:
    return os.path.join(state_dir, "obs", "gauges.npz")


def _ll_of(point_id: str) -> tuple[float, float]:
    a, b = point_id.split("_")
    return float(a), float(b)


def on_times(src_times: np.ndarray, src: np.ndarray, times: np.ndarray, missing=np.nan) -> np.ndarray:
    """Columns of `src` (…, len(src_times)) re-indexed to `times`; absent hours = `missing`."""
    out = np.full(src.shape[:-1] + (len(times),), missing, dtype=src.dtype)
    if not len(src_times) or not len(times):
        return out
    pos = np.searchsorted(src_times, times)
    pc = np.minimum(pos, len(src_times) - 1)
    have = src_times[pc] == times
    out[..., have] = src[..., pc[have]]
    return out


def radar_at_gauges(st: Store, v: np.ndarray, glat, glon, times: np.ndarray) -> np.ndarray:
    """Radar (mm, NaN missing) of the grid point nearest each gauge, on `times` -> (ns, nh).

    That point's value is the median of the 3 × 3 pixels (~6 km) around it, ≤ 0.05° from the
    gauge: exactly what the app shows for a parcel at the gauge.
    """
    from .tiles import point_for
    idx = {p: i for i, p in enumerate(st.points)}
    rows = np.array([idx.get(point_for(float(a), float(b)), -1) for a, b in zip(glat, glon)], dtype=int)
    vm = np.where(v >= 0, v / 100.0, np.nan).astype(np.float32)
    out = np.full((len(rows), len(times)), np.nan, dtype=np.float32)
    ok = rows >= 0
    if ok.any() and len(st.times):
        out[ok] = on_times(st.times, vm[rows[ok]], times)
    return out


@dataclass
class Bias:
    """Per-gauge sums over the wet pairs, and the regional ratios built from them."""
    lat: np.ndarray
    lon: np.ndarray
    g: np.ndarray          # (ns,) gauge mm over the station's wet pairs
    r: np.ndarray          # (ns,) radar mm over the same pairs
    n: np.ndarray          # (ns,) number of wet pairs
    min_pairs: int = BIAS_MIN_WET_PAIRS
    disabled: frozenset = frozenset()      # region keys where the check said "worse": ratio 1

    @classmethod
    def from_pairs(cls, lat, lon, G: np.ndarray, R: np.ndarray, wet_mm: float = WET_PAIR_MM,
                   usable: np.ndarray | None = None, **kw) -> "Bias":
        """G, R (ns, n) mm with NaN missing: hourly (or daily) gauge and radar at each gauge."""
        both = ~np.isnan(G) & ~np.isnan(R)
        wet = both & ((np.nan_to_num(G) >= wet_mm) | (np.nan_to_num(R) >= wet_mm))
        if usable is not None:
            wet &= np.asarray(usable, bool)[:, None]
        return cls(np.asarray(lat, float), np.asarray(lon, float), np.where(wet, G, 0).sum(axis=1),
                   np.where(wet, R, 0).sum(axis=1), wet.sum(axis=1), **kw)

    def _region(self, sel: np.ndarray) -> tuple[float | None, int, int]:
        """Robust ratio of the selected gauges -> (ratio or None, wet pairs, gauges used)."""
        sel = sel & (self.n > 0)
        if sel.sum() < BIAS_MIN_STATIONS:
            return None, int(self.n[sel].sum()), int(sel.sum())
        lr = np.log((self.g[sel] + 1) / (self.r[sel] + 1))
        keep = np.zeros_like(sel)
        keep[np.nonzero(sel)[0]] = np.abs(lr - np.median(lr)) <= BIAS_OUTLIER
        n, k = int(self.n[keep].sum()), int(keep.sum())
        rs = float(self.r[keep].sum())
        if k < BIAS_MIN_STATIONS or n < self.min_pairs or rs < BIAS_MIN_RADAR_MM:
            return None, n, k
        return float(np.clip(self.g[keep].sum() / rs, *BIAS_CLAMP)), n, k

    def key_at(self, lat: float, lon: float, exclude: int | None = None):
        """-> (ratio, region key) by the 1° → 2° → domain hierarchy; (None, None) if none."""
        base = np.ones(len(self.lat), dtype=bool)
        if exclude is not None:
            base[exclude] = False
        for deg in REGION_DEGREES:
            la0, lo0 = np.floor(lat / deg) * deg, np.floor(lon / deg) * deg
            sel = base & (self.lat >= la0) & (self.lat < la0 + deg) & (self.lon >= lo0) & (self.lon < lo0 + deg)
            ratio, _, _ = self._region(sel)
            if ratio is not None:
                return ratio, f"{deg}deg:{la0:g}_{lo0:g}"
        ratio, _, _ = self._region(base)
        return (ratio, "domain") if ratio is not None else (None, None)

    def ratio_at(self, lat: float, lon: float, exclude: int | None = None) -> tuple[float, str | None]:
        """Ratio to apply (1.0 when none, or when the region failed the check) and its region."""
        ratio, key = self.key_at(lat, lon, exclude)
        if ratio is None or key in self.disabled:
            return 1.0, key
        return ratio, key

    def regions(self) -> dict:
        """Every 1°/2° box with gauges -> {ratio, pairs, gauges} (None ratio = too few pairs)."""
        out = {}
        for deg in REGION_DEGREES:
            boxes = {(np.floor(a / deg) * deg, np.floor(b / deg) * deg) for a, b in zip(self.lat, self.lon)}
            for la0, lo0 in sorted(boxes):
                sel = (self.lat >= la0) & (self.lat < la0 + deg) & (self.lon >= lo0) & (self.lon < lo0 + deg)
                ratio, n, k = self._region(sel)
                if n:
                    out[f"{deg}deg:{la0:g}_{lo0:g}"] = {"ratio": None if ratio is None else round(ratio, 3),
                                                        "pairs": n, "gauges": k}
        ratio, n, k = self._region(np.ones(len(self.lat), dtype=bool))
        out["domain"] = {"ratio": None if ratio is None else round(ratio, 3), "pairs": n, "gauges": k}
        return out


def idw(dist_km: np.ndarray, vals: np.ndarray, radius: float = FILL_IDW_KM, min_n: int = FILL_MIN_GAUGES,
        nearest: float = FILL_NEAREST_KM) -> np.ndarray:
    """Gauge-only estimate at targets. dist (nt, ns) km; vals (ns, nh) mm with NaN -> (nt, nh).

    Per hour: inverse-distance (power 2) of the gauges valid within `radius` if there are ≥ `min_n`;
    else the nearest valid gauge within `nearest`; else NaN. Never extrapolates further.
    """
    nt, nh = dist_km.shape[0], vals.shape[1]
    out = np.full((nt, nh), np.nan, dtype=np.float32)
    ok = ~np.isnan(vals)
    for i in range(nt):
        nb = np.nonzero(dist_km[i] <= radius)[0]
        if not len(nb):
            continue
        d = np.maximum(dist_km[i, nb], 0.5)
        w = (1.0 / d ** 2)[:, None] * ok[nb]
        n_ok = ok[nb].sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            est = (w * np.nan_to_num(vals[nb])).sum(axis=0) / w.sum(axis=0)
        res = np.where(n_ok >= min_n, est, np.nan)
        # nearest fallback: the closest gauge valid that hour, within `nearest`
        order = nb[np.argsort(dist_km[i, nb])]
        near = order[dist_km[i, order] <= nearest]
        fill = np.isnan(res)
        for j in near:
            take = fill & ok[j]
            res[take] = vals[j, take]
            fill &= ~take
            if not fill.any():
                break
        out[i] = res
    return out


def loo_metrics(obs: np.ndarray, preds: dict[str, np.ndarray], groups: np.ndarray | None = None) -> dict:
    """MAE, bias (mean error and Σpred/Σobs) and correlation of daily totals, on the cells where
    every prediction exists. Optional per-group breakdown."""
    ok = ~np.isnan(obs)
    for p in preds.values():
        ok &= ~np.isnan(p)

    def stats(mask):
        o = obs[mask]
        res = {"n": int(mask.sum()), "obs_mean": round(float(o.mean()), 2) if len(o) else None}
        for k, p in preds.items():
            x = p[mask]
            if len(o) < 3:
                res[k] = None
                continue
            c = float(np.corrcoef(o, x)[0, 1]) if o.std() > 0 and x.std() > 0 else float("nan")
            res[k] = {"mae": round(float(np.abs(x - o).mean()), 2), "bias": round(float((x - o).mean()), 2),
                      "ratio": round(float(x.sum() / o.sum()), 2) if o.sum() > 0 else None,
                      "corr": None if c != c else round(c, 3)}
        return res

    out = {"all": stats(ok)}
    if groups is not None:
        g2 = np.broadcast_to(np.asarray(groups)[:, None], obs.shape) if np.ndim(groups) == 1 else groups
        out["groups"] = {str(g): stats(ok & (g2 == g)) for g in sorted(set(g2[ok].tolist()))}
    return out


def daily_common(times: np.ndarray, a: np.ndarray, b: np.ndarray, days: list[dt.date],
                 min_hours: int = LOO_MIN_HOURS) -> tuple[np.ndarray, np.ndarray]:
    """Local-day totals of `a` and `b` (mm, NaN missing) over the hours valid in both ->
    (ns, nd) each, NaN when fewer than `min_hours` common hours."""
    A = np.full((a.shape[0], len(days)), np.nan, dtype=np.float32)
    B = A.copy()
    both = ~np.isnan(a) & ~np.isnan(b)
    for k, d in enumerate(days):
        t0 = int(dt.datetime.combine(d, dt.time(), tzinfo=TZ).timestamp())
        t1 = int(dt.datetime.combine(d + dt.timedelta(days=1), dt.time(), tzinfo=TZ).timestamp())
        sel = (times > t0) & (times <= t1)
        m = both & sel[None, :]
        enough = m.sum(axis=1) >= min_hours
        A[:, k] = np.where(enough, np.where(m, a, 0).sum(axis=1), np.nan)
        B[:, k] = np.where(enough, np.where(m, b, 0).sum(axis=1), np.nan)
    return A, B


def gauge_check(bias: Bias, G: np.ndarray, R: np.ndarray, times: np.ndarray, usable: np.ndarray) -> tuple[dict, set]:
    """(c) Leave-one-out on the gauges over local days: each gauge predicted by the raw radar, by
    the radar corrected with the ratio computed WITHOUT that gauge, and by the other gauges (IDW).
    -> (metrics, region keys where the corrected radar is worse than the raw one)."""
    from .sources.aemet import km_matrix
    if not len(times):
        return {}, set()
    last = dt.datetime.fromtimestamp(int(times[-1]), TZ).date()
    first = dt.datetime.fromtimestamp(int(times[0]), TZ).date()
    days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    Gd, Rd = daily_common(times, G, R, days)
    ns = len(bias.lat)
    ratio = np.ones(ns)
    region = np.array([""] * ns, dtype=object)
    for i in range(ns):
        if usable[i]:
            r, key = bias.key_at(float(bias.lat[i]), float(bias.lon[i]), exclude=i)
            ratio[i], region[i] = (r, key) if r is not None else (1.0, "none")
    # other gauges: daily totals of the other usable gauges, same hours rule
    Gonly = np.where(usable[:, None], G, np.nan)
    d = km_matrix(bias.lat, bias.lon, bias.lat, bias.lon)
    np.fill_diagonal(d, np.inf)
    gi = idw(d, Gonly)
    Gd2, Id = daily_common(times, G, gi, days)
    obs = np.where(usable[:, None], Gd, np.nan)
    m = loo_metrics(obs, {"radar_raw": Rd, "radar_corrected": Rd * ratio[:, None]}, groups=region)
    m["gauges_idw"] = loo_metrics(np.where(usable[:, None], Gd2, np.nan), {"gauges_idw": Id})["all"]
    worse = set()
    for key, s in m.get("groups", {}).items():
        if key in ("none", "") or s.get("radar_raw") is None or s["n"] < 5:
            continue
        if s["radar_corrected"]["mae"] > s["radar_raw"]["mae"]:
            worse.add(key)
    return m, worse


def merge_gauges(st: Store, v: np.ndarray, covered: np.ndarray, gs, now_ts: int | None = None) -> dict:
    """Combine the radar series with the AEMET gauges. -> dict with
    v (corrected copy), covered (radar or gauges), src (per point), fill (point index -> series),
    report. Points outside the gauges' reach are left exactly as they were."""
    from .sources.aemet import km_matrix, suspect_stations
    npts = len(st.points)
    src = np.array([GAUGE_SOURCE_RADAR] * npts, dtype=object)
    out = {"v": v, "covered": covered, "src": src, "report": {"gauges": 0}}
    if gs is None or not len(gs.ids) or not len(st.times):
        return out
    end = int(st.times[-1])
    win = (gs.times > end - BIAS_DAYS * 86400) & (gs.times <= end)
    times = gs.times[win]
    G = gs.mm()[:, win]
    R = radar_at_gauges(st, v, gs.lat, gs.lon, times)
    suspect = suspect_stations(gs.lat, gs.lon, G)
    usable = ~suspect & (~np.isnan(G)).any(axis=1)
    bias = Bias.from_pairs(gs.lat, gs.lon, G, R, usable=usable)
    check, worse = gauge_check(bias, G, R, times, usable)
    bias.disabled = frozenset(worse)
    contrib = usable & (bias.n > 0)

    # (a) bias correction of the covered points near gauges
    lat = np.array([_ll_of(p)[0] for p in st.points])
    lon = np.array([_ll_of(p)[1] for p in st.points])
    vv = v.copy()
    applied = {}
    if contrib.any():
        d_c = np.concatenate([km_matrix(lat[k:k + 2000], lon[k:k + 2000], gs.lat[contrib], gs.lon[contrib]).min(axis=1)
                              for k in range(0, npts, 2000)])   # chunks: ~20 MB at a time
        cache = {}
        for i in np.nonzero(covered & (d_c <= APPLY_KM))[0]:
            box = (np.floor(lat[i]), np.floor(lon[i]))
            if box not in cache:
                cache[box] = bias.ratio_at(lat[i] + 1e-6, lon[i] + 1e-6)
            r, key = cache[box]
            if r != 1.0:
                vv[i] = np.where(v[i] >= 0, np.rint(v[i] * r), MISSING)
                src[i] = GAUGE_SOURCE_MIXED
                applied[key] = applied.get(key, 0) + 1

    # (b) gauge-only estimate where the radar is not reliable
    cov = covered.copy()
    fill = {}
    ok_g = usable
    cand = np.nonzero(~covered)[0]
    if len(cand) and ok_g.any():
        d = km_matrix(lat[cand], lon[cand], gs.lat[ok_g], gs.lon[ok_g])
        near = (d <= FILL_IDW_KM).any(axis=1)
        cand, d = cand[near], d[near]
        if len(cand):
            Gall = on_times(gs.times, gs.mm()[ok_g], st.times)
            est = idw(d, Gall)
            iv = np.where(np.isnan(est), MISSING, np.rint(est * 100)).astype(np.int32)
            gcov = gauge_coverage(st.times, iv, gs.times)
            for k, i in enumerate(cand):
                if gcov[k]:
                    fill[int(i)] = iv[k]
                    vv[i] = iv[k]
                    cov[i] = True
                    src[i] = GAUGE_SOURCE_GAUGES
    out.update(v=vv, covered=cov, src=src, fill=fill)
    out["report"] = {
        "gauges": int(len(gs.ids)), "usable": int(usable.sum()), "suspect": int(suspect.sum()),
        "with_wet_pairs": int(contrib.sum()), "hours": int(len(times)),
        "corrected_points": int((src == GAUGE_SOURCE_MIXED).sum()), "filled_points": len(fill),
        "regions_applied": applied, "regions_disabled": sorted(worse),
        "ratios": {k: r for k, r in bias.regions().items() if r["ratio"] is not None},
        "check": check.get("all"), "check_gauges_idw": check.get("gauges_idw"),
    }
    out["bias"] = bias
    return out


def gauge_coverage(times: np.ndarray, v: np.ndarray, gauge_times: np.ndarray) -> np.ndarray:
    """(npts,) bool for gauge-only series: ≥ COVER_FRAC valid over the last COVER_DAYS, counting
    only the hours the gauge store holds with a normal share of valid points (fetch gaps and
    network outages leave holes in `h`/`d` but blame nobody)."""
    if not len(times) or not v.shape[0]:
        return np.zeros(v.shape[0], dtype=bool)
    sel = (times > times[-1] - COVER_DAYS * 86400) & np.isin(times, gauge_times)
    if not sel.any():
        return np.zeros(v.shape[0], dtype=bool)
    ok = v[:, sel] >= 0
    share = ok.mean(axis=0)
    pos = share[share > 0]
    if not len(pos):
        return np.zeros(v.shape[0], dtype=bool)
    healthy = share >= HEALTHY_FRAC * np.median(pos)
    return ok[:, healthy].mean(axis=1) >= COVER_FRAC


def publish(st: Store, tiles: list[Tile], site: str, only: set[str] | None = None,
            now: dt.datetime | None = None, gauges=None) -> dict:
    """Write `obs/{tile}.json` for every tile with a published point. Returns a summary.

    `gauges`: an ``aemet.GaugeStore`` (or None: radar only, the files are exactly as before)."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if not len(st.times):
        return {"files": 0, "obs_until": None}
    v, covered, clutter = final_series(st)
    radar_covered = covered
    merged = merge_gauges(st, v, covered, gauges) if gauges is not None else None
    if merged is not None:
        v, covered, src = merged["v"], merged["covered"], merged["src"]
    else:
        src = None
    obs_until = int(st.times[-1])
    hours = obs_until - H * np.arange(N_HOURS_OUT - 1, -1, -1)
    pos = np.searchsorted(st.times, hours)
    pos_c = np.minimum(pos, len(st.times) - 1)
    have = st.times[pos_c] == hours
    hv = np.where(have[None, :], v[:, pos_c], MISSING)
    d_last = dt.datetime.fromtimestamp(obs_until, TZ).date() - dt.timedelta(days=1)
    days = [d_last - dt.timedelta(days=N_DAYS_OUT - 1 - i) for i in range(N_DAYS_OUT)]
    dv = day_totals(st.times, v, days)
    idx = {p: i for i, p in enumerate(st.points)}
    out = Path(site) / "obs"
    out.mkdir(parents=True, exist_ok=True)
    gen = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    n_files = n_pub = n_cov = n_radar = 0
    n_src = {}
    sizes = []
    for tile in tiles:
        pts = []
        uses_gauges = False
        for pid in tile.point_ids():
            if only is not None and pid not in only:
                pts.append(None)
                continue
            n_pub += 1
            i = idx.get(pid)
            if i is None or not covered[i]:
                pts.append({"covered": False})
                continue
            n_cov += 1
            n_radar += int(radar_covered[i])
            pt = {"covered": True, "h": _tenths(hv[i]), "d": _tenths(dv[i])}
            if src is not None:
                pt["src"] = src[i]
                n_src[src[i]] = n_src.get(src[i], 0) + 1
                uses_gauges |= src[i] != GAUGE_SOURCE_RADAR
            pts.append(pt)
        if all(p is None for p in pts):
            continue
        doc = {"v": config.SCHEMA_VERSION, "tile": tile.id, "generated": gen, "source": SOURCE,
               "attribution": config.OPERA_ATTRIBUTION, "obs_until": obs_until,
               "d_last": d_last.isoformat(), "p": pts}
        if uses_gauges:
            doc["gauge_attribution"] = config.AEMET_ATTRIBUTION
        path = out / f"{tile.id}.json"
        with open(path, "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        sizes.append(path.stat().st_size)
        n_files += 1
    rep = {"files": n_files, "points": n_pub, "covered": n_cov, "clutter": int(clutter.sum()),
            "obs_until": obs_until, "d_last": d_last.isoformat(), "hours_stored": int(len(st.times)),
            "kb_total": round(sum(sizes) / 1024, 1), "kb_median": round(float(np.median(sizes)) / 1024, 2) if sizes else 0}
    if merged is not None:
        rep["covered_radar"] = n_radar
        rep["src"] = n_src
        rep["gauges"] = merged["report"]
    return rep


# ------------------------------------------------------------------ download + sample
def store_path(state_dir: str) -> str:
    return os.path.join(state_dir, "obs", "hourly.npz")


def sampled_points(tiles: list[Tile]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Ids, lats and lons of the tile points we sample (all but the excluded boxes)."""
    lats = np.concatenate([t.lats() for t in tiles])
    lons = np.concatenate([t.lons() for t in tiles])
    keep = ~excluded(lats, lons)
    ids = [pid for t in tiles for pid in t.point_ids()]
    return [p for p, k in zip(ids, keep) if k], lats[keep], lons[keep]


def excluded(lats, lons) -> np.ndarray:
    """Points never sampled (published as `covered: false`): config.OPERA_EXCLUDE boxes."""
    lats, lons = np.asarray(lats), np.asarray(lons)
    out = np.zeros(lats.shape, dtype=bool)
    for la0, la1, lo0, lo1 in config.OPERA_EXCLUDE:
        out |= (lats >= la0) & (lats <= la1) & (lons >= lo0) & (lons <= lo1)
    return out


def update(state_dir: str, tiles: list[Tile], now: dt.datetime | None = None,
           backfill_hours: int = BACKFILL_HOURS, max_seconds: float = 900, workers: int = 4) -> tuple[Store, dict]:
    """Fetch and sample the missing hours of the last `backfill_hours`; prune; save. -> (store, report)."""
    t_start = time.time()
    now = now or dt.datetime.now(dt.timezone.utc)
    now_ts = int(now.timestamp())
    points, lats, lons = sampled_points(tiles)
    path = store_path(state_dir)
    st = Store.load(path, points)
    pruned = st.prune(now_ts)
    if not points or not (opera.pixel_of(lats, lons)[0] >= 0).any():
        return st, {"wanted": 0, "detail": "no point inside the composite"}
    last = now_ts - now_ts % H
    wanted = [last - k * H for k in range(backfill_hours, -1, -1)]
    have = set(int(t) for t in st.times)
    todo = [t for t in wanted if t not in have]
    urls = opera.available_hours(todo) if todo else {}
    sampler = Sampler(lats, lons)
    pmask = pixel_clutter_mask(st)
    got, nbytes, failed = 0, 0, []
    order = sorted(urls)
    new_t, new_v, new_n, new_i = [], [], [], []

    def fetch(t):
        return t, http_get(urls[t], timeout=90)

    # Downloads in parallel (bounded), decoding and sampling one file at a time: memory stays at
    # a few files of ~2 MB plus one window of ~0.8 M pixels.
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for k in range(0, len(order), workers * 2):
            if time.time() - t_start > max_seconds:
                log.warning("obs: time budget reached, %d hours left for the next run", len(order) - k)
                break
            for fut in [ex.submit(fetch, t) for t in order[k:k + workers * 2]]:
                try:
                    t, raw = fut.result()
                    grid = opera.decode(raw, sampler.win)
                except Exception as e:  # noqa: BLE001 — one bad hour must not stop the rest
                    failed.append(str(e)[:80])
                    continue
                nbytes += len(raw)
                del raw
                v, nbm, bits = sampler.sample(grid, pmask)
                del grid
                new_t.append(t)
                new_v.append(v)
                new_n.append(nbm)
                new_i.append(bits)
    if new_t:
        got = st.merge(new_t, np.stack(new_v, axis=1), np.stack(new_n, axis=1), np.stack(new_i, axis=1))
    st.save(path)
    rep = {"wanted": len(todo), "available": len(urls), "added": got, "failed": len(failed),
           "clutter_pixels": int(pmask.sum()),
           "pruned": pruned, "mb": round(nbytes / 1e6, 1), "seconds": round(time.time() - t_start, 1)}
    if failed:
        rep["errors"] = failed[:3]
    return st, rep


def update_gauges(state_dir: str, now: dt.datetime, client=None) -> tuple[object | None, dict]:
    """Fetch the AEMET hourly observations, merge them into ``state/obs/gauges.npz``, prune, save.

    -> (store, report). Best effort: without a key, or if AEMET fails, (None, report) and the
    caller publishes radar only, exactly as before.
    """
    from .sources import aemet
    t0 = time.time()
    if client is None:
        key = aemet.api_key()
        if not key:
            return None, {"ok": False, "detail": "no AEMET_API_KEY: radar only"}
        client = aemet.Client(key)
    path = gauge_store_path(state_dir)
    gs = aemet.GaugeStore.load(path)
    # Hours kept by the 3-hourly collector (workflow «Gauges»), restored next to the store by Daily.
    collector = os.path.join(os.path.dirname(path), "gauges_collector.npz")
    collected = gs.merge_store(aemet.GaugeStore.load(collector)) if os.path.exists(collector) else 0
    try:
        h = aemet.fetch_hourly(client)
    except Exception as e:  # noqa: BLE001 — AEMET down or rate limited: radar only this run
        log.warning("obs: AEMET failed (%s), radar only", str(e)[:120])
        return None, {"ok": False, "detail": str(e)[:200], "requests": client.requests}
    filled = gs.merge(h)
    pruned = gs.prune(int(now.timestamp()))
    gs.save(path)
    rep = {"ok": True, "requests": client.requests, "seconds": round(time.time() - t0, 1),
           "fetched_hours": int(len(h.times)), "filled": filled, "from_collector": collected, "pruned_hours": pruned,
           "stored_hours": int(len(gs.times)), "stations": int(len(gs.ids)), "qc": h.stats}
    if len(h.times):
        rep["fetched_from"] = int(h.times[0])
        rep["fetched_until"] = int(h.times[-1])
    return gs, rep


def run(state_dir: str, site: str, tiles: list[Tile], only: set[str] | None = None,
        now: dt.datetime | None = None, gauges: bool = True, gauge_client=None, **kw) -> dict:
    """Update and publish. If the download fails, the stored hours are still published (the site
    is rebuilt from scratch on every run). `ok` = files written and data at most 6 h old.

    With `gauges` (default) the AEMET rain gauges are fetched and merged (best effort): the result
    is in ``rep["gauges"]``; any failure there leaves the radar-only output of before."""
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        st, rep = update(state_dir, tiles, now=now, **kw)
    except Exception as e:  # noqa: BLE001
        log.exception("obs: update failed, publishing the stored hours")
        st = Store.load(store_path(state_dir), sampled_points(tiles)[0])
        rep = {"error": str(e)[:200]}
    gs, grep = (None, {"ok": False, "detail": "disabled"})
    if gauges:
        try:
            gs, grep = update_gauges(state_dir, now, client=gauge_client)
        except Exception as e:  # noqa: BLE001
            log.exception("obs: gauges failed, radar only")
            gs, grep = None, {"ok": False, "detail": str(e)[:200]}
    try:
        pub = publish(st, tiles, site, only=only, now=now, gauges=gs)
    except Exception as e:  # noqa: BLE001 — a merge bug must not cost the radar output
        if gs is None:
            raise
        log.exception("obs: gauge merge failed, publishing radar only")
        grep = {**grep, "ok": False, "detail": f"merge failed: {str(e)[:150]}"}
        pub = publish(st, tiles, site, only=only, now=now)
    grep.update(pub.pop("gauges", {}))
    rep.update(pub)
    rep["gauges"] = grep
    until = rep.get("obs_until")
    rep["ok"] = bool(rep.get("files")) and until is not None and now.timestamp() - until <= 6 * H
    return rep


def main(argv=None) -> int:
    from .build_tiles import load_tiles
    ap = argparse.ArgumentParser(description="Observed rain from OPERA (contract §8)")
    ap.add_argument("--site", default="site/v1")
    ap.add_argument("--state", default="state")
    ap.add_argument("--tiles", default="")
    ap.add_argument("--backfill-hours", type=int, default=BACKFILL_HOURS)
    ap.add_argument("--max-minutes", type=float, default=60)
    ap.add_argument("--no-gauges", action="store_true", help="radar only (no AEMET)")
    ap.add_argument("--validate-days", type=int, default=0,
                    help="also check radar vs AEMET daily gauge totals over the last N days (validation)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tiles = [Tile.from_id(t) for t in a.tiles.split(",")] if a.tiles else load_tiles()
    from .official import load_zones
    from .zones import assign
    zmap = assign(tiles, load_zones())          # published points, as in daily.py
    land = {pid for tl in tiles for pid, z in zip(tl.point_ids(), zmap[tl.id]) if z}
    rep = run(a.state, a.site, tiles, only=land, backfill_hours=a.backfill_hours,
              max_seconds=a.max_minutes * 60, gauges=not a.no_gauges)
    print(json.dumps(rep, indent=1, default=str))
    if a.validate_days:
        from .gauge_validation import validate
        print(json.dumps(validate(a.state, a.validate_days), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
