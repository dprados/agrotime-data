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


def publish(st: Store, tiles: list[Tile], site: str, only: set[str] | None = None,
            now: dt.datetime | None = None) -> dict:
    """Write `obs/{tile}.json` for every tile with a published point. Returns a summary."""
    now = now or dt.datetime.now(dt.timezone.utc)
    if not len(st.times):
        return {"files": 0, "obs_until": None}
    v, covered, clutter = final_series(st)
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
    n_files = n_pub = n_cov = 0
    sizes = []
    for tile in tiles:
        pts = []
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
            pts.append({"covered": True, "h": _tenths(hv[i]), "d": _tenths(dv[i])})
        if all(p is None for p in pts):
            continue
        doc = {"v": config.SCHEMA_VERSION, "tile": tile.id, "generated": gen, "source": SOURCE,
               "attribution": config.OPERA_ATTRIBUTION, "obs_until": obs_until,
               "d_last": d_last.isoformat(), "p": pts}
        path = out / f"{tile.id}.json"
        with open(path, "w") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        sizes.append(path.stat().st_size)
        n_files += 1
    return {"files": n_files, "points": n_pub, "covered": n_cov, "clutter": int(clutter.sum()),
            "obs_until": obs_until, "d_last": d_last.isoformat(), "hours_stored": int(len(st.times)),
            "kb_total": round(sum(sizes) / 1024, 1), "kb_median": round(float(np.median(sizes)) / 1024, 2) if sizes else 0}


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


def run(state_dir: str, site: str, tiles: list[Tile], only: set[str] | None = None,
        now: dt.datetime | None = None, **kw) -> dict:
    """Update and publish. If the download fails, the stored hours are still published (the site
    is rebuilt from scratch on every run). `ok` = files written and data at most 6 h old."""
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        st, rep = update(state_dir, tiles, now=now, **kw)
    except Exception as e:  # noqa: BLE001
        log.exception("obs: update failed, publishing the stored hours")
        st = Store.load(store_path(state_dir), sampled_points(tiles)[0])
        rep = {"error": str(e)[:200]}
    rep.update(publish(st, tiles, site, only=only, now=now))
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
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tiles = [Tile.from_id(t) for t in a.tiles.split(",")] if a.tiles else load_tiles()
    from .official import load_zones
    from .zones import assign
    zmap = assign(tiles, load_zones())          # published points, as in daily.py
    land = {pid for tl in tiles for pid, z in zip(tl.point_ids(), zmap[tl.id]) if z}
    rep = run(a.state, a.site, tiles, only=land, backfill_hours=a.backfill_hours,
              max_seconds=a.max_minutes * 60)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
