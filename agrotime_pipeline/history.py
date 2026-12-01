"""Daily history per tile: ``hist/{tile}/{year}.json`` (docs/data-schema.md §4).

Sources, by rank (a better one always replaces a worse one, never the reverse):

    ifs (0)  — first 24 h of our own ECMWF 00z run, appended daily by the forecast pipeline
    era5t (1) — provisional ERA5, ~6–8 days behind real time
    era5 (2)  — final ERA5, published monthly ~2–3 months behind

Each day is a civil day of **Europe/Madrid** (23, 24 or 25 hours). Hourly inputs are kept in
physical units with a common convention (``HOURLY_FIELDS``): instantaneous fields at the time
stamp, accumulated/mean fields over the hour *ending* at the stamp. The local day D therefore
uses instantaneous stamps in [D 00:00, D+1 00:00) and accumulation stamps in (D 00:00, D+1 00:00].

Public API
----------
- ``aggregate_day(day, times, hourly, lats, elev, max_missing=0)`` → daily physical values.
- ``backfill(year, start, end, tiles, out_dir, ...)`` → fills from ERA5/ERA5T (initial load).
- ``update(out_dir, tiles, ...)`` → daily: replaces ``ifs`` days (and missing ones) with ERA5T
  as soon as it arrives, and ``era5t`` days with final ERA5.
- ``append_ifs(day, times, hourly_by_point, out_dir, elev_by_point=None)`` → adds one ``ifs`` day.
- ``read_tile_year`` / ``write_tile_year`` / ``merge_days`` → file I/O and idempotent merge.

Initial load (1 January → today) — sizing, measured 2026-12-01
---------------------------------------------------------------
Hourly, not 3-hourly. ``total_precipitation`` and ``surface_solar_radiation_downwards`` are
1-hour accumulations, so they must be read every hour anyway; 3-hourly sampling would only
save the 6 instantaneous variables (192 → 96 chunks/day, ×2), at the cost of biased tx/tn
(peaks fall between samples, ~0.5–1 °C) and of the hour counts (``wet``, ``rh90``), which need
hourly data. The budget below fits comfortably with hourly reads, so we keep full fidelity.

Per local day: 8 variables × 25 hourly chunks = 200 chunks. Thanks to partial blosc reads
(see ``sources/era5.py``) each chunk costs ~0.23 MB in 2 Range requests instead of ~2 MB
(the 2 blosc blocks holding rows 27.5–48° N): **≈ 46 MB downloaded per day of data**,
independent of the number of tiles (whole latitude rows are read). Nothing global is written
to disk: the only disk use is the output JSON (≈ 0.1–0.15 MB per tile-year), so the 14 GB
runner disk is irrelevant.

Measured 2026-12-01 on a home connection (≈ 6–7 MB/s sustained):
  2 days ERA5T (20–21 Nov), 2 tiles, 48 threads: 91 MB, 787 requests, 10.7 s → 5.4 s/day;
  4 days ERA5 (1–4 Jul), 48 threads: 185 MB, 34 s; 96 threads: 28 s → 7 s/day.
Time is bandwidth-bound (CPU < 1 s/day). 2026-01-01 → 2026-11-23 (327 days) ≈ 15 GB:
~40 min at home speed; on a GitHub runner (Azure ↔ Google Cloud, typically ≥ 50 MB/s)
expect ~1–2 s/day, i.e. 10–20 min. **One 6-hour job is enough with a wide margin**, also
for a whole extra year (≈ 17 GB). Still, the work is resumable and splittable:

- ``backfill`` skips days already present in *every* tile with a source at least as good
  as the one available (the output files are the progress record), works in batches of
  ``batch_days`` days, flushes to disk every ``flush_days`` days and stops cleanly when
  ``max_seconds`` is reached. Re-running the same command resumes where it stopped.
- To split across jobs, give each job a date range (``--start/--end``), e.g. monthly, and
  either run them sequentially on the same ``out_dir`` (cache/artifact between jobs) or in
  parallel into separate directories and ``merge`` them (the merge is idempotent and
  rank-aware, so overlapping ranges are harmless).

CLI::

    python -m agrotime_pipeline.history backfill --year 2026 --start 2026-01-01 --end 2026-11-30 \\
        --out data/v1/hist --tiles-file data/v1/index/meta.json --max-minutes 330
    python -m agrotime_pipeline.history update --out data/v1/hist --tiles-file data/v1/index/meta.json
    python -m agrotime_pipeline.history merge --out data/v1/hist part1/hist part2/hist
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping
from zoneinfo import ZoneInfo

import numpy as np

from . import et0 as et0mod
from .tiles import LAND_THRESHOLD, Tile, candidate_tiles, round_tenths

log = logging.getLogger("agrotime")

TZ = ZoneInfo("Europe/Madrid")
VERSION = 1
NPTS = 25

# Daily fields of the contract, in file order, with the multiplier to the stored integer.
DAILY_FIELDS = ["tx", "tn", "tm", "td", "pr", "rad", "ws", "wet", "rh90", "sktn", "et0", "sm"]
SCALE = {"tx": 10, "tn": 10, "tm": 10, "td": 10, "pr": 10, "rad": 100, "ws": 10,
         "wet": 1, "rh90": 1, "sktn": 10, "et0": 100, "sm": 1000}
SRC_RANK = {"ifs": 0, "era5t": 1, "era5": 2}

# Hourly inputs (physical units):
#   t, td, skt: °C (instantaneous)      ws10: m/s at 10 m (instantaneous)
#   sm1: m³/m³ layer 0–7 cm (instant)   pr: mm in the hour ending at the stamp
#   rad: W/m² mean over the hour ending at the stamp
HOURLY_FIELDS = ["t", "td", "pr", "rad", "ws10", "skt", "sm1"]
ACCUM_FIELDS = {"pr", "rad"}

WET_RH = 90.0
WET_RAIN_MM = 0.2


# ------------------------------------------------------------------ time helpers
def local_window(day: dt.date) -> tuple[int, int]:
    """UNIX seconds of local midnight of `day` and of the next day (Europe/Madrid)."""
    a = dt.datetime.combine(day, dt.time(), tzinfo=TZ)
    b = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(), tzinfo=TZ)
    return int(a.timestamp()), int(b.timestamp())


def local_noon(day: dt.date) -> int:
    return int(dt.datetime.combine(day, dt.time(12), tzinfo=TZ).timestamp())


def daterange(a: dt.date, b: dt.date) -> list[dt.date]:
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def hours_for_days(days: list[dt.date]) -> list[int]:
    """All hourly UNIX stamps needed for a contiguous list of local days (inclusive ends)."""
    s, _ = local_window(days[0])
    _, e = local_window(days[-1])
    return list(range(s, e + 1, 3600))


# ------------------------------------------------------------------ aggregation
def _rh(t, td):
    return 100.0 * et0mod.sat_vp(td) / et0mod.sat_vp(t)


def _scaled(x: np.ndarray, scale: int) -> np.ndarray:
    """Physical -> scaled integer (half away from zero), NaN preserved (as float array)."""
    y = np.asarray(x, dtype=float) * scale
    return np.where(np.isfinite(y), np.sign(y) * np.floor(np.abs(y) + 0.5), np.nan)


def aggregate_day(day: dt.date, times: np.ndarray, hourly: Mapping[str, np.ndarray],
                  lats: np.ndarray, elev: np.ndarray, max_missing: int = 0) -> dict[str, np.ndarray]:
    """Daily values in physical units for one local day.

    times: (nt,) UNIX seconds of the hourly stamps. hourly: {name: (npts, nt)} with the
    ``HOURLY_FIELDS`` convention; NaN = missing. lats, elev: (npts,).
    ``max_missing``: hours that may be absent from the window (0 for ERA5; the IFS day may
    lack the first local hour(s)). With more missing hours a field is NaN.

    Returns {field: (npts,) float} with tx, tn, tm, td (°C), pr (mm), rad (MJ/m²),
    ws (m/s at 2 m), wet, rh90 (h), sktn (°C), et0 (mm), sm (m³/m³).
    """
    times = np.asarray(times, dtype=np.int64)
    s, e = local_window(day)
    n = (e - s) // 3600
    inst_idx = _positions(times, range(s, e, 3600))
    acc_idx = _positions(times, range(s + 3600, e + 1, 3600))
    npts = len(lats)

    def take(name, idx):
        arr = hourly.get(name)
        if arr is None:
            return np.full((npts, n), np.nan)
        arr = np.asarray(arr, dtype=float)
        out = np.full((npts, n), np.nan)
        ok = idx >= 0
        out[:, ok] = arr[:, idx[ok]]
        return out

    def enough(a):
        return np.isfinite(a).sum(axis=1) >= n - max_missing

    with np.errstate(all="ignore"):
        t = take("t", inst_idx)
        td = take("td", inst_idx)
        skt = take("skt", inst_idx)
        ws10 = take("ws10", inst_idx)
        pr = np.maximum(take("pr", acc_idx), 0.0)
        rad = np.maximum(take("rad", acc_idx), 0.0)

        def nan_or(f, a):
            r = np.full(npts, np.nan)
            ok = enough(a)
            if ok.any():
                r[ok] = f(a[ok], axis=1)
            return r

        out = {
            "tx": nan_or(np.nanmax, t),
            "tn": nan_or(np.nanmin, t),
            "tm": nan_or(np.nanmean, t),
            "td": nan_or(np.nanmean, td),
            "pr": nan_or(np.nansum, pr),
            "rad": nan_or(np.nansum, rad) * 3600 / 1e6,
            "ws": et0mod.wind_2m(nan_or(np.nanmean, ws10), 10.0),
            "sktn": nan_or(np.nanmin, skt),
        }
        rh = _rh(t, td)
        humid = rh >= WET_RH
        rainy = pr > WET_RAIN_MM
        wet_known = np.isfinite(rh) | np.isfinite(pr)
        out["wet"] = np.where(enough(np.where(wet_known, 0.0, np.nan)),
                              ((humid | rainy) & wet_known).sum(axis=1), np.nan)
        out["rh90"] = np.where(enough(rh), humid.sum(axis=1), np.nan)

        noon = _positions(times, [local_noon(day)])[0]
        sm = hourly.get("sm1")
        out["sm"] = (np.asarray(sm, dtype=float)[:, noon] if (sm is not None and noon >= 0)
                     else np.full(npts, np.nan))

        doy = day.timetuple().tm_yday
        out["et0"] = et0mod.et0_daily(out["tx"], out["tn"], out["rad"], out["ws"],
                                      np.asarray(lats, dtype=float), doy,
                                      np.nan_to_num(np.asarray(elev, dtype=float), nan=0.0),
                                      tdew=out["td"])
    return out


def _positions(times: np.ndarray, wanted: Iterable[int]) -> np.ndarray:
    """Index of each wanted stamp in `times` (sorted or not), -1 if absent."""
    lookup = {int(v): i for i, v in enumerate(times)}
    return np.array([lookup.get(int(w), -1) for w in wanted], dtype=int)


def scale_day(daily: Mapping[str, np.ndarray]) -> np.ndarray:
    """{field: (npts,) physical} -> (npts, 12) scaled integers as float (NaN = null)."""
    return np.stack([_scaled(daily[f], SCALE[f]) for f in DAILY_FIELDS], axis=1)


# ------------------------------------------------------------------ files
@dataclass
class TileYear:
    tile: str
    year: int
    days: dict[dt.date, tuple[str | None, np.ndarray]] = field(default_factory=dict)  # (src, (25, 12))

    def to_json(self) -> dict:
        if not self.days:
            raise ValueError("empty tile-year")
        first, last = min(self.days), max(self.days)
        dates = daterange(first, last)
        nd = len(dates)
        cube = np.full((NPTS, len(DAILY_FIELDS), nd), np.nan)
        src: list[str | None] = []
        for d_i, d in enumerate(dates):
            rec = self.days.get(d)
            if rec is None:
                src.append(None)
                continue
            src.append(rec[0])
            cube[:, :, d_i] = rec[1]
        p = []
        for k in range(NPTS):
            p.append({f: [None if not math.isfinite(v) else int(v) for v in cube[k, fi].tolist()]
                      for fi, f in enumerate(DAILY_FIELDS)})
        return {"v": VERSION, "tile": self.tile, "year": self.year, "first": first.isoformat(),
                "last": last.isoformat(), "src": src, "p": p}

    @classmethod
    def from_json(cls, obj: dict) -> "TileYear":
        first = dt.date.fromisoformat(obj["first"])
        ty = cls(obj["tile"], int(obj["year"]))
        src = obj["src"]
        nd = len(src)
        cube = np.full((NPTS, len(DAILY_FIELDS), nd), np.nan)
        for k, pt in enumerate(obj["p"][:NPTS]):
            for fi, f in enumerate(DAILY_FIELDS):
                vals = pt.get(f)
                if vals is not None:
                    cube[k, fi, :] = [np.nan if v is None else v for v in vals[:nd]]
        for i, s in enumerate(src):
            if s is not None:
                ty.days[first + dt.timedelta(days=i)] = (s, cube[:, :, i].copy())
        return ty


def tile_path(out_dir: str | os.PathLike, tile: str, year: int) -> Path:
    return Path(out_dir) / tile / f"{year}.json"


def read_tile_year(out_dir, tile: str, year: int) -> TileYear | None:
    p = tile_path(out_dir, tile, year)
    if not p.exists():
        return None
    with open(p) as fh:
        return TileYear.from_json(json.load(fh))


def write_tile_year(out_dir, ty: TileYear) -> Path:
    p = tile_path(out_dir, ty.tile, ty.year)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as fh:
        json.dump(ty.to_json(), fh, separators=(",", ":"), allow_nan=False)
    os.replace(tmp, p)
    return p


def merge_into(ty: TileYear, days: Mapping[dt.date, tuple[str, np.ndarray]]) -> int:
    """Merge days into a TileYear in place; a day is replaced only by an equal or better source.

    Idempotent: merging the same days again leaves the result unchanged. Returns days changed.
    """
    changed = 0
    for d, (src, vals) in days.items():
        if d.year != ty.year:
            continue
        cur = ty.days.get(d)
        if cur is not None and SRC_RANK.get(cur[0], -1) > SRC_RANK[src]:
            continue
        if cur is not None and cur[0] == src and np.array_equal(cur[1], vals, equal_nan=True):
            continue
        ty.days[d] = (src, np.array(vals, dtype=float))
        changed += 1
    return changed


def merge_days(out_dir, tile: str, days: Mapping[dt.date, tuple[str, np.ndarray]]) -> list[Path]:
    """Read, merge and write every year file touched by `days` (only if something changed)."""
    written = []
    for year in sorted({d.year for d in days}):
        ty = read_tile_year(out_dir, tile, year) or TileYear(tile, year)
        if merge_into(ty, {d: v for d, v in days.items() if d.year == year}):
            written.append(write_tile_year(out_dir, ty))
    return written


def merge_dirs(out_dir, sources: list[str]) -> int:
    """Merge whole hist directories (parallel partial loads) into out_dir."""
    n = 0
    for src_dir in sources:
        for p in sorted(Path(src_dir).glob("*/*.json")):
            with open(p) as fh:
                ty = TileYear.from_json(json.load(fh))
            n += len(merge_days(out_dir, ty.tile, ty.days))
    return n


# ------------------------------------------------------------------ points
@dataclass
class PointSet:
    tiles: list[Tile]
    lats: np.ndarray          # (ntiles*25,)
    lons: np.ndarray

    @classmethod
    def of(cls, tiles: Iterable[Tile | str]) -> "PointSet":
        ts = [t if isinstance(t, Tile) else Tile.from_id(t) for t in tiles]
        ts = sorted(set(ts))
        lats = np.concatenate([t.lats() for t in ts]) if ts else np.zeros(0)
        lons = np.concatenate([t.lons() for t in ts]) if ts else np.zeros(0)
        return cls(ts, lats, lons)

    def tile_slice(self, i: int) -> slice:
        return slice(i * NPTS, (i + 1) * NPTS)


def _era5_hourly(raw: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """ARCO-ERA5 raw units -> HOURLY_FIELDS convention."""
    return {
        "t": raw["t2m"] - 273.15,
        "td": raw["d2m"] - 273.15,
        "skt": raw["skt"] - 273.15,
        "pr": raw["tp"] * 1000.0,
        "rad": raw["ssrd"] / 3600.0,
        "ws10": np.hypot(raw["u10"], raw["v10"]),
        "sm1": raw["swvl1"],
    }


def _complete_hours(raw: Mapping[str, np.ndarray]) -> np.ndarray:
    """(nt,) bool: every variable has data for that hour (a failed chunk is all-NaN)."""
    ok = None
    for arr in raw.values():
        col = np.isfinite(arr).any(axis=0)
        ok = col if ok is None else ok & col
    return ok


# ------------------------------------------------------------------ ERA5 loads
def _existing_ranks(out_dir, tiles: list[Tile], years: Iterable[int]) -> dict[dt.date, int]:
    """For each date, the worst source rank across tiles (-1 if some tile lacks it)."""
    worst: dict[dt.date, int] = {}
    seen: dict[dt.date, int] = {}
    for t in tiles:
        for y in years:
            ty = read_tile_year(out_dir, t.id, y)
            if ty is None:
                continue
            for d, (src, _) in ty.days.items():
                r = SRC_RANK.get(src, -1)
                worst[d] = min(worst.get(d, 99), r)
                seen[d] = seen.get(d, 0) + 1
    n = len(tiles)
    return {d: (worst[d] if seen[d] == n else -1) for d in worst}


def _fill_days(days: list[dt.date], points: PointSet, out_dir, store, batch_days: int,
               flush_days: int, deadline: float | None, stats: dict) -> list[dt.date]:
    """Download, aggregate and write the given local days. Returns the days written."""
    from .sources.era5 import VARIABLES, Bilinear, hour_index

    interp = Bilinear.for_points(points.lats, points.lons)
    elev = stats.get("_elev")
    if elev is None:
        elev = store.static("geopotential_at_surface", interp) / 9.80665
        stats["_elev"] = elev
    variables = list(VARIABLES)
    pending: dict[str, dict[dt.date, tuple[str, np.ndarray]]] = {}
    done: list[dt.date] = []
    unflushed = 0

    def flush():
        nonlocal unflushed
        for tid, dd in pending.items():
            merge_days(out_dir, tid, dd)
        pending.clear()
        unflushed = 0

    # contiguous runs, cut into batches
    batches: list[list[dt.date]] = []
    for d in sorted(days):
        if batches and (d - batches[-1][-1]).days == 1 and len(batches[-1]) < batch_days:
            batches[-1].append(d)
        else:
            batches.append([d])

    for batch in batches:
        if deadline is not None and time.time() > deadline:
            log.info("history: time budget reached; stopping before %s", batch[0])
            stats["stopped_early"] = True
            break
        t0 = time.time()
        b0 = store.bytes
        stamps = hours_for_days(batch)
        raw = store.fetch([hour_index(s) for s in stamps], variables, interp)
        ok_hours = _complete_hours(raw)
        hourly = _era5_hourly(raw)
        times = np.array(stamps, dtype=np.int64)
        for d in batch:
            s, e = local_window(d)
            need = (times >= s) & (times <= e)
            if not ok_hours[need].all():
                log.warning("history: %s incomplete (failed chunks); will retry next run", d)
                stats["failed_days"] = stats.get("failed_days", 0) + 1
                continue
            src = store.source_for(d)
            sel = np.nonzero(need)[0]
            sub = {k: v[:, sel] for k, v in hourly.items()}
            daily = aggregate_day(d, times[sel], sub, points.lats, elev)
            scaled = scale_day(daily)
            for i, t in enumerate(points.tiles):
                pending.setdefault(t.id, {})[d] = (src, scaled[points.tile_slice(i)])
            done.append(d)
            unflushed += 1
        dt_s = time.time() - t0
        stats["seconds"] = stats.get("seconds", 0.0) + dt_s
        stats["days"] = stats.get("days", 0) + len(batch)
        log.info("history: %s → %s  %.1f s, %.1f MB", batch[0], batch[-1], dt_s, (store.bytes - b0) / 1e6)
        if unflushed >= flush_days:
            flush()
    flush()
    stats["mb"] = store.bytes / 1e6
    stats["requests"] = store.requests
    return done


def backfill(year: int, start: dt.date, end: dt.date, tiles: Iterable[Tile | str], out_dir,
             store=None, batch_days: int = 2, flush_days: int = 14,
             max_seconds: float | None = None, force: bool = False) -> dict:
    """Fill local days [start, end] ∩ `year` from ERA5/ERA5T into out_dir/{tile}/{year}.json.

    ``src`` is ``era5`` if the day ≤ ``valid_time_stop``, else ``era5t``; days beyond
    ``valid_time_stop_era5t`` are skipped. Resumable: days already present in every tile with
    an equal or better source are skipped (``force`` re-downloads them). Stops cleanly after
    ``max_seconds``. Returns stats {days_done, mb, seconds, requests, until, stopped_early}.
    """
    from .sources.era5 import Era5Store

    store = store or Era5Store()
    info = store.info()
    points = PointSet.of(tiles)
    start = max(start, dt.date(year, 1, 1))
    end = min(end, dt.date(year, 12, 31), info.valid_time_stop_era5t)
    stats: dict = {"days_done": 0, "until": None, "stopped_early": False}
    if start > end or not points.tiles:
        return stats
    have = {} if force else _existing_ranks(out_dir, points.tiles, [year])
    todo = [d for d in daterange(start, end)
            if have.get(d, -1) < SRC_RANK[store.source_for(d)]]
    log.info("history backfill %s: %d of %d days to do, %d tiles", year, len(todo),
             (end - start).days + 1, len(points.tiles))
    deadline = time.time() + max_seconds if max_seconds else None
    done = _fill_days(todo, points, out_dir, store, batch_days, flush_days, deadline, stats)
    stats["days_done"] = len(done)
    stats["until"] = max(done).isoformat() if done else None
    stats.pop("_elev", None)
    return stats


def update(out_dir, tiles: Iterable[Tile | str], today: dt.date | None = None, store=None,
           upgrade_era5: bool = True, max_days: int = 45, max_seconds: float | None = None) -> dict:
    """Daily maintenance: replace ``ifs`` (or missing) days with ERA5T as soon as it covers
    them, and ``era5t`` days with final ERA5. Looks back over the current year (and the previous
    one in January). At most ``max_days`` days per run, newest replacements first."""
    from .sources.era5 import Era5Store

    store = store or Era5Store()
    info = store.info()
    today = today or dt.datetime.now(TZ).date()
    points = PointSet.of(tiles)
    years = sorted({today.year, (today - dt.timedelta(days=45)).year})
    have = _existing_ranks(out_dir, points.tiles, years)
    present = sorted(d for d in have)
    stats: dict = {"days_done": 0, "until": None, "stopped_early": False}
    if not present:
        log.info("history update: no history yet; run backfill first")
        return stats
    lo = present[0]
    recent, upgrades = [], []
    for d in daterange(lo, min(info.valid_time_stop_era5t, today)):
        cur = have.get(d, -1)
        best = SRC_RANK[store.source_for(d)]
        if cur < SRC_RANK["era5t"]:
            recent.append(d)
        elif upgrade_era5 and cur < best:
            upgrades.append(d)
    todo = (sorted(recent, reverse=True) + upgrades)[:max_days]
    log.info("history update: %d ifs/missing, %d era5t→era5 pending; doing %d", len(recent),
             len(upgrades), len(todo))
    deadline = time.time() + max_seconds if max_seconds else None
    done = _fill_days(todo, points, out_dir, store, 2, 14, deadline, stats)
    stats["days_done"] = len(done)
    stats["until"] = max(done).isoformat() if done else None
    stats.pop("_elev", None)
    return stats


def append_ifs(day: dt.date, times: np.ndarray, hourly_by_point: Mapping[str, Mapping[str, np.ndarray]],
               out_dir, elev_by_point: Mapping[str, float] | None = None, max_missing: int = 3,
               store=None) -> list[str]:
    """Append one local day computed from our ECMWF 00z run, marked ``src="ifs"``.

    times: (nt,) UNIX seconds of the hourly stamps (ideally covering the local day:
    local midnight → next local midnight, 24–26 stamps). hourly_by_point: {point_id: {name:
    (nt,) array}} with names t, td, skt (°C), pr (mm in the hour ending at the stamp),
    rad (W/m² mean of the hour ending at the stamp), ws10 (m/s at 10 m), sm1 (m³/m³, 0–7 cm).
    A 00z run's steps 0–24 lack the first 1–2 local hours (night): with ``max_missing=3`` they
    are tolerated (stats over the available hours; pr/rad summed as available).
    elev_by_point: model elevation (m) for the ET0 pressure term; if None, ERA5 orography.

    Never overwrites ``era5``/``era5t`` days; a later ``update`` replaces this day with ERA5T.
    Returns the tile ids written.
    """
    times = np.asarray(times, dtype=np.int64)
    by_tile: dict[Tile, list[str]] = {}
    for pid in hourly_by_point:
        a, b = pid.split("_")
        lat_t, lon_t = round_tenths(float(a)), round_tenths(float(b))
        by_tile.setdefault(Tile.containing_tenths(lat_t, lon_t), []).append(pid)
    points = PointSet.of(by_tile)
    ids = [pid for t in points.tiles for pid in t.point_ids()]
    nt = len(times)
    hourly = {name: np.full((len(ids), nt), np.nan) for name in HOURLY_FIELDS}
    for i, pid in enumerate(ids):
        rec = hourly_by_point.get(pid)
        if rec is None:
            continue
        for name in HOURLY_FIELDS:
            if name in rec and rec[name] is not None:
                hourly[name][i] = np.asarray(rec[name], dtype=float)
    if elev_by_point is not None:
        elev = np.array([elev_by_point.get(pid, np.nan) for pid in ids], dtype=float)
    else:
        from .sources.era5 import Bilinear, Era5Store
        store = store or Era5Store()
        elev = store.static("geopotential_at_surface", Bilinear.for_points(points.lats, points.lons)) / 9.80665
    daily = aggregate_day(day, times, hourly, points.lats, elev, max_missing=max_missing)
    scaled = scale_day(daily)
    written = []
    for i, t in enumerate(points.tiles):
        if merge_days(out_dir, t.id, {day: ("ifs", scaled[points.tile_slice(i)])}):
            written.append(t.id)
    return written


# ------------------------------------------------------------------ CLI
def _load_tiles(args, store) -> list[Tile]:
    if args.tiles:
        return [Tile.from_id(x) for x in args.tiles.split(",")]
    if args.tiles_file:
        with open(args.tiles_file) as fh:
            obj = json.load(fh)
        ids = obj["tiles"] if isinstance(obj, dict) else obj
        return [Tile.from_id(x) for x in ids]
    # Fallback: ERA5 land-sea mask (bilinear) on the candidate tiles.
    from .sources.era5 import Bilinear
    cands = candidate_tiles()
    ps = PointSet.of(cands)
    lsm = store.static("land_sea_mask", Bilinear.for_points(ps.lats, ps.lons))
    return [t for i, t in enumerate(ps.tiles) if np.nanmax(lsm[ps.tile_slice(i)]) >= LAND_THRESHOLD]


def main(argv=None) -> int:
    from .sources.era5 import Era5Store

    ap = argparse.ArgumentParser(prog="agrotime_pipeline.history")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("backfill", "update"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", required=True)
        sp.add_argument("--tiles", help="comma-separated tile ids")
        sp.add_argument("--tiles-file", help="meta.json (key 'tiles') or a JSON list of tile ids")
        sp.add_argument("--max-minutes", type=float, default=None)
        sp.add_argument("--workers", type=int, default=48)
        if name == "backfill":
            sp.add_argument("--year", type=int, required=True)
            sp.add_argument("--start", type=dt.date.fromisoformat, required=True)
            sp.add_argument("--end", type=dt.date.fromisoformat, required=True)
            sp.add_argument("--force", action="store_true")
        else:
            sp.add_argument("--max-days", type=int, default=45)
            sp.add_argument("--no-upgrade", action="store_true")
    mp = sub.add_parser("merge")
    mp.add_argument("--out", required=True)
    mp.add_argument("dirs", nargs="+")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    if args.cmd == "merge":
        print(json.dumps({"files_written": merge_dirs(args.out, args.dirs)}))
        return 0
    store = Era5Store(workers=args.workers)
    tiles = _load_tiles(args, store)
    secs = args.max_minutes * 60 if args.max_minutes else None
    if args.cmd == "backfill":
        stats = backfill(args.year, args.start, args.end, tiles, args.out, store=store,
                         max_seconds=secs, force=args.force)
    else:
        stats = update(args.out, tiles, store=store, upgrade_era5=not args.no_upgrade,
                       max_days=args.max_days, max_seconds=secs)
    stats["tiles"] = len(tiles)
    print(json.dumps(stats, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
