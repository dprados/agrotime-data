"""ECMWF IFS 0.1° open data (CC BY 4.0): every field the app needs, 0–360 h.

Only the needed GRIB messages are fetched with HTTP byte ranges from the `.index`
sidecar. Each global field (~26 MB decoded) is reduced to the coverage points at once.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .. import config
from .base import SourceStatus, decode_grib, http_exists, http_get, log
from .points import Extractor, PointData, stack


def _url(mirror: str, run: dt.datetime, step: int, ext: str) -> str:
    d, hh = run.strftime("%Y%m%d"), run.strftime("%H")
    return f"{mirror}/{d}/{hh}z/ifs/{config.ECMWF_RESOL}/oper/{d}{hh}0000-{step}h-oper-fc-sfc.{ext}"


def find_runs(now: dt.datetime) -> tuple[dt.datetime, list[str]] | None:
    """Newest 00z/12z run whose last step (360 h) is published, with every mirror that has it (preferred first)."""
    base = now.replace(minute=0, second=0, microsecond=0, hour=12 if now.hour >= 12 else 0)
    for k in range(4):
        run = base - dt.timedelta(hours=12 * k)
        mirrors = [m for m in config.ECMWF_MIRRORS if http_exists(_url(m, run, 360, "index"))]
        if mirrors:
            return run, mirrors
    return None


def find_run(now: dt.datetime) -> tuple[dt.datetime, str] | None:
    found = find_runs(now)
    return (found[0], found[1][0]) if found else None


def parse_index(text: str) -> dict[tuple[str, int | None], tuple[int, int]]:
    """ECMWF `.index` (JSON lines) -> {(param, level|None): (first_byte, last_byte)}."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        e = json.loads(line)
        lev = e.get("levelist")
        key = (e["param"], int(lev) if lev not in (None, "") else None)
        out[key] = (int(e["_offset"]), int(e["_offset"]) + int(e["_length"]) - 1)
    return out


def _lookup(idx: dict, param: str, level: int | None):
    for name in config.ECMWF_ALIASES.get(param, (param,)):
        if (name, level) in idx:
            return idx[(name, level)]
    return None


def fetch(lats: np.ndarray, lons: np.ndarray, now: dt.datetime, workers: int = 12,
          steps: list[int] | None = None) -> tuple[PointData | None, SourceStatus]:
    t0 = time.time()
    found = find_runs(now)
    if found is None:
        return None, SourceStatus("ecmwf", False, time.time() - t0, "no complete 00z/12z run")
    run, mirrors = found
    # A mirror can start failing mid-download (S3 answered only 503 on 2026-12-03 21:37 UTC): try the next one.
    best: tuple[PointData | None, SourceStatus] | None = None
    for mirror in mirrors:
        try:
            result = _fetch_from(mirror, run, lats, lons, t0, workers, steps)
        except Exception as e:  # noqa: BLE001 — one dead mirror must not end the build
            log.warning("ECMWF mirror %s failed: %s", mirror, e)
            continue
        if result[1].ok:
            return result
        log.warning("ECMWF mirror %s incomplete (%s), trying the next one", mirror, result[1].detail)
        if best is None or (result[0] is not None and best[0] is None):
            best = result
    return best or (None, SourceStatus("ecmwf", False, time.time() - t0, "every mirror failed", 0,
                                       run.strftime("%Y-%m-%dT%HZ")))


def _fetch_from(mirror: str, run: dt.datetime, lats: np.ndarray, lons: np.ndarray, t0: float, workers: int,
                steps: list[int] | None) -> tuple[PointData | None, SourceStatus]:
    run_s = run.strftime("%Y-%m-%dT%HZ")
    steps = steps or config.ECMWF_STEPS
    log.info("ECMWF run %s from %s (%d steps)", run_s, mirror, len(steps))
    ext = Extractor(lats, lons)
    n = len(lats)

    indexes: dict[int, dict] = {}
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(http_get, _url(mirror, run, s, "index")): s for s in steps}
        for f in as_completed(futs):
            try:
                indexes[futs[f]] = parse_index(f.result().decode())
            except Exception as e:
                log.warning("ECMWF index %sh failed: %s", futs[f], e)
    # S3 answers "SlowDown" under load (2026-12-14): retry the missing indexes once, one by one.
    # Step 0 matters most: it carries the orography and land mask the history step needs.
    for s in [s for s in steps if s not in indexes]:
        time.sleep(3)
        try:
            indexes[s] = parse_index(http_get(_url(mirror, run, s, "index")).decode())
            log.info("ECMWF index %sh ok on retry", s)
        except Exception as e:
            log.warning("ECMWF index %sh failed again: %s", s, e)

    static: dict[str, np.ndarray] = {}
    nbytes = 0
    idx0 = indexes.get(0, {})
    for p, name in (("z", "elev"), ("lsm", "lsm")):
        r = _lookup(idx0, p, None)
        if r:
            data = http_get(_url(mirror, run, 0, "grib2"), r)
            nbytes += len(data)
            fld = decode_grib(data)
            v = ext(fld.grid, fld.values)
            static[name] = v / 9.80665 if p == "z" else v

    tasks = []
    for s in steps:
        idx = indexes.get(s)
        if not idx:
            continue
        for (param, level), name in config.ECMWF_FIELDS.items():
            if s == 0 and name == "wg":
                continue  # max since previous step: undefined at analysis time
            r = _lookup(idx, param, level)
            if r:
                tasks.append((s, name, r))

    per_t: dict[int, dict[str, np.ndarray]] = {}
    failures = 0

    def work(step, name, rng):
        data = http_get(_url(mirror, run, step, "grib2"), rng)
        fld = decode_grib(data)
        return name, fld.valid_time, ext(fld.grid, fld.values), len(data)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, *t) for t in tasks]
        for f in as_completed(futs):
            try:
                name, vt, vals, nb = f.result()
            except Exception as e:
                failures += 1
                log.warning("ECMWF field failed: %s", e)
                continue
            nbytes += nb
            per_t.setdefault(vt, {})[name] = vals
    expected = len(steps) * len(config.ECMWF_FIELDS) - 1
    if not per_t:
        return None, SourceStatus("ecmwf", False, time.time() - t0, "no field decoded", nbytes, run_s)
    times, fields = stack(per_t, set(config.ECMWF_FIELDS.values()), n)
    # Units: K -> °C, m -> mm; fractions stay fractions (converted when writing).
    for k in ("t", "td", "skt", "st1", "st2", "st3"):
        fields[k] = fields[k] - 273.15
    fields["tp_acc"] = fields["tp_acc"] * 1000.0
    ok = len(tasks) - failures >= expected * 0.95
    detail = f"{len(tasks) - failures}/{expected} fields"
    return (PointData("ecmwf", run_s, times, fields, static),
            SourceStatus("ecmwf", ok, time.time() - t0, detail, nbytes, run_s))
