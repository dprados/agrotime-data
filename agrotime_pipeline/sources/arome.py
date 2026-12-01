"""Météo-France AROME 0.025° (Licence Ouverte Etalab 2.0, «Source : Météo-France»), 0–48 h.

SP1 package from the public OVH bucket, one file per 6-hour block (~54 MB). Covers France,
the northern half of Spain and northern Italy. Points within 0.5° of the edge are skipped.
"""
from __future__ import annotations

import datetime as dt
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .. import config
from .base import SourceStatus, decode_grib, http_exists, http_get, log, peek_grib, split_grib
from .points import Extractor, PointData, stack


def _url(run: dt.datetime, block: str) -> str:
    r = run.strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{config.AROME_BASE}/pnt/{r}/arome/0025/SP1/arome__0025__SP1__{block}__{r}.grib2"


def find_run(now: dt.datetime) -> dt.datetime | None:
    base = now.replace(minute=0, second=0, microsecond=0, hour=(now.hour // 3) * 3)
    for k in range(9):
        run = base - dt.timedelta(hours=3 * k)
        if http_exists(_url(run, config.AROME_BLOCKS[-1])):
            return run
    return None


def dewpoint(t_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Magnus (Alduchov & Eskridge 1996) inverse: dew point from T (°C) and RH (%)."""
    a, b = 17.625, 243.04
    rh = np.clip(rh, 1.0, 100.0)
    g = np.log(rh / 100.0) + a * t_c / (b + t_c)
    return b * g / (a - g)


def fetch(lats: np.ndarray, lons: np.ndarray, now: dt.datetime, workers: int = 4,
          blocks: list[str] | None = None) -> tuple[PointData | None, SourceStatus]:
    t0 = time.time()
    a, b, c, d = config.AROME_DOMAIN
    m = config.AROME_EDGE_MARGIN
    inside = (lats >= a + m) & (lats <= b - m) & (lons >= c + m) & (lons <= d - m)
    if not inside.any():
        return None, SourceStatus("arome", True, 0.0, "no point in scope")
    run = find_run(now)
    if run is None:
        return None, SourceStatus("arome", False, time.time() - t0, "no complete run found")
    run_s = run.strftime("%Y-%m-%dT%HZ")
    log.info("AROME run %s", run_s)
    ext = Extractor(np.where(inside, lats, -90.0), np.where(inside, lons, 0.0))
    per_t: dict[int, dict[str, np.ndarray]] = {}
    nbytes, failed = 0, []
    blocks = blocks or config.AROME_BLOCKS

    def decode_block(data: bytes):
        out: dict[int, dict[str, np.ndarray]] = {}
        for msg in split_grib(data):
            name = config.AROME_WANTED.get(peek_grib(msg))
            if name is None:
                continue
            fld = decode_grib(msg)
            vals = ext(fld.grid, fld.values)
            vals[~inside] = np.nan
            out.setdefault(fld.valid_time, {})[name] = vals
        return out

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(http_get, _url(run, blk), None, 300): blk for blk in blocks}
        for f in as_completed(futs):
            try:
                data = f.result()
                nbytes += len(data)
                for t, vals in decode_block(data).items():
                    per_t.setdefault(t, {}).update(vals)
            except Exception as e:
                failed.append(futs[f])
                log.warning("AROME block %s failed: %s", futs[f], e)
    if not per_t:
        return None, SourceStatus("arome", False, time.time() - t0, "no field decoded", nbytes, run_s)
    times, f = stack(per_t, list(config.AROME_WANTED.values()), len(lats))
    t = f["t"] - 273.15
    fields = {"t": t, "td": dewpoint(t, f["rh"]), "u": f["u"], "v": f["v"], "wg": f["wg"],
              "tp_acc": f["tp_acc"], "ssrd_acc": f["ssrd_acc"]}
    detail = f"{len(blocks) - len(failed)}/{len(blocks)} blocks; {int(inside.sum())} points"
    return (PointData("arome", run_s, times, fields),
            SourceStatus("arome", not failed, time.time() - t0, detail, nbytes, run_s))
