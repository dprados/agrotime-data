"""DWD ICON-EU 0.0625° (CC BY 4.0, «Quelle: Deutscher Wetterdienst»), 0–120 h.

One GRIB2 file per variable and step (new DWD layout since 2026: p/<VAR>/r/<run>/s/PT<step>H00M.grib2). Domain lat 29.5–70.5: no Canaries
(those points keep ECMWF).
"""
from __future__ import annotations

import datetime as dt
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from .. import config
from . import icon_native
from .base import SourceStatus, http_exists, http_get, log
from .points import Extractor, PointData, stack


def _url(run: dt.datetime, var: str, step: int) -> str:
    return f"{config.ICON_EU_BASE}/{config.ICON_EU_VARS[var]}/r/{run:%Y-%m-%dT%H}:00/s/PT{step:03d}H00M.grib2"


def find_run(now: dt.datetime) -> dt.datetime | None:
    base = now.replace(minute=0, second=0, microsecond=0, hour=(now.hour // 6) * 6)
    for k in range(5):
        run = base - dt.timedelta(hours=6 * k)
        if http_exists(_url(run, "tot_prec", 120)) and http_exists(_url(run, "t_2m", 120)):
            return run
    return None


def fetch(lats: np.ndarray, lons: np.ndarray, now: dt.datetime, workers: int = 16,
          steps: list[int] | None = None) -> tuple[PointData | None, SourceStatus]:
    t0 = time.time()
    run = find_run(now)
    if run is None:
        return None, SourceStatus("icon-eu", False, time.time() - t0, "no complete run found")
    run_s = run.strftime("%Y-%m-%dT%HZ")
    steps = steps or config.ICON_EU_STEPS
    log.info("ICON-EU run %s", run_s)
    a, b, c, d = config.ICON_EU_DOMAIN
    inside = (lats >= a + 0.1) & (lats <= b - 0.1) & (lons >= c + 0.1) & (lons <= d - 0.1)
    ext = Extractor(np.where(inside, lats, -90.0), np.where(inside, lons, 0.0))
    tasks = [(v, s) for v in config.ICON_EU_VARS for s in steps if not (v == "vmax_10m" and s == 0)]
    per_t: dict[int, dict[str, np.ndarray]] = {}
    nbytes, failures = 0, 0

    index = icon_native.load_index(run)

    def work(var, step):
        raw = http_get(_url(run, var, step))
        fld = icon_native.decode(raw, index)
        vals = ext(fld.grid, fld.values)
        vals[~inside] = np.nan
        return var, fld.valid_time, vals, len(raw)

    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, *t) for t in tasks]
        for f in as_completed(futs):
            try:
                var, vt, vals, nb = f.result()
            except Exception as e:
                failures += 1
                log.warning("ICON-EU field failed: %s", e)
                continue
            nbytes += nb
            per_t.setdefault(vt, {})[var] = vals
    if not per_t:
        return None, SourceStatus("icon-eu", False, time.time() - t0, "no field decoded", nbytes, run_s)
    times, f = stack(per_t, list(config.ICON_EU_VARS), len(lats))
    fields = {"t": f["t_2m"] - 273.15, "td": f["td_2m"] - 273.15, "u": f["u_10m"], "v": f["v_10m"],
              "wg": f["vmax_10m"], "tp_acc": f["tot_prec"], "cc": f["clct"] / 100.0}
    ok = failures < len(tasks) * 0.05
    return (PointData("icon-eu", run_s, times, fields),
            SourceStatus("icon-eu", ok, time.time() - t0, f"{len(tasks) - failures}/{len(tasks)} fields", nbytes, run_s))
