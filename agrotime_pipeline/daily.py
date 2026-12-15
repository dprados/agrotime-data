"""CI entry point: forecast + history + official warnings + push alerts, into one site.

Usage:
  python -m agrotime_pipeline.daily --site site/v1 --state state [--no-push] [--tiles …]

State (`--state`, kept between runs with actions/cache and recoverable from the published site):
  state/hist/{tile}/{year}.json   internal per-tile history
  state/ifs_hourly.npz            first 30 h of the last 00z run (becomes "yesterday" tomorrow)
  state/alerts.json               push ledger (written by alerts.py)
  state/obs/hourly.npz            observed radar rain per point, last 32 days (observed.py)
  state/obs/gauges.npz            AEMET hourly rain gauges, last 32 days (observed.py, sources/aemet.py)
  state/obs/gauges_daily.npz      AEMET daily climatological rain (07–07 UTC), last 30 days (ratio calibration)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np

from . import build, history, publish
from .build_tiles import load_tiles
from .sources.base import log
from .tiles import Tile

TZ = ZoneInfo("Europe/Madrid")
H = 3600


def save_ifs_hourly(path: str, t0: int, steps, fields, tiles: list[Tile], elev: np.ndarray, run: str) -> None:
    """Keep the hourly 0–30 h blend of a 00z run for tomorrow's `append_ifs`."""
    steps = np.asarray(steps)
    sel = np.nonzero(steps <= 30)[0]
    # No orography when ECMWF's step-0 index failed: store NaN, never None (an object array
    # that np.load(allow_pickle=False) refuses — the history step failed on it on 2026-12-15).
    elev = np.full(fields["t"].shape[0], np.nan) if elev is None else np.asarray(elev, dtype=float)
    np.savez_compressed(
        path, run=run, times=t0 + steps[sel] * H, tiles=np.array([t.id for t in tiles]), elev=elev,
        t=fields["t"][:, sel], td=fields["td"][:, sel], skt=fields["skt"][:, sel],
        pr=fields["tp"][:, sel], rad=fields["ssrd"][:, sel] / H,
        ws10=np.hypot(fields["u"][:, sel], fields["v"][:, sel]), sm1=fields["sm1"][:, sel])


def append_saved_day(path: str, state_hist: str, today: dt.date) -> list[str]:
    """Append yesterday (local) from the saved 00z run if that run started yesterday."""
    if not os.path.exists(path):
        return []
    z = np.load(path, allow_pickle=False)
    run_day = dt.datetime.strptime(str(z["run"]), "%Y-%m-%dT%HZ").date()
    day = today - dt.timedelta(days=1)
    if run_day != day:
        log.info("saved ifs run %s is not from yesterday (%s): skip", z["run"], day)
        return []
    tiles = [Tile.from_id(str(t)) for t in z["tiles"]]
    ids = [pid for t in tiles for pid in t.point_ids()]
    names = ("t", "td", "skt", "pr", "rad", "ws10", "sm1")
    # Load each array ONCE: every `z[name]` access on an NpzFile decompresses the whole array again,
    # and `z[name][i]` keeps that full copy alive. Per point that was ~150 GB (runner OOM, 2026-12-02).
    arrays = {n: z[n] for n in names}
    try:
        elevs = np.asarray(z["elev"], dtype=float)
    except ValueError:  # files saved before 2026-12-15 could hold None (object array)
        elevs = None
    by_point = {pid: {n: arrays[n][i] for n in names} for i, pid in enumerate(ids)}
    # Without the model orography, append_ifs falls back to ERA5's.
    elev = None if elevs is None or not np.isfinite(elevs).any() else \
        {pid: float(elevs[i]) for i, pid in enumerate(ids)}
    return history.append_ifs(day, z["times"], by_point, state_hist, elev_by_point=elev)


def write_zones(site: str, zmap: dict) -> None:
    from . import config
    from .official import load_zones
    os.makedirs(os.path.join(site, "zones"), exist_ok=True)
    for tid, pts in zmap.items():
        with open(os.path.join(site, "zones", f"{tid}.json"), "w") as fh:
            json.dump({"v": config.SCHEMA_VERSION, "tile": tid, "p": pts}, fh, separators=(",", ":"))
    names = {c: {"name": z.get("name"), "country": z.get("country")} for c, z in load_zones().items()}
    with open(os.path.join(site, "zones", "names.json"), "w") as fh:
        json.dump({"v": config.SCHEMA_VERSION, "zones": names}, fh, separators=(",", ":"), ensure_ascii=False)


def memory_guard(limit_gb: float = 10.0, every_s: float = 10.0) -> None:
    """Log RSS and free memory every `every_s`; above `limit_gb` dump all stacks and exit.

    A GitHub runner that runs out of memory dies without logs ("lost communication with the
    server"); exiting ourselves first keeps the log and says where it happened. Linux only.
    """
    import faulthandler
    import threading

    def rss_gb() -> float:
        try:
            with open("/proc/self/status") as fh:
                for line in fh:
                    if line.startswith("VmRSS:"):
                        return int(line.split()[1]) / 1e6
        except OSError:
            pass
        return 0.0

    def avail_gb() -> float:
        try:
            with open("/proc/meminfo") as fh:
                for line in fh:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1e6
        except OSError:
            pass
        return -1.0

    n_checks = [0]

    def loop():
        peak = 0.0
        while True:
            r = rss_gb()
            peak = max(peak, r)
            n_checks[0] += 1
            if n_checks[0] % 6 == 1:
                log.info("mem: rss %.2f GB (peak %.2f), available %.2f GB", r, peak, avail_gb())
            if r > limit_gb or 0 <= avail_gb() < 2.0:
                log.error("mem: limit reached (rss %.2f GB); dumping stacks and exiting", r)
                faulthandler.dump_traceback(all_threads=True)
                sys.stderr.flush()
                os._exit(70)
            time.sleep(every_s)

    if os.path.exists("/proc/self/status"):
        threading.Thread(target=loop, daemon=True, name="memory-guard").start()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="site/v1")
    ap.add_argument("--state", default="state")
    ap.add_argument("--tiles", default="")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--history-minutes", type=float, default=20)
    ap.add_argument("--observed-minutes", type=float, default=15)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    memory_guard()
    tiles = [Tile.from_id(t) for t in a.tiles.split(",")] if a.tiles else load_tiles()
    now = dt.datetime.now(dt.timezone.utc)
    today = now.astimezone(TZ).date()
    os.makedirs(a.state, exist_ok=True)
    state_hist = os.path.join(a.state, "hist")
    ifs_path = os.path.join(a.state, "ifs_hourly.npz")
    report = {}

    # Published points: land points with a MeteoAlarm zone (the rest is sea or outside ES/PT/IT/MT).
    from .official import load_zones
    from .zones import assign
    zmap = assign(tiles, load_zones())
    land = {pid for tl in tiles for pid, z in zip(tl.point_ids(), zmap[tl.id]) if z}
    write_zones(a.site, zmap)

    # 1. Forecast (required).
    t = time.time()
    res = build.run(a.site, tiles, now=now, only=land)
    t0, steps, fields, models, ec = res["blend"]
    report["forecast_s"] = round(time.time() - t)
    meta = res["meta"]

    # 2. History (best effort: a failure keeps the previous files).
    try:
        report["history_ifs"] = len(append_saved_day(ifs_path, state_hist, today))
        if ec.run.endswith("T00Z"):
            save_ifs_hourly(ifs_path, t0, steps, fields, tiles, ec.static.get("elev"), ec.run)
        report["history_update"] = history.update(state_hist, tiles, today=today,
                                                  max_seconds=a.history_minutes * 60)
        report["history_files"] = publish.export_history(state_hist, a.site, tiles,
                                                          sorted({today.year, (today - dt.timedelta(days=1)).year}),
                                                          only=land)
        meta["history_until"] = publish.last_history_day(state_hist, tiles, today.year)
        meta["sources"]["history"] = {"ok": True, "detail": json.dumps(report["history_update"])[:300]}
    except Exception as e:  # noqa: BLE001
        log.exception("history failed")
        meta["sources"]["history"] = {"ok": False, "detail": str(e)[:300]}

    # 2b. Observed rain from the OPERA radar (best effort: a failure keeps the previous obs/ files).
    try:
        from . import observed
        rep = observed.run(a.state, a.site, tiles, only=land, now=now,
                           max_seconds=a.observed_minutes * 60)
        report["observed"] = rep
        meta["obs_until"] = rep.get("obs_until")
        g = rep.pop("gauges", {})
        meta["sources"]["observed"] = {"ok": rep["ok"], "detail": json.dumps(rep)[:300]}
        # AEMET rain gauges (best effort inside observed.run: no key or an API failure = radar only).
        # Expiry date of the AEMET key (read from the key, never the key): the watchdog warns 21 days ahead.
        from .sources import aemet as _aemet
        meta["aemet_key_expires"] = _aemet.key_expiry(_aemet.api_key())
        meta["sources"]["gauges"] = {"ok": bool(g.get("ok")), "detail": json.dumps(
            {k: g.get(k) for k in ("detail", "requests", "seconds", "stations", "stored_hours", "usable",
                                   "corrected_points", "blended_points", "filled_points", "daily_days") if k in g})[:300]}
        report["observed_gauges"] = g
    except Exception as e:  # noqa: BLE001
        log.exception("observed rain failed")
        meta["sources"]["observed"] = {"ok": False, "detail": str(e)[:300]}
        meta["sources"]["gauges"] = {"ok": False, "detail": "observed rain failed"}

    # 3. Official warnings and 4. push alerts: wired in by integrate_alerts() once available.
    try:
        from . import integrate
        integrate.run(a.site, a.state, tiles, t0, steps, fields, meta, now, push=not a.no_push)
    except ImportError:
        log.info("alerts integration not available yet")
    except Exception as e:  # noqa: BLE001
        log.exception("alerts failed")
        meta["sources"]["alerts"] = {"ok": False, "detail": str(e)[:300]}

    with open(os.path.join(a.site, "index", "meta.json"), "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    with open("report.json", "w") as fh:
        json.dump({"meta_sources": meta["sources"], **report}, fh, indent=1, default=str)
    return 0 if meta["sources"]["ecmwf"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
