"""Push alerts from a finished blend (called by daily.py).

- Only points that belong to a MeteoAlarm zone (land of ES/PT/IT/MT) get alerts: the sea and
  foreign points of coastal tiles are skipped, which also keeps the CloudKit volume down.
- `tratar_manana` uses the general spray profile of the contract (§6), the same thresholds as
  AgroCore's `general` profile: wind ≤ 15 km/h, gusts ≤ 25, ΔT 2–8, no rain ≥ 0.2 mm in the next
  6 h, 5–28 °C, ≥ 3 consecutive hours between 6 and 20 h local tomorrow.
- Without CloudKit credentials (CK_KEY_ID + CK_KEY_PEM/CK_KEY_PATH) it runs as a dry run.
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

from . import alerts
from .sources.base import log
from .tiles import Tile
from .zones import assign
from .official import load_zones

H = 3600


def wet_bulb(t: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """Stull (2011)."""
    return (t * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(t + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)


def rel_humidity(t: np.ndarray, td: np.ndarray) -> np.ndarray:
    es = lambda x: 6.112 * np.exp(17.62 * x / (243.12 + x))  # noqa: E731
    return np.clip(100 * es(td) / es(t), 1, 100)


def treat_windows(t0: int, hourly: dict[str, np.ndarray], ids: list[str], tomorrow: dt.date) -> dict:
    """{pid: TreatWindow | None} for tomorrow 6–20 h (point's local time ≈ Madrid for the window)."""
    from zoneinfo import ZoneInfo
    tz = ZoneInfo("Europe/Madrid")
    nt = hourly["t"].shape[1]
    times = t0 + np.arange(nt) * H
    local = [dt.datetime.fromtimestamp(int(x), tz) for x in times]
    mask = np.array([d.date() == tomorrow and 6 <= d.hour < 20 for d in local])
    t, td = hourly["t"], hourly["td"]
    rh = rel_humidity(t, td)
    dT = t - wet_bulb(t, rh)
    pr = np.nan_to_num(hourly["pr"])
    rain6 = np.stack([pr[:, k + 1:k + 7].sum(axis=1) if k + 1 < nt else np.zeros(len(ids)) for k in range(nt)], axis=1)
    ok = ((hourly["ws"] <= 15) & (np.nan_to_num(hourly["wg"], nan=0) <= 25) & (dT >= 2) & (dT <= 8)
          & (rain6 < 0.2) & (t >= 5) & (t <= 28) & mask[None, :])
    out = {}
    for i, pid in enumerate(ids):
        best, run, start = (0, None), 0, None
        for k in range(nt):
            if ok[i, k]:
                run += 1
                start = k if run == 1 else start
                if run > best[0]:
                    best = (run, start)
            else:
                run = 0
        if best[0] >= 3:
            s = int(times[best[1]])
            out[pid] = alerts.TreatWindow(s, s + best[0] * H)
        else:
            out[pid] = None
    return out


def run(site: str, state: str, tiles: list[Tile], t0: int, steps, fields, meta: dict, now: dt.datetime,
        push: bool = True) -> dict:
    steps = np.asarray(steps)
    hsel = np.nonzero(steps <= 60)[0]                # hourly part, enough for 36 h + tomorrow 20 h
    zmap = assign(tiles, load_zones())
    ids, rows = [], []
    for ti, tile in enumerate(tiles):
        for k, pid in enumerate(tile.point_ids()):
            if zmap[tile.id][k]:
                ids.append(pid)
                rows.append(ti * 25 + k)
    rows = np.array(rows)
    ws = np.hypot(fields["u"], fields["v"]) * 3.6
    hourly = {"t": fields["t"][rows][:, hsel], "td": fields["td"][rows][:, hsel],
              "skt": fields["skt"][rows][:, hsel], "wg": fields["wg"][rows][:, hsel] * 3.6,
              "ws": ws[rows][:, hsel], "pr": fields["tp"][rows][:, hsel]}
    from zoneinfo import ZoneInfo
    tomorrow = now.astimezone(ZoneInfo("Europe/Madrid")).date() + dt.timedelta(days=1)
    # `tratar_manana` is not pushed: it is not urgent and would be ~1 record per point and day.
    # The app schedules it as a local notification from the forecast it downloads (contract §6).
    treat = None
    series = {pid: {"t": hourly["t"][i], "skt": hourly["skt"][i], "wg": hourly["wg"][i]} for i, pid in enumerate(ids)}
    events = alerts.detect_events(series, int(t0), treat, now=int(now.timestamp()))  # frost + wind
    by_type: dict[str, int] = {}
    for e in events:
        by_type[e.tipo] = by_type.get(e.tipo, 0) + 1
    has_key = bool(os.environ.get("CK_KEY_ID")) and bool(os.environ.get("CK_KEY_PEM") or os.environ.get("CK_KEY_PATH"))
    dry = not (push and has_key)
    client = None
    if not dry:
        from .cloudkit import CloudKit
        client = CloudKit()
    summary = alerts.send_alerts(events, Path(state) / "alerts.json", client, dry_run=dry,
                                 dry_run_path=Path(state) / "alerts_dry_run.json")
    meta["sources"]["alerts"] = {"ok": summary.get("failed", 0) == 0, "detail": json.dumps(
        {"dry_run": dry, "points": len(ids), "events": by_type, **summary})[:300]}
    log.info("alerts: %s", meta["sources"]["alerts"]["detail"])
    return summary
