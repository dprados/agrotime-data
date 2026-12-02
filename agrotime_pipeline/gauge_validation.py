"""Validation of the radar/gauge merge against AEMET daily gauge totals (not run in CI).

``python -m agrotime_pipeline.observed --validate-days 28`` (needs the AEMET key and the radar
store ``state/obs/hourly.npz`` with those days). The hourly gauge store only grows from the day
the gauges were switched on, so for a longer, independent check we use the AEMET daily
climatological values (one total per station and 07–07 UTC day, published with a few days' delay):

- radar at each gauge = the published series of the nearest grid point (as the app shows it),
  summed over the same 07–07 UTC window, with ≥ 22 valid hours;
- leave-one-out: each gauge is predicted by (1) the raw radar, (2) the radar × the mean-field ratio
  of its region computed WITHOUT that gauge over the same days, (3) the radar × the ratio of the
  previous ``n`` days only (what a daily run can actually know; n = 3, 7, 14) and (4) the other
  gauges (IDW ≤ 25 km with ≥ 2, else nearest ≤ 10 km);
- MAE, bias and correlation of the daily totals, overall and per region.
"""
from __future__ import annotations

import datetime as dt
import time

import numpy as np

from . import observed as O
from .sources import aemet

DAY_WET_MM = 1.0           # a daily pair counts as wet if gauge or radar ≥ 1 mm
DAY_MIN_PAIRS = 10         # ≈ 30 wet hourly pairs


def radar_0707(st: O.Store, v: np.ndarray, rows: np.ndarray, days: list[dt.date]) -> np.ndarray:
    """(ns, nd) radar mm of the 07–07 UTC days at the given store rows (−1 = none), NaN if < 22 h."""
    out = np.full((len(rows), len(days)), np.nan, dtype=np.float32)
    for k, d in enumerate(days):
        a = int(dt.datetime(d.year, d.month, d.day, 7, tzinfo=dt.timezone.utc).timestamp())
        sel = (st.times > a) & (st.times <= a + 86400)
        if sel.sum() < 22:
            continue
        w = v[np.maximum(rows, 0)][:, sel]
        ok = w >= 0
        tot = np.where(ok, w, 0).sum(axis=1) / 100.0
        out[:, k] = np.where((rows >= 0) & (ok.sum(axis=1) >= 22), tot, np.nan)
    return out


def validate(state_dir: str, n_days: int = 28, client: aemet.Client | None = None) -> dict:
    from .tiles import point_for
    t0 = time.time()
    client = client or aemet.Client(aemet.api_key() or "")
    path = O.store_path(state_dir)
    z = np.load(path, allow_pickle=False)
    st = O.Store.load(path, z["points"].astype(str))
    v, covered, _ = O.final_series(st)
    last_obs = dt.datetime.fromtimestamp(int(st.times[-1]), dt.timezone.utc)
    last = (last_obs - dt.timedelta(hours=31)).date()          # last full 07–07 day in the radar
    first = max(last - dt.timedelta(days=n_days - 1),
                dt.datetime.fromtimestamp(int(st.times[0]), dt.timezone.utc).date())
    meta = {}
    try:
        m = client.get_meta(aemet.DAILY_PATH.format(a=f"{last}T00:00:00UTC", b=f"{last}T23:59:59UTC"))
        meta = {f.get("id"): f.get("descripcion") for f in m.get("campos", [])
                if f.get("id") in ("prec", "fecha", "indicativo")}
    except Exception as e:  # noqa: BLE001
        meta = {"error": str(e)[:100]}
    daily: dict = {}
    a = first
    while a <= last:                     # ≤ 15 days per request
        b = min(a + dt.timedelta(days=14), last)
        daily.update(aemet.fetch_daily(client, a, b))
        a = b + dt.timedelta(days=1)
    inv = aemet.fetch_inventory(client)
    gs = aemet.GaugeStore.load(O.gauge_store_path(state_dir))
    pos = {s: (la, lo) for s, la, lo in zip(gs.ids, gs.lat, gs.lon)}
    pos = {**inv, **pos}
    ids = sorted({s for s, _ in daily if s in pos})
    days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    lat = np.array([pos[s][0] for s in ids])
    lon = np.array([pos[s][1] for s in ids])
    G = np.full((len(ids), len(days)), np.nan, dtype=np.float32)
    si = {s: i for i, s in enumerate(ids)}
    di = {d.isoformat(): k for k, d in enumerate(days)}
    for (s, d), p in daily.items():
        if s in si and d in di:
            G[si[s], di[d]] = p
    idx = {p: i for i, p in enumerate(st.points)}
    rows = np.array([idx.get(point_for(float(a), float(b)), -1) for a, b in zip(lat, lon)])
    R = radar_0707(st, v, rows, days)
    rad_cov = np.array([covered[r] if r >= 0 else False for r in rows])
    suspect = aemet.suspect_stations(lat, lon, G, min_steps=7)
    usable = ~suspect & rad_cov
    bias = O.Bias.from_pairs(lat, lon, G, R, wet_mm=DAY_WET_MM, usable=usable, min_pairs=DAY_MIN_PAIRS)

    # (2) same-window leave-one-out ratio
    ratio = np.ones(len(ids))
    region = np.array(["none"] * len(ids), dtype=object)
    for i in np.nonzero(usable)[0]:
        r, key = bias.key_at(lat[i], lon[i], exclude=i)
        if r is not None:
            ratio[i], region[i] = r, key
    # (3) ratio from the previous n days only, leave-one-out
    prev = {}
    for n in (3, 7, 14):
        P = np.full(G.shape, np.nan, dtype=np.float32)
        for k in range(len(days)):
            if k < n:
                continue
            b = O.Bias.from_pairs(lat, lon, G[:, k - n:k], R[:, k - n:k], wet_mm=DAY_WET_MM, usable=usable,
                                  min_pairs=max(3, DAY_MIN_PAIRS * n // 14))
            for i in np.nonzero(usable & ~np.isnan(R[:, k]))[0]:
                r, _ = b.key_at(lat[i], lon[i], exclude=i)
                P[i, k] = R[i, k] * (r if r is not None else 1.0)
        prev[f"radar_prev{n}d"] = P
    # (4) other gauges
    from .sources.aemet import km_matrix
    d = km_matrix(lat, lon, lat, lon)
    np.fill_diagonal(d, np.inf)
    Gu = np.where((~suspect)[:, None], G, np.nan)
    I = O.idw(d, Gu)
    obs = np.where(usable[:, None], G, np.nan)
    first_k = 14                         # compare everything on the days the 14-day variant exists
    sl = slice(first_k, None)
    preds = {"radar_raw": R[:, sl], "radar_corrected_loo": (R * ratio[:, None])[:, sl],
             **{k: p[:, sl] for k, p in prev.items()}}
    res = {
        "days": [first.isoformat(), last.isoformat()], "compared_from": days[first_k].isoformat() if len(days) > first_k else None,
        "stations_daily": len({s for s, _ in daily}), "stations_located": len(ids),
        "radar_covered": int(rad_cov.sum()), "suspect": int(suspect.sum()), "usable": int(usable.sum()),
        "requests": client.requests, "seconds": round(time.time() - t0, 1), "metadatos": meta,
        "ratios": {k: r for k, r in bias.regions().items() if r["ratio"] is not None},
        "loo": O.loo_metrics(obs[:, sl], preds, groups=region),
        "loo_all_days": O.loo_metrics(obs, {"radar_raw": R, "radar_corrected_loo": R * ratio[:, None]}),
        "gauges_idw_vs_radar": O.loo_metrics(obs, {"gauges_idw": I, "radar_raw": R,
                                                   "radar_corrected_loo": R * ratio[:, None]}),
        "gauges_idw_where_no_radar": O.loo_metrics(np.where((~suspect & ~rad_cov)[:, None], G, np.nan),
                                                   {"gauges_idw": I}),
    }
    return res
