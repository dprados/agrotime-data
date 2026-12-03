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
    try:                                  # a published day (the last days are not out yet: 404, no metadatos)
        m = client.get_meta(aemet.DAILY_PATH.format(a=f"{first}T00:00:00UTC", b=f"{first}T23:59:59UTC"))
        meta = {f.get("id"): f.get("descripcion") for f in m.get("campos", [])
                if f.get("id") in ("prec", "fecha", "indicativo")}
        meta["periodicidad"] = m.get("periodicidad")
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
    R = O.radar_0707(st, v, rows, days)
    rad_cov = np.array([covered[r] if r >= 0 else False for r in rows])
    suspect = aemet.suspect_stations(lat, lon, G, min_steps=7)
    usable = ~suspect & rad_cov
    bias = O.Bias.from_pairs(lat, lon, G, R, wet_mm=DAY_WET_MM, usable=usable, min_pairs=DAY_MIN_PAIRS)

    # (2) same-window leave-one-out ratio, (4) other gauges, (5) daily blend near gauges
    P = O.loo_predictions(bias, G, R, usable)
    ratio, region = P["ratio"], P["region"]
    # (3) ratio from the previous n days only, leave-one-out
    prev = {}
    for n in (3, 7, 14):
        Pn = np.full(G.shape, np.nan, dtype=np.float32)
        for k in range(len(days)):
            if k < n:
                continue
            b = O.Bias.from_pairs(lat, lon, G[:, k - n:k], R[:, k - n:k], wet_mm=DAY_WET_MM, usable=usable,
                                  min_pairs=max(3, DAY_MIN_PAIRS * n // 14))
            for i in np.nonzero(usable & ~np.isnan(R[:, k]))[0]:
                r, _ = b.key_at(lat[i], lon[i], exclude=i)
                Pn[i, k] = R[i, k] * (r if r is not None else 1.0)
        prev[f"radar_prev{n}d"] = Pn
    I = P["idw"]
    dall = aemet.km_matrix(lat, lon, lat, lon)
    np.fill_diagonal(dall, np.inf)
    I_all = O.idw(dall, np.where((~suspect)[:, None], G, np.nan))     # any sound gauge, radar or not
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
        "blend_near_gauges": {"stations_with_w>0": int((P["w"] > 0).sum()),
                              "w_mean": round(float(P["w"][P["w"] > 0].mean()), 2) if (P["w"] > 0).any() else None,
                              **O.loo_metrics(np.where((P["w"] > 0)[:, None], obs, np.nan),
                                              {"radar_raw": R, "radar_corrected": P["corrected"], "blend": P["blend"]},
                                              groups=region)},
        "gauges_idw_where_no_radar": O.loo_metrics(np.where((~suspect & ~rad_cov)[:, None], G, np.nan),
                                                   {"gauges_idw": I_all}),
    }
    return res
