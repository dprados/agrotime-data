"""AEMET rain gauges: parsing, dedup, QC, storage, bias ratio, IDW fill, `src` flags. Offline."""
import datetime as dt
import json

import numpy as np
import pytest

from agrotime_pipeline import observed as O
from agrotime_pipeline.sources import aemet as A
from agrotime_pipeline.tiles import Tile

NAN = np.nan
T0 = int(dt.datetime(2026, 12, 2, 0, tzinfo=dt.timezone.utc).timestamp())


def rec(sid, hour, prec, lat=41.6, lon=-4.7, **kw):
    t = dt.datetime.fromtimestamp(T0 + hour * 3600, dt.timezone.utc)
    return {"idema": sid, "lat": lat, "lon": lon, "fint": t.strftime("%Y-%m-%dT%H:%M:%S+0000"),
            "prec": prec, "ta": 5.0, **kw}


# ------------------------------------------------------------------ parsing
def test_parse_time_formats():
    assert A.parse_time("2026-12-02T10:00:00+0000") == T0 + 10 * 3600
    assert A.parse_time("2026-12-02T10:00:00Z") == T0 + 10 * 3600
    assert A.parse_time("2026-12-02T10:00:00") == T0 + 10 * 3600
    assert A.parse_time("") is None and A.parse_time("garbage") is None


def test_parse_observations_basic():
    h = A.parse_observations([rec("2422", 1, 0.4), rec("2422", 2, 1.2), rec("9434", 2, 0.0, lat=41.66, lon=-1.0),
                              {"idema": "X", "lat": 40, "lon": -3, "fint": "2026-12-02T02:00:00+0000"}])
    assert h.ids.tolist() == ["2422", "9434", "X"]
    assert h.times.tolist() == [T0 + 3600, T0 + 7200]
    np.testing.assert_allclose(h.mm[0], [0.4, 1.2])
    assert np.isnan(h.mm[1, 0]) and h.mm[1, 1] == 0.0
    assert np.isnan(h.mm[2]).all() and h.stats["no_prec"] == 1       # station without a gauge
    assert h.lat[1] == pytest.approx(41.66)


def test_parse_handles_strings_and_ip():
    h = A.parse_observations([rec("a", 1, "0,6"), rec("a", 2, "Ip"), rec("a", 3, "n/d")])
    np.testing.assert_allclose(h.mm[0], [0.6, 0.0, NAN])


def test_dedup_same_hour():
    h = A.parse_observations([rec("a", 1, 0.5), rec("a", 1, 0.5), rec("b", 1, 0.5), rec("b", 1, 2.0),
                              rec("c", 1, None), rec("c", 1, 0.3)])
    assert h.mm[0, 0] == pytest.approx(0.5)        # identical duplicate: kept
    assert np.isnan(h.mm[1, 0])                    # conflicting duplicate: missing
    assert h.mm[2, 0] == pytest.approx(0.3)        # a value fills an empty copy
    assert h.stats["conflict"] == 1 and len(h.times) == 1


def test_off_hour_records_ignored():
    r = rec("a", 1, 0.5)
    r["fint"] = r["fint"].replace(":00:00", ":10:00")
    h = A.parse_observations([r])
    assert h.stats["off_hour"] == 1 and len(h.times) == 0


# ------------------------------------------------------------------ QC
def test_qc_negative_and_too_high():
    h = A.parse_observations([rec("a", 1, -0.2), rec("a", 2, 150.0), rec("a", 3, 99.0)])
    assert np.isnan(h.mm[0, 0]) and np.isnan(h.mm[0, 1]) and h.mm[0, 2] == 99.0
    assert h.stats["negative"] == 1 and h.stats["too_high"] == 1


def test_qc_stuck_values():
    recs = [rec("a", k, 2.4) for k in range(8)] + [rec("b", k, 0.0) for k in range(8)] \
        + [rec("c", k, 0.2) for k in range(8)] + [rec("d", k, 1.0) for k in range(5)]
    h = A.parse_observations(recs)
    assert np.isnan(h.mm[0]).all()                 # 8 h at exactly 2.4 mm: stuck
    assert (h.mm[1] == 0).all()                    # dry is not "stuck"
    assert (h.mm[2] == 0.2).all()                  # drizzle below the threshold is kept
    assert (h.mm[3, :5] == 1.0).all()              # 5 h: below the run length
    assert h.stats["stuck"] == 8


def test_suspect_stations_blocked_and_spurious():
    nh = 48
    lat = np.array([41.6, 41.65, 41.55, 41.62, 43.0])
    lon = np.array([-4.7, -4.75, -4.65, -4.6, -8.0])
    mm = np.full((5, nh), 0.5, dtype=np.float32)   # 24 mm over 48 h for everyone
    mm[0] = 0.0                                    # blocked gauge
    mm[4] = 0.0                                    # isolated (no neighbours): never judged
    s = A.suspect_stations(lat, lon, mm)
    assert s.tolist() == [True, False, False, False, False]
    mm2 = np.zeros((4, nh), dtype=np.float32)
    mm2[0] = 1.0                                   # 48 mm while the neighbours are dry
    assert A.suspect_stations(lat[:4], lon[:4], mm2).tolist() == [True, False, False, False]


def test_dms():
    assert A.dms("413938N") == pytest.approx(41 + 39 / 60 + 38 / 3600)
    assert A.dms("0045245W") == pytest.approx(-(4 + 52 / 60 + 45 / 3600))
    assert A.dms("") is None


# ------------------------------------------------------------------ client
class FakeResp:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.content = body if isinstance(body, bytes) else json.dumps(body).encode()

    def json(self):
        return json.loads(self.content)


def test_client_two_step_with_429_backoff(monkeypatch):
    calls, sleeps = [], []
    seq = [FakeResp(429, {"estado": 429}), FakeResp(200, {"estado": 200, "datos": "https://x/datos"}),
           FakeResp(200, json.dumps([rec("a", 1, 0.3)]).encode("iso-8859-15"))]
    c = A.Client("k", sleep=sleeps.append)

    def get(url, headers=None, timeout=None):
        calls.append((url, dict(headers or {})))
        return seq.pop(0)
    monkeypatch.setattr(c.s, "get", get)
    data = c.get(A.OBS_PATH)
    assert data[0]["idema"] == "a" and c.requests == 3 and len(sleeps) == 1
    assert calls[0][1] == {"api_key": "k"} and calls[2][1] == {}       # the key is not sent to `datos`


def test_client_error_estado(monkeypatch):
    c = A.Client("k", sleep=lambda s: None)
    monkeypatch.setattr(c.s, "get", lambda *a, **k: FakeResp(401, {"estado": 401, "descripcion": "API key invalido"}))
    with pytest.raises(A.AemetError):
        c.get(A.OBS_PATH)


def test_api_key_sources(monkeypatch, tmp_path):
    monkeypatch.delenv("AEMET_API_KEY", raising=False)
    monkeypatch.delenv("AEMET_API_KEY_FILE", raising=False)
    assert A.api_key() is None
    f = tmp_path / "k.txt"
    f.write_text("abc\n")
    monkeypatch.setenv("AEMET_API_KEY_FILE", str(f))
    assert A.api_key() == "abc"
    monkeypatch.setenv("AEMET_API_KEY", "env")
    assert A.api_key() == "env"


# ------------------------------------------------------------------ storage
def test_gauge_store_merge_dedup_prune(tmp_path):
    gs = A.GaugeStore.empty()
    h1 = A.parse_observations([rec("a", 1, 0.5), rec("a", 2, None), rec("b", 2, 1.0)])
    assert gs.merge(h1) == 2
    h2 = A.parse_observations([rec("a", 2, 0.7), rec("a", 1, 9.0), rec("c", 3, 0.1)])
    assert gs.merge(h2) == 2                         # a@2 filled, c@3 new; a@1 keeps the stored 0.5
    assert gs.ids.tolist() == ["a", "b", "c"] and gs.times.tolist() == [T0 + 3600, T0 + 7200, T0 + 10800]
    assert gs.p.tolist() == [[50, 70, -1], [-1, 100, -1], [-1, -1, 10]]
    path = str(tmp_path / "obs" / "gauges.npz")
    gs.save(path)
    back = A.GaugeStore.load(path)
    assert back.p.tolist() == gs.p.tolist() and back.ids.tolist() == gs.ids.tolist()
    n = back.prune(T0 + 3 * 3600 + 32 * 86400 - 1800)    # keeps only the last hour
    assert n == 2 and back.ids.tolist() == ["c"] and back.times.tolist() == [T0 + 10800]


# ------------------------------------------------------------------ bias ratio
def boxes_gauges(n_per_box, boxes):
    lat, lon = [], []
    for la, lo in boxes:
        for k in range(n_per_box):
            lat.append(la + 0.1 + 0.1 * k)
            lon.append(lo + 0.1 + 0.1 * k)
    return np.array(lat), np.array(lon)


def test_bias_ratio_region_clamp_and_fallback():
    lat, lon = boxes_gauges(4, [(41, -5), (42, -3)])
    nh = 40
    R = np.full((8, nh), 1.0, dtype=np.float32)
    G = R.copy()
    G[:4] *= 1.6                                    # box 1: gauges 1.6 × the radar
    G[4:] *= 5.0                                    # box 2: 5 × -> clamped to 3
    b = O.Bias.from_pairs(lat, lon, G, R)
    r, key = b.ratio_at(41.5, -4.5)
    assert key == "1deg:41_-5" and r == pytest.approx(1.6)
    r, key = b.ratio_at(42.5, -2.5)
    assert r == pytest.approx(3.0)
    # a box without gauges: the 2° box if it has enough, else the domain
    r, key = b.ratio_at(40.5, -4.5)
    assert key == "2deg:40_-6" and r == pytest.approx(1.6)
    r, key = b.ratio_at(38.5, -1.5)
    assert key == "domain" and r == pytest.approx(min((1.6 * 160 + 5 * 160) / 320, 3.0))


def test_bias_needs_enough_wet_pairs_and_ignores_outliers():
    lat, lon = boxes_gauges(4, [(41, -5)])
    R = np.zeros((4, 40), dtype=np.float32)
    R[:, :5] = 2.0                                  # only 5 wet hours × 4 gauges = 20 pairs < 30
    b = O.Bias.from_pairs(lat, lon, R * 1.5, R)
    assert b.ratio_at(41.5, -4.5) == (1.0, None)
    R[:, :10] = 2.0
    G = R * 1.5
    G[0] = R[0] * 40                                # one broken gauge (×40): left out by the outlier rule
    b = O.Bias.from_pairs(lat, lon, G, R)
    assert b.ratio_at(41.5, -4.5)[0] == pytest.approx(1.5)
    # leave-one-out exclusion and a disabled region
    assert b.key_at(41.5, -4.5, exclude=0)[0] == pytest.approx(1.5)
    assert b.key_at(41.5, -4.5, exclude=1) == (None, None)     # 2 sound gauges left: too few
    b.disabled = frozenset({"1deg:41_-5"})
    assert b.ratio_at(41.5, -4.5) == (1.0, "1deg:41_-5")


def test_bias_lower_clamp():
    lat, lon = boxes_gauges(4, [(41, -5)])
    R = np.full((4, 40), 2.0, dtype=np.float32)
    b = O.Bias.from_pairs(lat, lon, R * 0.1, R)
    assert b.ratio_at(41.5, -4.5)[0] == pytest.approx(0.5)


# ------------------------------------------------------------------ IDW fill
def test_idw_rules():
    vals = np.array([[1.0, 1.0, NAN, NAN], [3.0, NAN, NAN, 2.0], [9.0, 9.0, 9.0, NAN]], dtype=np.float32)
    d = np.array([[5.0, 15.0, 40.0]])
    est = O.idw(d, vals)[0]
    w1, w2 = 1 / 25, 1 / 225
    assert est[0] == pytest.approx((w1 * 1 + w2 * 3) / (w1 + w2))   # two gauges ≤ 25 km
    assert est[1] == pytest.approx(1.0)            # one gauge left, at 5 km ≤ 10: nearest
    assert np.isnan(est[2])                        # only the 40 km gauge: nothing
    assert np.isnan(est[3])                        # one gauge at 15 km: too far for "nearest"
    assert np.isnan(O.idw(np.array([[30.0, 50.0, 60.0]]), vals)).all()


# ------------------------------------------------------------------ merge and publication
def tile_store(nh=24 * 15, end=None):
    tile = Tile.from_id("41.5_-5.0")
    ids = tile.point_ids()
    end = end or int(dt.datetime(2026, 12, 2, 7, tzinfo=dt.timezone.utc).timestamp())
    times = end - 3600 * np.arange(nh - 1, -1, -1)
    v = np.zeros((25, nh), dtype=np.float32)
    v[:, ::10] = 1.0                               # rain every 10 h: 1 mm
    v[0:5] = NAN                                   # first row of the tile: no radar
    st = O.Store.empty(ids)
    st.merge(times, v, np.zeros_like(v), np.zeros(v.shape, dtype=np.uint16))
    return tile, st, times


def gauges_on(times, latlon, factor=2.0, every=10):
    gs = A.GaugeStore.empty()
    recs = []
    for k, (la, lo) in enumerate(latlon):
        for j, t in enumerate(times):
            p = factor if j % every == 0 else 0.0
            recs.append({"idema": f"g{k}", "lat": la, "lon": lo,
                         "fint": dt.datetime.fromtimestamp(int(t), dt.timezone.utc).isoformat(), "prec": p})
    gs.merge(A.parse_observations(recs))
    return gs


GAUGE_LL = [(41.52, -4.98), (41.6, -4.8), (41.7, -4.62), (41.85, -4.9), (41.9, -4.7)]


def test_merge_corrects_radar_and_fills_points(tmp_path):
    tile, st, times = tile_store()
    gs = gauges_on(times, GAUGE_LL, factor=2.0)
    rep = O.publish(st, [tile], str(tmp_path), now=dt.datetime(2026, 12, 2, 8, tzinfo=dt.timezone.utc), gauges=gs)
    doc = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))
    assert doc["gauge_attribution"] == "Fuente: AEMET" and doc["attribution"].startswith("Radar")
    p = doc["p"]
    # radar points: ratio 2 applied (1 mm -> 2 mm = 20 tenths), src radar+gauges
    assert p[12]["src"] == "radar+gauges" and max(p[12]["h"]) == 20
    # no-radar row: filled from the gauges (IDW of 2 mm), src gauges
    assert p[0]["covered"] and p[0]["src"] == "gauges" and max(p[0]["h"]) == 20
    assert rep["covered_radar"] == 20 and rep["covered"] == 25 and rep["src"] == {"gauges": 5, "radar+gauges": 20}
    g = rep["gauges"]
    assert g["ratios"]["1deg:41_-5"]["ratio"] == pytest.approx(2.0)
    assert g["check"]["radar_corrected"]["mae"] < g["check"]["radar_raw"]["mae"]


def test_far_from_gauges_stays_radar_and_uncovered(tmp_path):
    tile, st, times = tile_store()
    gs = gauges_on(times, [(43.0, -8.0), (43.1, -8.1), (43.2, -8.2), (43.05, -8.15)], factor=2.0)
    O.publish(st, [tile], str(tmp_path), gauges=gs)
    doc = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))
    assert "gauge_attribution" not in doc
    assert doc["p"][0] == {"covered": False}
    assert doc["p"][12]["src"] == "radar" and max(doc["p"][12]["h"]) == 10


def test_correction_not_applied_where_it_makes_things_worse(tmp_path):
    # Gauges agree with the radar except one hour each with a big gauge-only shower: the pooled
    # ratio goes up, but on most days it inflates the radar -> the check disables the region.
    tile, st, times = tile_store()
    gs = gauges_on(times, GAUGE_LL, factor=1.0)
    j = len(times) - 5
    gs.p[:, j] = 3000                              # 30 mm where the radar saw nothing
    rep = O.publish(st, [tile], str(tmp_path), gauges=gs)
    g = rep["gauges"]
    assert "1deg:41_-5" in g["regions_disabled"]
    doc = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))
    assert max(doc["p"][12]["h"]) == 10                # hourly values: raw radar, no ratio
    assert doc["p"][24]["src"] == "radar"              # 41.9_-4.6: no 2 gauges within 15 km, no blend either


def test_backwards_compatible_without_gauges(tmp_path):
    tile, st, times = tile_store()
    rep = O.publish(st, [tile], str(tmp_path))
    doc = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))
    assert set(doc) == {"v", "tile", "generated", "source", "attribution", "obs_until", "d_last", "p"}
    assert all(set(p) <= {"covered", "h", "d"} for p in doc["p"])
    assert "gauges" not in rep and rep["covered"] == 20


def test_gauge_fill_keeps_gaps_as_missing(tmp_path):
    tile, st, times = tile_store()
    gs = gauges_on(times[-12:], GAUGE_LL, factor=2.0)       # only the last 12 h fetched
    O.publish(st, [tile], str(tmp_path), gauges=gs)
    p0 = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))["p"][0]
    assert p0["src"] == "gauges"
    assert p0["h"][:36] == [None] * 36 and None not in p0["h"][36:]
    assert all(x is None for x in p0["d"])         # no full day: never invented


def test_run_without_key_is_radar_only(tmp_path, monkeypatch):
    monkeypatch.delenv("AEMET_API_KEY", raising=False)
    monkeypatch.delenv("AEMET_API_KEY_FILE", raising=False)
    tile, st, times = tile_store()
    st.save(O.store_path(str(tmp_path / "state")))
    monkeypatch.setattr(O.opera, "available_hours", lambda todo: {})
    now = dt.datetime.fromtimestamp(int(times[-1]) + 1200, dt.timezone.utc)
    rep = O.run(str(tmp_path / "state"), str(tmp_path / "site"), [tile], now=now)
    assert rep["gauges"]["ok"] is False and "no AEMET_API_KEY" in rep["gauges"]["detail"]
    doc = json.load(open(tmp_path / "site" / "obs" / "41.5_-5.0.json"))
    assert "src" not in doc["p"][12] and rep["ok"]


def test_run_with_failing_api_is_radar_only(tmp_path, monkeypatch):
    tile, st, times = tile_store()
    st.save(O.store_path(str(tmp_path / "state")))
    monkeypatch.setattr(O.opera, "available_hours", lambda todo: {})
    c = A.Client("k", sleep=lambda s: None, tries=2)
    monkeypatch.setattr(c.s, "get", lambda *a, **k: FakeResp(503, {}))
    now = dt.datetime.fromtimestamp(int(times[-1]) + 1200, dt.timezone.utc)
    rep = O.run(str(tmp_path / "state"), str(tmp_path / "site"), [tile], now=now, gauge_client=c)
    assert rep["gauges"]["ok"] is False and rep["gauges"]["requests"] == 2 and rep["files"] == 1


def test_run_with_gauges_stores_and_merges(tmp_path, monkeypatch):
    tile, st, times = tile_store()
    st.save(O.store_path(str(tmp_path / "state")))
    monkeypatch.setattr(O.opera, "available_hours", lambda todo: {})
    recs = []
    for k, (la, lo) in enumerate(GAUGE_LL):
        for j, t in enumerate(times[-12:]):
            recs.append({"idema": f"g{k}", "lat": la, "lon": lo,
                         "fint": dt.datetime.fromtimestamp(int(t), dt.timezone.utc).isoformat(), "prec": 0.0})
    c = A.Client("k", sleep=lambda s: None)
    seq = [FakeResp(200, {"estado": 200, "datos": "https://x/d"}), FakeResp(200, recs),
           FakeResp(404, {"estado": 404, "descripcion": "No hay datos que satisfagan esos criterios"}),
           FakeResp(404, {"estado": 404, "descripcion": "No hay datos que satisfagan esos criterios"})]
    monkeypatch.setattr(c.s, "get", lambda *a, **k: seq.pop(0))
    now = dt.datetime.fromtimestamp(int(times[-1]) + 1200, dt.timezone.utc)
    rep = O.run(str(tmp_path / "state"), str(tmp_path / "site"), [tile], now=now, gauge_client=c)
    g = rep["gauges"]
    assert g["ok"] and g["requests"] == 4 and g["stations"] == 5 and g["stored_hours"] == 12
    assert g["daily"]["fetched_days"] == 30 and g["daily"]["requests"] == 2      # 2 chunks, none published
    assert A.GaugeStore.load(O.gauge_store_path(str(tmp_path / "state"))).p.shape == (5, 12)
    assert g["filled_points"] == 5                 # the no-radar row, from 12 h of gauges


def test_merge_store_keeps_stored_values_and_adds_collector_hours():
    import numpy as np
    from agrotime_pipeline.sources.aemet import GaugeStore, Hourly
    a = GaugeStore.empty()
    a.merge(Hourly(np.array(["X"]), np.array([42.0]), np.array([-2.0]), np.array([3600], dtype=np.int64),
                   np.array([[1.0]], dtype=np.float32), {}))
    b = GaugeStore.empty()
    b.merge(Hourly(np.array(["X", "Y"]), np.array([42.0, 41.0]), np.array([-2.0, -3.0]),
                   np.array([3600, 7200], dtype=np.int64), np.array([[9.0, 2.0], [0.5, np.nan]], dtype=np.float32), {}))
    filled = a.merge_store(b)
    mm = a.mm()
    ix = {s: i for i, s in enumerate(a.ids)}
    assert mm[ix["X"], 0] == 1.0          # stored wins
    assert mm[ix["X"], 1] == 2.0          # new hour from the collector
    assert mm[ix["Y"], 0] == 0.5
    assert filled == 2


def test_key_expiry_reads_jwt_exp_only():
    import base64, json
    from agrotime_pipeline.sources.aemet import key_expiry
    body = base64.urlsafe_b64encode(json.dumps({"exp": 1804887480}).encode()).decode().rstrip("=")
    assert key_expiry(f"eyJhbGciOiJIUzI1NiJ9.{body}.sig") == "2027-03-12"
    assert key_expiry("not-a-jwt") is None
    assert key_expiry(None) is None


# ------------------------------------------------------------------ daily climatological values
def test_client_404_empty_ok_and_meta_error(monkeypatch):
    c = A.Client("k", sleep=lambda s: None)
    monkeypatch.setattr(c.s, "get", lambda *a, **k: FakeResp(404, {"estado": 404, "descripcion": "No hay datos"}))
    assert c.get(A.DAILY_PATH, empty_ok=True) == []
    with pytest.raises(A.AemetError):
        c.get(A.DAILY_PATH)
    with pytest.raises(A.AemetError):
        c.get_meta(A.DAILY_PATH)                       # no `metadatos` in a 404: a clear error, not KeyError


def test_parse_daily_values():
    out = A.parse_daily([{"indicativo": "2422", "fecha": "2026-11-21", "prec": "21,4"},
                         {"indicativo": "2422", "fecha": "2026-11-22", "prec": "Ip"},
                         {"indicativo": "2422", "fecha": "2026-11-23", "prec": "Acum"},
                         {"indicativo": "9170", "fecha": "2026-11-21"}])
    assert out == {("2422", "2026-11-21"): 21.4, ("2422", "2026-11-22"): 0.0}


def test_chunks():
    d = dt.date(2026, 11, 1)
    days = [d + dt.timedelta(days=k) for k in list(range(20)) + [25, 26]]
    assert A.chunks(days) == [(d, d + dt.timedelta(days=14)), (d + dt.timedelta(days=15), d + dt.timedelta(days=19)),
                              (d + dt.timedelta(days=25), d + dt.timedelta(days=26))]


def test_daily_store_merge_refetch_and_prune(tmp_path):
    today = dt.date(2026, 12, 3)
    now = int(dt.datetime(2026, 12, 3, 10, tzinfo=dt.timezone.utc).timestamp())
    ds = A.DailyStore.empty()
    todo = ds.to_fetch(today, now)
    assert len(todo) == 30 and todo[0] == dt.date(2026, 11, 3) and todo[-1] == dt.date(2026, 12, 2)
    pos = {"a": (41.6, -4.7), "b": (42.4, -2.3)}
    vals = {(s, d.isoformat()): 1.0 for s in ("a", "b", "x") for d in todo if d <= dt.date(2026, 11, 29)}
    vals[("b", "2026-11-29")] = 3.0
    del vals[("b", "2026-11-28")]                      # the last days are often incomplete
    n = ds.merge(vals, pos, todo, now)
    assert n == 2 * 27 - 1 and ds.ids.tolist() == ["a", "b"]          # "x" has no coordinates
    path = str(tmp_path / "d.npz")
    ds.save(path)
    ds = A.DailyStore.load(path)
    assert ds.mm()[1, ds.days.tolist().index(dt.date(2026, 11, 29).toordinal())] == pytest.approx(3.0)
    assert ds.to_fetch(today, now + 3600) == []        # nothing again within 20 h
    later = ds.to_fetch(today, now + 21 * 3600)
    assert later == [dt.date(2026, 11, 28), dt.date(2026, 11, 30), dt.date(2026, 12, 1), dt.date(2026, 12, 2)]
    ds.prune(dt.date(2026, 12, 20))
    assert ds.dates()[0] == dt.date(2026, 11, 18)


def test_radar_0707_window():
    tile = Tile.from_id("41.5_-5.0")
    d = dt.date(2026, 11, 24)
    a = int(dt.datetime(2026, 11, 24, 7, tzinfo=dt.timezone.utc).timestamp())
    times = a - 3600 * 5 + 3600 * np.arange(34)        # 02 UTC on the 24th to 11 UTC on the 25th
    v = np.zeros((25, len(times)), dtype=np.float32)
    v[:, (times > a) & (times <= a + 86400)] = 0.5     # 24 h inside the AEMET day
    v[:, times <= a] = 9.0                             # before 07 UTC: the previous AEMET day
    st = O.Store.empty(tile.point_ids())
    st.merge(times, v, v, np.zeros(v.shape, dtype=np.uint16))
    vals, _, _ = O.final_series(st)
    out = O.radar_0707(st, vals, np.array([0, -1]), [d])
    assert out[0, 0] == pytest.approx(12.0) and np.isnan(out[1, 0])


def test_bias_from_parts_counts_daily_pairs():
    lat, lon = boxes_gauges(4, [(41, -5)])
    Rd = np.full((4, 4), 10.0, dtype=np.float32)
    b = O.Bias.from_parts(lat, lon, [(np.zeros((4, 0)), np.zeros((4, 0)), 0.2, 1), (Rd * 2, Rd, 1.0, 3)])
    assert b.n.tolist() == [12] * 4                    # 4 daily pairs × 3 each
    assert b.ratio_at(41.5, -4.5)[0] == pytest.approx(2.0)


def test_merge_calibrates_from_daily_values_from_day_one(tmp_path):
    # Only 12 h of hourly gauges (no wet pairs), but 14 AEMET days at 2 × the radar: the ratio comes
    # from the daily values and is applied.
    tile, st, times = tile_store(nh=24 * 20)
    gs = gauges_on(times[-12:], GAUGE_LL, factor=0.0)
    ds = A.DailyStore.empty()
    end = dt.datetime.fromtimestamp(int(times[-1]), dt.timezone.utc).date()
    days = [end - dt.timedelta(days=k) for k in range(16, 1, -1)]
    vals = {(f"g{k}", d.isoformat()): 2.0 * 2.4 for k in range(len(GAUGE_LL)) for d in days}   # radar: 2.4 mm/day
    ds.merge(vals, {f"g{k}": ll for k, ll in enumerate(GAUGE_LL)}, days, 0)
    rep = O.publish(st, [tile], str(tmp_path), gauges=gs, daily=ds)
    g = rep["gauges"]
    assert g["daily_days"] >= 13 and g["ratios"]["1deg:41_-5"]["ratio"] == pytest.approx(2.0, rel=0.05)
    doc = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))
    assert doc["p"][12]["src"] == "radar+gauges" and max(doc["p"][12]["h"]) == 20


def test_blend_daily_weights():
    gauge = np.array([[10.0, NAN], [20.0, 5.0], [30.0, 6.0]], dtype=np.float32)
    radar = np.array([[4.0, 4.0], [4.0, 4.0]], dtype=np.float32)
    d = np.array([[3.0, 6.0, 40.0],                    # 2 gauges ≤ 15 km, nearest 3 km: w = 0.8
                  [14.0, 30.0, 40.0]])                 # 1 gauge only: radar unchanged
    out, w = O.blend_daily(d, gauge, radar)
    est = (10 / 9 + 20 / 36) / (1 / 9 + 1 / 36)
    assert w.tolist() == pytest.approx([0.8, 0.0])
    assert out[0, 0] == pytest.approx(0.8 * est + 0.2 * 4.0)
    assert out[0, 1] == pytest.approx(4.0)              # only one gauge valid that day: radar
    assert out[1].tolist() == [4.0, 4.0]


def test_daily_blend_applies_to_d_near_gauges(tmp_path):
    # Two full local days of hourly gauges at 2 × the radar, gauges 1–3 km from point 12.
    tile, st, times = tile_store(nh=24 * 15)
    ll = [(41.71, -4.77), (41.69, -4.73), (41.72, -4.71)]
    gs = gauges_on(times, ll, factor=2.0)
    rep = O.publish(st, [tile], str(tmp_path), gauges=gs)
    assert rep["gauges"]["blended_points"] >= 1
    doc = json.load(open(tmp_path / "obs" / "41.5_-5.0.json"))
    p = doc["p"][12]                                    # 41.7_-4.8
    assert p["src"] == "radar+gauges"
    assert p["d"][-1] == sum(p["h"][-24:]) or p["d"][-1] > 0
