import datetime as dt
import json

import numpy as np
import pytest

from agrotime_pipeline import history as H
from agrotime_pipeline.sources import era5
from agrotime_pipeline.tiles import Tile


def synthetic(day, npts=1, **const):
    s, e = H.local_window(day)
    times = np.arange(s, e + 1, 3600, dtype=np.int64)
    nt = len(times)
    base = {"t": 15.0, "td": 5.0, "pr": 0.0, "rad": 0.0, "ws10": 4.0, "skt": 10.0, "sm1": 0.25}
    base.update(const)
    return times, {k: np.full((npts, nt), v, dtype=float) for k, v in base.items()}


def test_local_window_dst():
    assert (lambda w: (w[1] - w[0]) // 3600)(H.local_window(dt.date(2026, 3, 29))) == 23
    assert (lambda w: (w[1] - w[0]) // 3600)(H.local_window(dt.date(2026, 10, 25))) == 25
    assert (lambda w: (w[1] - w[0]) // 3600)(H.local_window(dt.date(2026, 6, 15))) == 24
    s, _ = H.local_window(dt.date(2026, 6, 15))
    assert dt.datetime.fromtimestamp(s, dt.timezone.utc).hour == 22   # CEST midnight = 22Z


def test_aggregate_known_day():
    day = dt.date(2026, 6, 15)
    times, hr = synthetic(day)
    s, e = H.local_window(day)
    inst = (times >= s) & (times < e)
    acc = (times > s) & (times <= e)
    # temperature ramps 0..23 over the instantaneous hours; outside the window -> extreme junk
    hr["t"][0, :] = 99.0
    hr["t"][0, inst] = np.arange(24)
    hr["td"][0, inst] = np.arange(24)                # RH 100 % every hour -> rh90 = 24
    hr["skt"][0, inst] = np.arange(24) - 3.0
    acc_idx = np.nonzero(acc)[0]
    hr["pr"][0, :] = 50.0                            # junk outside the window
    hr["pr"][0, acc_idx] = 0.0
    hr["pr"][0, acc_idx[[3, 4, 5]]] = 1.0            # 3 mm
    hr["rad"][0, :] = 0.0
    hr["rad"][0, acc_idx[8:18]] = 500.0              # 10 h × 500 W/m² = 18 MJ/m²
    noon = H.local_noon(day)
    hr["sm1"][0, times == noon] = 0.312
    d = H.aggregate_day(day, times, hr, np.array([41.0]), np.array([300.0]))
    assert d["tx"][0] == 23 and d["tn"][0] == 0 and d["tm"][0] == pytest.approx(11.5)
    assert d["td"][0] == pytest.approx(11.5)
    assert d["pr"][0] == pytest.approx(3.0)
    assert d["rad"][0] == pytest.approx(18.0)
    assert d["ws"][0] == pytest.approx(4.0 * 0.748, abs=0.002)
    assert d["rh90"][0] == 24 and d["wet"][0] == 24
    assert d["sktn"][0] == -3.0
    assert d["sm"][0] == pytest.approx(0.312)
    assert 2.0 < d["et0"][0] < 8.0
    sc = H.scale_day(d)[0]
    row = dict(zip(H.DAILY_FIELDS, sc))
    assert row["tx"] == 230 and row["tm"] == 115 and row["pr"] == 30 and row["rad"] == 1800
    assert row["ws"] == 30 and row["sm"] == 312


@pytest.mark.parametrize("day,hours", [(dt.date(2026, 3, 29), 23), (dt.date(2026, 10, 25), 25)])
def test_dst_hours_counted(day, hours):
    times, hr = synthetic(day, t=10.0, td=10.0, pr=0.0)
    d = H.aggregate_day(day, times, hr, np.array([40.0]), np.array([0.0]))
    assert d["rh90"][0] == hours and d["wet"][0] == hours
    times, hr = synthetic(day, rad=100.0, pr=0.1)
    d = H.aggregate_day(day, times, hr, np.array([40.0]), np.array([0.0]))
    assert d["rad"][0] == pytest.approx(hours * 0.36)
    assert d["pr"][0] == pytest.approx(hours * 0.1)
    assert d["wet"][0] == 0          # 0.1 mm/h is below the 0.2 mm threshold


def test_wet_from_rain_only():
    day = dt.date(2026, 6, 15)
    times, hr = synthetic(day)
    s, e = H.local_window(day)
    acc_idx = np.nonzero((times > s) & (times <= e))[0]
    hr["pr"][0, acc_idx[:5]] = 0.5
    d = H.aggregate_day(day, times, hr, np.array([40.0]), np.array([0.0]))
    assert d["wet"][0] == 5 and d["rh90"][0] == 0


def test_missing_hour_gives_null_and_tolerance():
    day = dt.date(2026, 6, 15)
    times, hr = synthetic(day)
    s, _ = H.local_window(day)
    hr["t"][0, times == s] = np.nan
    d = H.aggregate_day(day, times, hr, np.array([40.0]), np.array([0.0]))
    assert np.isnan(d["tx"][0]) and np.isnan(d["et0"][0]) and d["pr"][0] == 0
    d = H.aggregate_day(day, times, hr, np.array([40.0]), np.array([0.0]), max_missing=2)
    assert d["tx"][0] == 15.0


def test_scaling_rounding_and_null():
    x = np.array([1.25, -1.25, -0.04, np.nan, 0.05])
    out = H._scaled(x, 10)
    assert out[:3].tolist() == [13, -13, -0] and np.isnan(out[3]) and out[4] == 1
    ty = H.TileYear("42.5_-2.5", 2026)
    vals = np.full((25, 12), 7.0)
    vals[3, 0] = np.nan
    ty.days[dt.date(2026, 1, 1)] = ("era5", vals)
    ty.days[dt.date(2026, 1, 3)] = ("era5", vals)
    j = ty.to_json()
    assert j["src"] == ["era5", None, "era5"]
    assert j["p"][3]["tx"] == [None, None, None] and j["p"][0]["tx"] == [7, None, 7]
    assert set(j["p"][0]) == set(H.DAILY_FIELDS) and len(j["p"]) == 25


def test_file_roundtrip_and_idempotent_merge(tmp_path):
    tile = "42.5_-2.5"
    a = np.arange(300, dtype=float).reshape(25, 12)
    b = a + 1000
    days = {dt.date(2026, 2, 1): ("era5t", a), dt.date(2026, 2, 2): ("ifs", a)}
    H.merge_days(tmp_path, tile, days)
    p = H.tile_path(tmp_path, tile, 2026)
    first = p.read_bytes()
    assert b" " not in first
    assert H.merge_days(tmp_path, tile, days) == []            # nothing changed, not rewritten
    assert p.read_bytes() == first
    # a worse source never replaces a better one
    H.merge_days(tmp_path, tile, {dt.date(2026, 2, 1): ("ifs", b)})
    assert p.read_bytes() == first
    # era5t replaces ifs, era5 replaces era5t
    H.merge_days(tmp_path, tile, {dt.date(2026, 2, 2): ("era5t", b), dt.date(2026, 2, 1): ("era5", b)})
    j = json.loads(p.read_text())
    assert j["src"] == ["era5", "era5t"] and j["p"][0]["tx"] == [1000, 1000]
    ty = H.read_tile_year(tmp_path, tile, 2026)
    assert set(ty.days) == {dt.date(2026, 2, 1), dt.date(2026, 2, 2)}
    # days of another year go to their own file
    H.merge_days(tmp_path, tile, {dt.date(2025, 12, 31): ("era5", a)})
    assert H.tile_path(tmp_path, tile, 2025).exists()


def test_merge_dirs(tmp_path):
    a = np.zeros((25, 12))
    H.merge_days(tmp_path / "p1", "42.5_-2.5", {dt.date(2026, 1, 1): ("era5", a)})
    H.merge_days(tmp_path / "p2", "42.5_-2.5", {dt.date(2026, 1, 2): ("era5", a)})
    H.merge_dirs(tmp_path / "all", [str(tmp_path / "p1"), str(tmp_path / "p2")])
    H.merge_dirs(tmp_path / "all", [str(tmp_path / "p1"), str(tmp_path / "p2")])
    j = json.loads(H.tile_path(tmp_path / "all", "42.5_-2.5", 2026).read_text())
    assert j["first"] == "2026-01-01" and j["last"] == "2026-01-02" and j["src"] == ["era5", "era5"]


def test_append_ifs_then_replaced(tmp_path):
    day = dt.date(2026, 11, 30)
    times, hr = synthetic(day, npts=1, t=8.0)
    pts = {"42.5_-2.5": {k: v[0] for k, v in hr.items()}, "42.6_-2.4": {k: v[0] for k, v in hr.items()}}
    written = H.append_ifs(day, times, pts, tmp_path, elev_by_point={"42.5_-2.5": 400, "42.6_-2.4": 500})
    assert written == ["42.5_-2.5"]
    j = json.loads(H.tile_path(tmp_path, "42.5_-2.5", 2026).read_text())
    assert j["src"] == ["ifs"]
    assert j["p"][0]["tx"] == [80] and j["p"][6]["tx"] == [80] and j["p"][1]["tx"] == [None]
    # ERA5T for the same day replaces it; a later ifs append does not come back
    H.merge_days(tmp_path, "42.5_-2.5", {day: ("era5t", np.zeros((25, 12)))})
    H.append_ifs(day, times, pts, tmp_path, elev_by_point={"42.5_-2.5": 400})
    j = json.loads(H.tile_path(tmp_path, "42.5_-2.5", 2026).read_text())
    assert j["src"] == ["era5t"] and j["p"][0]["tx"] == [0]


def test_ifs_window_missing_first_hours(tmp_path):
    # a 00z run, steps 0..24, covers 00Z..24Z: the CET local day lacks its first hour
    day = dt.date(2026, 12, 1)
    t00 = int(dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp())
    times = np.arange(t00, t00 + 25 * 3600, 3600)
    rec = {"t": np.linspace(0, 10, 25), "td": np.zeros(25), "pr": np.zeros(25), "rad": np.zeros(25),
           "ws10": np.full(25, 3.0), "skt": np.zeros(25), "sm1": np.full(25, 0.3)}
    H.append_ifs(day, times, {"37.5_-4.0": rec}, tmp_path, elev_by_point={"37.5_-4.0": 300})
    j = json.loads(H.tile_path(tmp_path, "37.5_-4.0", 2026).read_text())
    assert j["p"][0]["tx"][0] is not None and j["p"][0]["sm"] == [300]


# ------------------------------------------------------------------ ERA5 helpers
def _window_for(bl, field):
    lat = 90.0 - era5.RES * np.arange(era5.NLAT)
    lon = era5.RES * np.arange(era5.NLON)
    full = field(lat[:, None], lon[None, :]).astype(np.float32)
    return full, full[bl.row0:bl.row0 + bl.nrows]


def test_bilinear_linear_field_exact():
    lats = np.array([42.5, 42.6, 37.7, 40.15, 41.0])
    lons = np.array([-2.5, -2.4, -4.0, 0.05, 12.3])
    bl = era5.Bilinear.for_points(lats, lons)
    # a field linear in latitude and (continuous across 0°) longitude
    _, win = _window_for(bl, lambda la, lo: 3 * la + 2 * np.where(lo > 180, lo - 360, lo))
    got = bl.apply(win)
    np.testing.assert_allclose(got, 3 * lats + 2 * lons, atol=1e-3)


def test_bilinear_weights_and_nan():
    bl = era5.Bilinear.for_points(np.array([42.6]), np.array([-2.4]))
    # 42.6 lies 0.4 of the way from 42.5 to 42.75 → weight 0.6 to 42.5 (south row)
    np.testing.assert_allclose(bl.w.sum(), 1.0)
    full, win = _window_for(bl, lambda la, lo: np.zeros_like(la + lo))
    win = win.copy()
    r, c = bl.rows[0], bl.cols[0]
    win[r[0], c[0]] = np.nan
    win[r[0], c[1]] = 1.0
    win[r[1], c[0]] = 1.0
    win[r[1], c[1]] = 1.0
    assert bl.apply(win)[0] == pytest.approx(1.0)   # NaN node dropped, weights renormalised


def test_partial_blosc_read_matches_full():
    numcodecs = pytest.importorskip("numcodecs")
    rng = np.random.default_rng(0)
    lat = np.linspace(90, -90, era5.NLAT)[:, None]
    arr = (300 - 0.5 * np.abs(lat) + np.round(rng.normal(size=(era5.NLAT, era5.NLON)), 1)).astype("<f4")
    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=numcodecs.Blosc.SHUFFLE, blocksize=0)
    blob = codec.encode(arr)
    assert blob[2] & 0x02 == 0      # compressed, not memcpyed

    class FakeStore(era5.Era5Store):
        def _get(self, url, byte_range=None):
            self.requests += 1
            data = blob if byte_range is None else blob[byte_range[0]:byte_range[1] + 1]
            self.bytes += len(data)
            return data

    s = FakeStore()
    rows = s.read_rows("t2m", 0, 168, 84)
    np.testing.assert_array_equal(rows, arr[168:252])
    assert 2 <= s.requests <= 3 and s.bytes < len(blob) / 2


def test_hour_index():
    assert era5.hour_index(dt.datetime(1900, 1, 1, 5, tzinfo=dt.timezone.utc)) == 5
    i = era5.hour_index(dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc))
    assert i == 1112256 and era5.index_unix(i) == int(dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc).timestamp())


def test_backfill_with_fake_store(tmp_path):
    """End-to-end backfill/update without network: constant fields from a fake store."""

    class Info:
        valid_time_stop = dt.date(2026, 3, 27)
        valid_time_stop_era5t = dt.date(2026, 3, 30)

    class Fake:
        bytes = 0
        requests = 0

        def __init__(self):
            self.fetched = 0

        def info(self):
            return Info

        def source_for(self, d):
            return "era5" if d <= Info.valid_time_stop else ("era5t" if d <= Info.valid_time_stop_era5t else None)

        def static(self, var, interp):
            return np.full(interp.w.shape[0], 500 * 9.80665)

        def fetch(self, hours, variables, interp):
            self.fetched += len(hours)
            n = interp.w.shape[0]
            vals = {"t2m": 283.15, "d2m": 278.15, "tp": 0.0, "u10": 3.0, "v10": 4.0,
                    "ssrd": 3.6e5, "skt": 280.15, "swvl1": 0.2}
            return {v: np.full((n, len(hours)), vals[v], dtype=np.float32) for v in variables}

    f = Fake()
    st = H.backfill(2026, dt.date(2026, 3, 26), dt.date(2026, 4, 5), [Tile.from_id("42.5_-2.5")], tmp_path, store=f)
    assert st["days_done"] == 5 and st["until"] == "2026-03-30"
    j = json.loads(H.tile_path(tmp_path, "42.5_-2.5", 2026).read_text())
    assert j["src"] == ["era5", "era5", "era5t", "era5t", "era5t"]
    assert j["p"][0]["tx"] == [100] * 5 and j["p"][0]["ws"] == [37] * 5
    assert j["p"][0]["rad"][3] == 23 * 36            # 29 March has 23 h × 0.36 MJ
    # resumable: a second run does nothing
    f2 = Fake()
    assert H.backfill(2026, dt.date(2026, 3, 26), dt.date(2026, 4, 5), ["42.5_-2.5"], tmp_path, store=f2)["days_done"] == 0
    assert f2.fetched == 0
    # an ifs day beyond ERA5T, then ERA5 advances: update upgrades era5t days
    Info.valid_time_stop = dt.date(2026, 3, 30)
    Info.valid_time_stop_era5t = dt.date(2026, 4, 2)
    times, hr = synthetic(dt.date(2026, 3, 31))
    H.append_ifs(dt.date(2026, 3, 31), times, {"42.5_-2.5": {k: v[0] for k, v in hr.items()}}, tmp_path,
                 elev_by_point={"42.5_-2.5": 500})
    st = H.update(tmp_path, ["42.5_-2.5"], today=dt.date(2026, 4, 3), store=Fake())
    j = json.loads(H.tile_path(tmp_path, "42.5_-2.5", 2026).read_text())
    assert j["src"] == ["era5"] * 5 + ["era5t"] * 3 and j["last"] == "2026-04-02"
