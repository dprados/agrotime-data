"""Observed rain (OPERA radar): transform, sampling, clutter filter, storage and publication. Offline."""
import datetime as dt
import json

import numpy as np
import pytest

from agrotime_pipeline import observed as O
from agrotime_pipeline.sources import opera
from agrotime_pipeline.tiles import Tile

NAN = np.nan


# ------------------------------------------------------------------ LAEA transform
def test_laea_projection_centre_and_known_points():
    x, y = opera.laea_xy(55.0, 10.0)
    assert x == pytest.approx(1950000.0, abs=1e-6) and y == pytest.approx(-2100000.0, abs=1e-6)
    # Reference values from PROJ (rasterio.warp.transform, +proj=laea +lat_0=55 +lon_0=10 ... +ellps=WGS84).
    x, y = opera.laea_xy([42.47, 38.57, 44.49], [-2.45, -7.91, 11.34])
    np.testing.assert_allclose(x, [925712.557, 390314.923, 2057010.094], atol=0.01)
    np.testing.assert_allclose(y, [-3402989.056, -3729841.598, -3266446.662], atol=0.01)


def test_pixel_of_matches_composite_and_flags_outside():
    r, c = opera.pixel_of(np.array([42.47, 44.49, 28.1]), np.array([-2.45, 11.34, -15.4]))
    assert (r[0], c[0]) == (1701, 462)          # La Rioja (checked against the GeoTIFF)
    assert (r[1], c[1]) == (1633, 1028)         # Bologna
    assert (r[2], c[2]) == (-1, -1)             # Canary Islands: outside the composite


def test_key_is_end_of_hour():
    end = dt.datetime(2026, 11, 24, 13, 0, tzinfo=dt.timezone.utc)
    assert opera.key(end) == "2026/11/24/OPERA/COMP/OPERA@20261124T1300@0@ACRR.tiff"


# ------------------------------------------------------------------ per-hour sampling and spatial filter
def patch(fill=0.0, core=None, **pixels):
    """11 × 11 patch (flattened) with `fill`, optional 3 × 3 core values and single pixels {(dr, dc): v}."""
    p = np.full((11, 11), fill, dtype=np.float32)
    if core is not None:
        p[4:7, 4:7] = np.asarray(core, dtype=np.float32).reshape(3, 3)
    for (dr, dc), v in pixels.get("px", {}).items():
        p[5 + dr, 5 + dc] = v
    return p.ravel()


def test_uniform_rain_is_kept():
    v, nbm, bits = O.sample_patches(np.stack([patch(3.0)]))
    assert v[0] == pytest.approx(3.0) and nbm[0] == pytest.approx(3.0) and bits[0] == 0


def test_isolated_spike_is_rejected_but_point_keeps_a_value():
    # Clutter seen on 2026-11-24 at 43.2,−6.7: one or two pixels at 30–40 mm while the area has ~2 mm.
    p = patch(2.0, px={(0, 0): 43.0, (-1, 1): 28.0})
    v, nbm, _ = O.sample_patches(np.stack([p]))
    assert v[0] == pytest.approx(2.0)


def test_isolated_spike_in_dry_area_is_rejected_and_flagged():
    v, nbm, bits = O.sample_patches(np.stack([patch(0.0, px={(0, 0): 6.7})]))
    assert v[0] == pytest.approx(0.0)
    assert bits[0] == 1 << 4                     # centre pixel: wet while the neighbourhood is dry


def test_convective_cell_is_not_rejected():
    # A 7 × 7 cell (14 km) of 25–40 mm inside a 1 mm area: p90 follows the cell, nothing is rejected.
    p = np.full((11, 11), 1.0, dtype=np.float32)
    p[2:9, 2:9] = 25.0
    p[4:7, 4:7] = 40.0
    v, _, _ = O.sample_patches(np.stack([p.ravel()]))
    assert v[0] == pytest.approx(40.0)


def test_hourly_cap():
    v, _, _ = O.sample_patches(np.stack([patch(200.0)]))
    assert np.isnan(v[0])


def test_missing_pixels_and_coverage_edge():
    # Fewer than 5 valid core pixels -> missing.
    core = [1, 1, 1, 1, NAN, NAN, NAN, NAN, NAN]
    v, _, _ = O.sample_patches(np.stack([patch(1.0, core=core)]))
    assert np.isnan(v[0])
    # Neighbourhood mostly without coverage (edge of the composite) -> missing, the spike test is blind.
    p = np.full((11, 11), NAN, dtype=np.float32)
    p[4:7, 4:7] = 1.0
    v, nbm, _ = O.sample_patches(np.stack([p.ravel()]))
    assert np.isnan(v[0]) and np.isnan(nbm[0])
    # All missing.
    v, nbm, _ = O.sample_patches(np.stack([np.full(121, NAN, dtype=np.float32)]))
    assert np.isnan(v[0])


def test_masked_clutter_pixels_are_ignored():
    p = patch(0.0, px={(0, 0): 1.5, (0, 1): 1.5, (1, 0): 1.5, (1, 1): 1.5, (-1, -1): 1.5})
    v, _, _ = O.sample_patches(np.stack([p]))
    assert v[0] == pytest.approx(1.5)            # 5 of 9 wet: the median says it rains
    mask = np.zeros((1, 9), dtype=bool)
    mask[0, [4, 5, 7, 8, 0]] = True              # those five pixels are known persistent clutter
    v, _, _ = O.sample_patches(np.stack([p]), pixel_mask=mask)
    assert np.isnan(v[0])                        # only 4 left: not enough for a value


def test_sampler_window_and_patches():
    lats, lons = np.array([42.47, 44.49, 28.1]), np.array([-2.45, 11.34, -15.4])
    s = O.Sampler(lats, lons)
    assert s.inside.tolist() == [True, True, False]
    grid = np.zeros((s.win.r1 - s.win.r0, s.win.c1 - s.win.c0), dtype=np.float32)
    grid[1701 - s.win.r0, 462 - s.win.c0] = 9.0
    p = s.patches(grid)
    assert p.shape == (3, 121)
    assert p[0, 60] == 9.0 and np.nansum(p[0]) == 9.0      # centre of the patch is the point's pixel
    assert np.isnan(p[2]).all()


# ------------------------------------------------------------------ persistent clutter mask
def store_with(points, times, v, nbm, bits):
    st = O.Store.empty(points)
    st.merge(times, np.asarray(v, dtype=np.float32), np.asarray(nbm, dtype=np.float32), np.asarray(bits))
    return st


def test_pixel_clutter_mask_from_history():
    nh = 100
    times = 1_700_000_000 + 3600 * np.arange(nh)
    bits = np.zeros((2, nh), dtype=np.uint16)
    bits[0, :60] = 1 << 4                        # point 0: centre pixel wet in 60 of 100 dry hours
    bits[1, :5] = 1 << 4                         # point 1: 5 % — showers, not clutter
    st = store_with(["a", "b"], times, np.zeros((2, nh)), np.zeros((2, nh)), bits)
    mask = O.pixel_clutter_mask(st)
    assert mask[0].tolist() == [False] * 4 + [True] + [False] * 4
    assert not mask[1].any()
    # Too little history: no mask.
    st = store_with(["a"], times[:20], np.zeros((1, 20)), np.zeros((1, 20)), bits[:1, :20])
    assert not O.pixel_clutter_mask(st).any()


def test_point_clutter_falls_back_to_neighbourhood_median():
    nh = 100
    times = 1_700_000_000 + 3600 * np.arange(nh)
    v = np.zeros((2, nh))
    v[0, :] = 0.8                                # point 0 'rains' every hour while the area is dry
    v[1, :10] = 2.0                              # point 1 rains 10 h with the area
    nbm = np.zeros((2, nh))
    nbm[1, :10] = 1.5
    st = store_with(["a", "b"], times, v, nbm, np.zeros((2, nh), dtype=np.uint16))
    vals, covered, clutter = O.final_series(st)
    assert clutter.tolist() == [True, False]
    assert (vals[0] == 0).all()                  # replaced by the (dry) neighbourhood median
    assert vals[1, 0] == 200 and covered.all()


def test_coverage_flag():
    nh = 100
    times = 1_700_000_000 + 3600 * np.arange(nh)
    v = np.zeros((12, nh))
    v[1, :11] = NAN                              # 89 % valid -> not covered
    v[2, :] = NAN                                # never valid (outside the radars)
    st = store_with([str(i) for i in range(12)], times, v, np.zeros((12, nh)), np.zeros((12, nh), dtype=np.uint16))
    _, covered, _ = O.final_series(st)
    assert covered.tolist() == [True, False, False] + [True] * 9


def test_coverage_ignores_composite_outages_and_old_hours():
    nh = 24 * 20
    times = 1_700_000_000 + 3600 * np.arange(nh)
    v = np.zeros((10, nh))
    v[:, -30:-20] = NAN                          # 10 h with an empty composite: nobody is blamed
    v[0, :24 * 5] = NAN                          # point 0 missed 5 days, but more than 14 days ago
    v[1, -48:-30] = NAN                          # point 1 missed 18 h of the last 14 days (5 %)
    v[2, -100:-30] = NAN                         # point 2 missed 70 h (21 %) -> not covered
    assert O.coverage(times, np.where(np.isnan(v), O.MISSING, 0)).tolist() == \
        [True, True, False] + [True] * 7


# ------------------------------------------------------------------ day totals
def local_hours(day):
    a = int(dt.datetime.combine(day, dt.time(), tzinfo=O.TZ).timestamp())
    b = int(dt.datetime.combine(day + dt.timedelta(days=1), dt.time(), tzinfo=O.TZ).timestamp())
    return np.arange(a + 3600, b + 1, 3600, dtype=np.int64)     # hour ends in (a, b]


def test_day_totals_with_missing_hours():
    d = dt.date(2026, 11, 24)
    t = local_hours(d)
    assert len(t) == 24
    v = np.full((3, 24), 50, dtype=np.int32)    # 0.5 mm every hour
    v[1, :2] = O.MISSING                         # 22 valid -> total of the valid hours
    v[2, :3] = O.MISSING                         # 21 valid -> null
    out = O.day_totals(t, v, [d, d + dt.timedelta(days=1)])
    assert out[:, 0].tolist() == [1200, 1100, O.MISSING]
    assert (out[:, 1] == O.MISSING).all()        # no data at all for the next day


def test_day_totals_dst_day_and_boundaries():
    d = dt.date(2026, 10, 25)                    # 25-hour day
    t = local_hours(d)
    assert len(t) == 25
    # One extra hour on each side must not count.
    tt = np.concatenate([[t[0] - 3600], t, [t[-1] + 3600]])
    v = np.full((1, len(tt)), 10, dtype=np.int32)
    assert O.day_totals(tt, v, [d])[0, 0] == 250


# ------------------------------------------------------------------ storage: dedup and pruning
def test_merge_deduplicates_and_sorts():
    st = O.Store.empty(["a", "b"])
    z = np.zeros(2, dtype=np.float32)
    assert st.add(7200, z + 1, z, np.zeros(2, dtype=np.uint16))
    assert not st.add(7200, z + 5, z, np.zeros(2, dtype=np.uint16))        # same hour again: ignored
    n = st.merge([3600, 10800, 3600], np.array([[2, 3, 9], [2, 3, 9]], dtype=np.float32),
                 np.zeros((2, 3)), np.zeros((2, 3), dtype=np.uint16))
    assert n == 2
    assert st.times.tolist() == [3600, 7200, 10800]
    assert st.v[0].tolist() == [200, 100, 300]                              # first copy wins, kept stored value


def test_prune_and_roundtrip(tmp_path):
    now = 1_800_000_000
    times = now - 3600 * np.arange(40 * 24, 0, -1)
    st = O.Store.empty(["a"])
    st.merge(times, np.full((1, len(times)), 0.2, dtype=np.float32), np.zeros((1, len(times))),
             np.zeros((1, len(times)), dtype=np.uint16))
    removed = st.prune(now)
    assert removed == 40 * 24 - 32 * 24 + 1 and st.times.min() > now - 32 * 86400
    path = str(tmp_path / "obs" / "hourly.npz")
    st.save(path)
    back = O.Store.load(path, ["b", "a"])                                   # new point list: re-indexed
    assert back.times.tolist() == st.times.tolist()
    assert (back.v[1] == 20).all() and (back.v[0] == O.MISSING).all()


def test_missing_values_encoding():
    a = O.to_i16(np.array([NAN, 0.0, 0.004, 0.006, 12.345, 500.0]))
    assert a.tolist() == [-1, 0, 0, 1, 1234, 30000] or a.tolist() == [-1, 0, 0, 1, 1235, 30000]


# ------------------------------------------------------------------ publication
def test_publish_tile_file(tmp_path):
    tile = Tile.from_id("42.5_-2.5")
    ids = tile.point_ids()
    end = int(dt.datetime(2026, 12, 2, 7, tzinfo=dt.timezone.utc).timestamp())
    times = end - 3600 * np.arange(32 * 24 - 1, -1, -1)
    v = np.zeros((25, len(times)), dtype=np.float32)
    v[0, -1] = 1.26                               # last hour of point 0
    v[3, :] = NAN                                 # point 3 without radar
    st = O.Store.empty(ids)
    st.merge(times, v, np.zeros_like(v), np.zeros(v.shape, dtype=np.uint16))
    only = set(ids) - {ids[1]}
    rep = O.publish(st, [tile], str(tmp_path), only=only, now=dt.datetime(2026, 12, 2, 8, tzinfo=dt.timezone.utc))
    doc = json.load(open(tmp_path / "obs" / "42.5_-2.5.json"))
    assert doc["obs_until"] == end and doc["d_last"] == "2026-12-01"
    assert doc["attribution"] == "Radar: EUMETNET OPERA (CC BY 4.0)" and doc["source"] == "opera-acrr"
    assert len(doc["p"]) == 25 and doc["p"][1] is None and doc["p"][3] == {"covered": False}
    p0 = doc["p"][0]
    assert p0["covered"] and len(p0["h"]) == 48 and len(p0["d"]) == 30
    assert p0["h"][-1] == 13 and p0["h"][0] == 0
    assert p0["d"][-1] == 0 and p0["d"][0] == 0    # store reaches back ≥ 30 days
    assert rep["files"] == 1 and rep["covered"] == 23


def test_italy_is_excluded_and_published_as_not_covered(tmp_path):
    assert O.excluded([44.5, 42.5, 39.6], [11.3, -2.4, 2.9]).tolist() == [True, False, False]
    tile = Tile.from_id("44.5_11.0")
    st = O.Store.empty([])                       # update() never samples excluded points
    st.merge([3600], np.zeros((0, 1)), np.zeros((0, 1)), np.zeros((0, 1), dtype=np.uint16))
    O.publish(st, [tile], str(tmp_path))
    doc = json.load(open(tmp_path / "obs" / "44.5_11.0.json"))
    assert doc["p"] == [{"covered": False}] * 25


def test_run_publishes_stored_hours_when_the_download_fails(tmp_path, monkeypatch):
    tile = Tile.from_id("42.5_-2.5")
    now = dt.datetime(2026, 12, 2, 8, 20, tzinfo=dt.timezone.utc)
    end = int(dt.datetime(2026, 12, 2, 7, tzinfo=dt.timezone.utc).timestamp())
    times = end - 3600 * np.arange(47, -1, -1)
    st = O.Store.empty(tile.point_ids())
    st.merge(times, np.full((25, 48), 0.3, dtype=np.float32), np.full((25, 48), 0.3), np.zeros((25, 48), dtype=np.uint16))
    st.save(O.store_path(str(tmp_path / "state")))

    def boom(*a, **k):
        raise RuntimeError("bucket down")
    monkeypatch.setattr(opera, "available_hours", boom)
    rep = O.run(str(tmp_path / "state"), str(tmp_path / "site"), [tile], now=now)
    assert "bucket down" in rep["error"] and rep["files"] == 1 and rep["ok"]       # 1 h 20 min old: still ok
    doc = json.load(open(tmp_path / "site" / "obs" / "42.5_-2.5.json"))
    assert doc["p"][0]["h"] == [3] * 48
