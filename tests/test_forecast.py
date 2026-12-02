import numpy as np

from agrotime_pipeline import forecast as fc
from agrotime_pipeline.sources.points import PointData

H = 3600
T0 = 1_764_633_600  # 2025-12-02T00Z, any multiple of 3600 works


def test_interp_state_linear_and_outside():
    src_t = np.array([T0, T0 + 3 * H])
    vals = np.array([[0.0, 3.0]], dtype=np.float32)
    tgt = np.array([T0 - H, T0, T0 + H, T0 + 2 * H, T0 + 3 * H, T0 + 4 * H])
    out = fc.interp_state(src_t, vals, tgt)[0]
    assert np.isnan(out[0]) and np.isnan(out[-1])
    np.testing.assert_allclose(out[1:5], [0, 1, 2, 3])


def test_hourly_rates_spread_and_interval_sum():
    # 6 mm accumulated by +3 h, 9 mm by +6 h  -> 2 mm/h for 3 h, then 1 mm/h for 3 h.
    src_t = np.array([T0 + 3 * H, T0 + 6 * H])
    acc = np.array([[6.0, 9.0]], dtype=np.float32)
    hours = np.arange(T0 + H, T0 + 7 * H, H)
    r = fc.hourly_rates(T0, src_t, acc, hours)[0]
    np.testing.assert_allclose(r, [2, 2, 2, 1, 1, 1])
    steps = np.array([0, 3, 6])
    tgt = T0 + steps * H
    s = fc.interval_sum(r[None, :], hours, tgt, steps)[0]
    assert np.isnan(s[0])
    np.testing.assert_allclose(s[1:], [6, 3])


def test_gust_max_over_interval():
    src_t = T0 + np.array([1, 2, 3, 4, 5, 6]) * H
    g = np.array([[5, 9, 7, 6, 12, 4]], dtype=np.float32)
    steps = np.array([0, 3, 6])
    out = fc.gust_on(src_t, g, T0 + steps * H, steps)[0]
    np.testing.assert_allclose(out[1:], [9, 12])


def test_weights_fade():
    src = PointData("icon-eu", "2025-12-02T00Z", np.array([T0 + k * H for k in range(1, 13)]), {})
    tgt = T0 + np.arange(0, 15) * H
    w = fc.weights(src, tgt)
    assert w[0] == 0          # run time itself: no data yet
    assert w[5] == 1          # inside
    assert 0 < w[9] < 1       # fading (end 12 h, fade 6 h)
    assert w[12] == 0 and w[14] == 0


def test_blend_prefers_high_resolution():
    n = 2
    e_t = T0 + np.arange(0, 361, 3) * H
    ones = np.ones((n, len(e_t)), np.float32)
    ec = PointData("ecmwf", "2025-12-02T00Z", e_t, {k: ones * 10 for k in fc.STATE_FIELDS} |
                   {"tp_acc": np.cumsum(ones, axis=1), "ssrd_acc": np.cumsum(ones, axis=1) * 3600 * 3 * 100,
                    "wg": ones * 5})
    i_t = T0 + np.arange(1, 121) * H
    ones_i = np.ones((n, len(i_t)), np.float32)
    ic = PointData("icon-eu", "2025-12-02T00Z", i_t, {"t": ones_i * 20, "td": ones_i * 5, "u": ones_i,
                                                       "v": ones_i, "wg": ones_i * 8, "cc": ones_i * 0.5,
                                                       "tp_acc": np.cumsum(ones_i, axis=1) * 0.5})
    t0, steps, f, models = fc.blend(ec, ic, None)
    k10 = list(steps).index(10)
    assert f["t"][0, k10] == 20 and models[k10] == "icon-eu"
    np.testing.assert_allclose(f["tp"][0, k10], 0.5)          # ICON hourly rate
    k200 = list(steps).index(198)
    assert f["t"][0, k200] == 10 and models[k200] == "ecmwf"
    rec = fc.point_record(f, 0)
    assert rec["t"][k10] == 200 and rec["pr"][k10] == 5 and len(rec["st"]) == 3


# ------------------------------------------------------------------ model spread (p.tsp)
def test_temperature_spread_max_minus_min_and_nulls():
    steps = np.array([0, 1, 2, 72, 73, 120])
    a = np.array([[10, 10, 10, 10, 10, 10]], np.float32)
    b = np.array([[np.nan, 12, 11, 7, 5, 5]], np.float32)
    c = np.array([[np.nan, np.nan, 13.5, np.nan, np.nan, np.nan]], np.float32)
    s = fc.temperature_spread([a, b, c], steps)[0]
    assert np.isnan(s[0])                     # one model only
    np.testing.assert_allclose(s[1:4], [2, 3.5, 3])
    assert np.isnan(s[4]) and np.isnan(s[5])  # beyond 72 h


def _sources(n=1):
    e_t = T0 + np.arange(0, 361, 3) * H
    ones = np.ones((n, len(e_t)), np.float32)
    ec = PointData("ecmwf", "2025-12-02T00Z", e_t, {k: ones * 10 for k in fc.STATE_FIELDS} |
                   {"tp_acc": np.cumsum(ones, axis=1), "ssrd_acc": np.cumsum(ones, axis=1) * 3600 * 3 * 100,
                    "wg": ones * 5})
    i_t = T0 + np.arange(1, 121) * H
    ones_i = np.ones((n, len(i_t)), np.float32)
    ic = PointData("icon-eu", "2025-12-02T00Z", i_t, {"t": ones_i * 12, "td": ones_i * 5, "u": ones_i,
                                                       "v": ones_i, "wg": ones_i * 8, "cc": ones_i * 0.5,
                                                       "tp_acc": np.cumsum(ones_i, axis=1) * 0.5})
    a_t = T0 + np.arange(1, 49) * H
    ones_a = np.ones((n, len(a_t)), np.float32)
    ar = PointData("arome", "2025-12-02T00Z", a_t, {"t": ones_a * 9, "td": ones_a * 5, "u": ones_a,
                                                    "v": ones_a, "wg": ones_a * 8,
                                                    "tp_acc": np.cumsum(ones_a, axis=1) * 0.2,
                                                    "ssrd_acc": np.cumsum(ones_a, axis=1) * 3600 * 100})
    return ec, ic, ar


def test_blend_spread_uses_raw_models_not_the_blend():
    ec, ic, ar = _sources()
    t0, steps, f, models = fc.blend(ec, ic, ar)
    steps = list(steps)
    tsp = f["tsp"][0]
    assert np.isnan(tsp[0])                                   # only ECMWF at the run hour
    np.testing.assert_allclose(tsp[steps.index(10)], 3.0)     # ICON 12, ECMWF 10, AROME 9
    np.testing.assert_allclose(tsp[steps.index(60)], 2.0)     # ICON 12, ECMWF 10 (AROME ended)
    assert np.isnan(tsp[steps.index(73)])                     # beyond 72 h
    # The blended t is unaffected.
    assert f["t"][0, steps.index(10)] == 9


def test_point_record_tsp_tenths_and_trimmed():
    ec, ic, ar = _sources()
    _, steps, f, _ = fc.blend(ec, ic, ar)
    rec = fc.point_record(f, 0)
    tsp = rec["tsp"]
    assert len(tsp) == list(steps).index(72) + 1              # trimmed after 72 h
    assert tsp[0] is None and tsp[10] == 30 and tsp[60] == 20
    assert all(isinstance(x, int) for x in tsp[1:])
    assert len(rec["t"]) == len(steps)


def test_point_record_without_second_model_has_no_tsp():
    ec, _, _ = _sources()
    _, _, f, _ = fc.blend(ec, None, None)
    assert "tsp" not in fc.point_record(f, 0)
