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
