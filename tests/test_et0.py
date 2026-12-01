import numpy as np
import pytest

from agrotime_pipeline import et0


def test_fao56_example_18_brussels():
    # FAO-56 Example 18: Brussels (50°48'N, 100 m), 6 July. Expected ET0 ≈ 3.9 mm/day.
    u2 = et0.wind_2m(10 / 3.6, 10.0)          # 10 km/h at 10 m -> 2.078 m/s
    assert u2 == pytest.approx(2.078, abs=0.005)
    v = et0.et0_daily(tmax=21.5, tmin=12.3, rs=22.07, u2=u2, lat_deg=50.8, doy=187,
                      elev_m=100, ea=1.409)
    assert float(v) == pytest.approx(3.9, abs=0.05)


def test_fao56_building_blocks():
    assert float(et0.pressure_kpa(1800)) == pytest.approx(81.8, abs=0.1)        # example 2
    assert float(et0.extraterrestrial_radiation(-20.0, 246)) == pytest.approx(32.2, abs=0.1)  # example 8
    assert float(et0.wind_2m(3.2, 10)) == pytest.approx(2.4, abs=0.01)          # example 14
    assert float(et0.sat_vp(21.5)) == pytest.approx(2.564, abs=0.002)


def test_vectorised_and_nan():
    v = et0.et0_daily(tmax=np.array([21.5, np.nan]), tmin=12.3, rs=22.07, u2=2.078,
                      lat_deg=50.8, doy=187, elev_m=100, tdew=np.array([12.0, 12.0]))
    assert np.isfinite(v[0]) and np.isnan(v[1])
