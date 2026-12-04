"""ICON-EU native grid -> regular grid resampling (sources/icon_native.py)."""
import numpy as np

from agrotime_pipeline.sources import icon_native


def test_each_regular_cell_takes_the_nearest_native_cell():
    # Three native cell centres: Madrid, Berlin and the middle of the Atlantic (outside the 12 km reach of most points).
    clat = np.array([40.4, 52.5, 45.0], dtype=np.float32)
    clon = np.array([-3.7, 13.4, -20.0], dtype=np.float32)
    idx = icon_native.build_index(clat, clon)
    grid = icon_native.regular_grid()
    assert idx.shape == (grid.nlat * grid.nlon,)
    lats, lons = grid.lats(), grid.lons()
    at = lambda lat, lon: idx[int(np.argmin(abs(lats - lat))) * grid.nlon + int(np.argmin(abs(lons - lon)))]  # noqa: E731
    assert at(40.4, -3.7) == 0
    assert at(52.5, 13.4) == 1
    assert at(45.0, -20.0) == 2
    # A point far from every native cell stays empty.
    assert at(60.0, 40.0) == -1


def test_grid_matches_the_published_domain():
    grid = icon_native.regular_grid()
    assert (grid.nlat, grid.nlon) == (657, 1377)
    assert grid.lats()[0] == 29.5 and abs(grid.lats()[-1] - 70.5) < 1e-6
