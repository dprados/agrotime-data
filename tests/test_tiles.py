from agrotime_pipeline.tiles import Tile, point_for, point_id, round_tenths, candidate_tiles


def test_point_ids():
    assert point_for(42.46, -2.44) == "42.5_-2.4"
    assert point_for(42.45, -2.45) == "42.5_-2.5"      # half away from zero
    assert point_for(0.04, -0.04) == "0.0_0.0"          # never -0.0
    assert point_id(-3, 7) == "-0.3_0.7"


def test_tile_points_order():
    t = Tile.containing_tenths(round_tenths(42.46), round_tenths(-2.44))
    assert t.id == "42.5_-2.5"
    ids = t.point_ids()
    assert ids[0] == "42.5_-2.5" and ids[4] == "42.5_-2.1" and ids[5] == "42.6_-2.5" and ids[24] == "42.9_-2.1"
    assert Tile.from_id(t.id) == t


def test_negative_tile_floor():
    t = Tile.containing_tenths(round_tenths(28.3), round_tenths(-16.52))
    assert t.id == "28.0_-16.5"   # point -16.5 is the west column of tile -16.5


def test_candidates_cover_regions():
    ids = {t.id for t in candidate_tiles()}
    assert "37.5_-4.0" in ids      # Jaén
    assert "45.0_11.0" in ids      # Verona
    assert "38.5_-8.0" in ids      # Alentejo
    assert "28.0_-16.5" in ids     # Tenerife


def test_grid_index_handles_0_360_longitudes():
    import numpy as np
    from agrotime_pipeline.grids import RegularGrid
    from agrotime_pipeline.tiles import grid_index
    g = RegularGrid(55.4, -0.025, 717, 348.0, 0.025, 1121)   # AROME-like: lon0 = 348 (= -12°)
    i, j = grid_index(g, np.array([42.7, 60.0]), np.array([-2.3, -2.3]))
    assert i[0] == round((42.7 - 55.4) / -0.025) and j[0] == round((-2.3 + 12) / 0.025)
    assert i[1] == -1                                          # outside the grid
