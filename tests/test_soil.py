import numpy as np
import pytest

from agrotime_pipeline.soil import saxton_rawls, tile_doc
from agrotime_pipeline.tiles import Tile

# Saxton & Rawls (2006), Table 3 (OM = 2.5 %): texture class → (sand %, clay %, PWP %v, FC %v)
TABLE3 = [
    ("sand", 88, 5, 5, 10),
    ("loamy sand", 80, 5, 5, 12),
    ("sandy loam", 65, 10, 8, 18),
    ("loam", 40, 20, 14, 28),
    ("silt loam", 20, 15, 11, 31),
    ("silt", 10, 5, 6, 30),
    ("sandy clay loam", 60, 25, 17, 27),
    ("clay loam", 30, 35, 22, 36),
    ("silty clay loam", 10, 35, 22, 38),
    ("silty clay", 10, 45, 27, 41),
    ("clay", 20, 50, 30, 42),
]


@pytest.mark.parametrize("name,sand,clay,pwp,fc", TABLE3)
def test_saxton_rawls_table3(name, sand, clay, pwp, fc):
    wp, f = saxton_rawls(sand, clay, 2.5)
    assert round(float(wp) * 100) == pwp
    assert round(float(f) * 100) == fc


def test_tile_doc_units_and_nulls():
    vals = {"sand": np.full(25, 400.0), "clay": np.full(25, 200.0), "soc": np.full(25, 145.0)}
    vals["sand"][3] = np.nan
    d = tile_doc(Tile.from_id("42.5_-2.5"), vals)
    assert d["v"] == 1 and d["tile"] == "42.5_-2.5" and len(d["p"]) == 25
    assert d["p"][3] is None
    # 145 dg/kg SOC = 1.45 % → OM 2.5 % → loam of Table 3
    assert d["p"][0] == {"sand": 40, "clay": 20, "om": 2.5, "fc": 0.28, "wp": 0.14}
