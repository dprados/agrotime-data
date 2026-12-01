"""Build `data/tiles.json`: the land tiles of the coverage (run once; the list is versioned).

Usage: python -m agrotime_pipeline.build_tiles
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os

import numpy as np

from .sources import ecmwf
from .sources.base import decode_grib, http_get
from .sources.points import Extractor
from .tiles import LAND_THRESHOLD, candidate_tiles

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TILES_PATH = os.path.join(HERE, "data", "tiles.json")


def load_tiles():
    from .tiles import Tile
    with open(TILES_PATH) as fh:
        return [Tile.from_id(t) for t in json.load(fh)["tiles"]]


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run, mirror = ecmwf.find_run(dt.datetime.now(dt.timezone.utc))
    idx = ecmwf.parse_index(http_get(ecmwf._url(mirror, run, 0, "index")).decode())
    lsm = decode_grib(http_get(ecmwf._url(mirror, run, 0, "grib2"), idx[("lsm", None)]))
    cands = candidate_tiles()
    lats = np.concatenate([t.lats() for t in cands])
    lons = np.concatenate([t.lons() for t in cands])
    land = Extractor(lats, lons)(lsm.grid, lsm.values).reshape(len(cands), 25)
    keep = [t.id for t, row in zip(cands, land) if np.nanmax(row) >= LAND_THRESHOLD]
    os.makedirs(os.path.dirname(TILES_PATH), exist_ok=True)
    with open(TILES_PATH, "w") as fh:
        json.dump({"v": 1, "source": f"ECMWF lsm {run:%Y-%m-%dT%HZ}", "threshold": LAND_THRESHOLD,
                   "tiles": keep}, fh, separators=(",", ":"))
    print(f"{len(keep)} land tiles of {len(cands)} candidates -> {TILES_PATH}")


if __name__ == "__main__":
    main()
