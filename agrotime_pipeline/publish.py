"""Publish the internal per-tile history as per-point files (contract §4): `hist/{year}/{point}.json`."""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import config
from .history import read_tile_year
from .tiles import Tile


def export_history(state_dir: str, site_dir: str, tiles: list[Tile], years: list[int],
                   only: set[str] | None = None) -> int:
    """Split `state_dir/{tile}/{year}.json` into `site_dir/hist/{year}/{point}.json`. Returns files written."""
    n = 0
    for year in years:
        out = Path(site_dir) / "hist" / str(year)
        out.mkdir(parents=True, exist_ok=True)
        for tile in tiles:
            ty = read_tile_year(state_dir, tile.id, year)
            if ty is None or not ty.days:
                continue
            doc = ty.to_json()
            for k, pid in enumerate(tile.point_ids()):
                if only is not None and pid not in only:
                    continue
                rec = {"v": config.SCHEMA_VERSION, "point": pid, "year": year, "first": doc["first"],
                       "last": doc["last"], "src": doc["src"], "p": doc["p"][k]}
                with open(out / f"{pid}.json", "w") as fh:
                    json.dump(rec, fh, separators=(",", ":"))
                n += 1
    return n


def last_history_day(state_dir: str, tiles: list[Tile], year: int) -> str | None:
    """Latest 'last' date over the tiles (for meta.json `history_until`)."""
    best = None
    for tile in tiles[:: max(1, len(tiles) // 20)]:
        ty = read_tile_year(state_dir, tile.id, year)
        if ty and ty.days:
            d = max(ty.days).isoformat()
            best = d if best is None or d > best else best
    return best
