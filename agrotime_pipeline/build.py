"""Forecast build: fetch sources, blend, write `fc/*.json` and `index/meta.json`.

Usage:
  python -m agrotime_pipeline.build --out out/v1 [--tiles 42.5_-2.5,37.5_-4.0] [--quick]

`--quick` limits ECMWF to 0–48 h and AROME to its first block (local tests only).
Robustness: ECMWF is required; ICON-EU and AROME are optional (their failure only lowers
resolution and is reported in meta.json).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import sys
import time

import numpy as np

from . import config, forecast
from .build_tiles import load_tiles
from .sources import arome, ecmwf, icon_eu
from .sources.base import log
from .tiles import Tile


def run(out_dir: str, tiles: list[Tile], quick: bool = False, now: dt.datetime | None = None,
        sources: tuple[str, ...] = ("ecmwf", "icon-eu", "arome"), only: set[str] | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    lats = np.concatenate([t.lats() for t in tiles])
    lons = np.concatenate([t.lons() for t in tiles])
    statuses = {}
    e_steps = [s for s in config.ECMWF_STEPS if s <= 48] if quick else None
    ec, st = ecmwf.fetch(lats, lons, now, steps=e_steps)
    statuses["ecmwf"] = st
    if ec is None:
        raise RuntimeError(f"ECMWF unavailable: {st.detail}")
    ic = ar = None
    if "icon-eu" in sources:
        ic, statuses["icon-eu"] = icon_eu.fetch(lats, lons, now, steps=list(range(0, 49)) if quick else None)
    if "arome" in sources:
        ar, statuses["arome"] = arome.fetch(lats, lons, now, blocks=config.AROME_BLOCKS[:2] if quick else None)
    t0, steps, fields, models = forecast.blend(ec, ic, ar)
    generated = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    sizes = forecast.write_points(out_dir, tiles, t0, steps, fields, models, ec.run,
                                 ec.static.get("elev", np.full(len(lats), np.nan)), generated, only)
    meta = {
        "v": config.SCHEMA_VERSION, "generated": generated,
        "runs": {k: s.run for k, s in statuses.items() if s.run},
        "sources": {k: s.as_json() for k, s in statuses.items()},
        "tiles": [t.id for t in tiles],
        "attribution": config.ATTRIBUTION,
    }
    os.makedirs(os.path.join(out_dir, "index"), exist_ok=True)
    with open(os.path.join(out_dir, "index", "meta.json"), "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))
    return {"meta": meta, "sizes": sizes, "blend": (t0, steps, fields, models, ec)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="out/v1")
    ap.add_argument("--tiles", default="")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tiles = [Tile.from_id(t) for t in a.tiles.split(",")] if a.tiles else load_tiles()
    t = time.time()
    res = run(a.out, tiles, quick=a.quick)
    sz = np.array(list(res["sizes"].values()))
    log.info("%d tiles in %.0f s; point JSON %.1f KB median, %.1f KB max (raw)",
             len(tiles), time.time() - t, np.median(sz) / 1e3, sz.max() / 1e3)
    for k, s in res["meta"]["sources"].items():
        log.info("  %s: %s", k, s)
    return 0 if res["meta"]["sources"]["ecmwf"]["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
