"""Static map point -> MeteoAlarm EMMA zones: `zones/{tile}.json` and `zones/names.json` (contract §5).

MeteoAlarm's terms (§5) require real-time redistribution (mean delay < 5 min, never > 10 min),
so the pipeline does NOT republish warnings: the app reads the MeteoAlarm feed of its country
live and filters it with these codes.

Usage: python -m agrotime_pipeline.zones --out site/v1
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from . import config
from .build_tiles import load_tiles
from .official import load_zones, points_in_rings
from .tiles import Tile

# Coastal points can fall just outside every polygon: look around them (≈ 5 and 10 km).
RINGS_OFFSETS = [(0.0, 0.0)] + [(dy * r, dx * r) for r in (0.05, 0.1)
                                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1))]


def assign(tiles: list[Tile], zones: dict) -> dict[str, list[list[str]]]:
    lats = np.concatenate([t.lats() for t in tiles])
    lons = np.concatenate([t.lons() for t in tiles])
    n = len(lats)
    found: list[list[str]] = [[] for _ in range(n)]
    pending = np.ones(n, dtype=bool)
    boxes = {c: (np.concatenate(z["rings"]).min(axis=0), np.concatenate(z["rings"]).max(axis=0)) for c, z in zones.items()}
    for dy, dx in RINGS_OFFSETS:
        if not pending.any():
            break
        la, lo = lats + dy, lons + dx
        hit_now = np.zeros(n, dtype=bool)
        for code, z in zones.items():
            (x0, y0), (x1, y1) = boxes[code]
            cand = pending & (lo >= x0) & (lo <= x1) & (la >= y0) & (la <= y1)
            if not cand.any():
                continue
            idx = np.nonzero(cand)[0]
            inside = points_in_rings(z["rings"], lo[idx], la[idx])
            for i in idx[inside]:
                found[i].append(code)
                hit_now[i] = True
        pending &= ~hit_now
    out = {}
    for ti, t in enumerate(tiles):
        out[t.id] = [sorted(found[ti * 25 + k]) for k in range(25)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="site/v1")
    a = ap.parse_args(argv)
    zones = load_zones()
    tiles = load_tiles()
    res = assign(tiles, zones)
    os.makedirs(os.path.join(a.out, "zones"), exist_ok=True)
    empty = 0
    for tid, pts in res.items():
        empty += sum(1 for p in pts if not p)
        with open(os.path.join(a.out, "zones", f"{tid}.json"), "w") as fh:
            json.dump({"v": config.SCHEMA_VERSION, "tile": tid, "p": pts}, fh, separators=(",", ":"))
    names = {c: {"name": z.get("name"), "country": z.get("country")} for c, z in zones.items()}
    with open(os.path.join(a.out, "zones", "names.json"), "w") as fh:
        json.dump({"v": config.SCHEMA_VERSION, "zones": names}, fh, separators=(",", ":"), ensure_ascii=False)
    print(f"{len(res)} tiles, {empty} points without zone (sea/foreign)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
