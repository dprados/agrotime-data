"""Sanity checks on a built site before it is deployed. Exit code 1 blocks the deploy.

Usage: python -m agrotime_pipeline.validate out/v1 [--min-tiles 700] [--max-age-h 30]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys

# Physically possible ranges of the scaled integers (contract §3).
RANGES = {"t": (-450, 500), "td": (-500, 400), "ws": (0, 2000), "wd": (0, 360), "wg": (0, 3000),
          "pr": (0, 2000), "rad": (0, 1400), "cc": (0, 100), "skt": (-500, 750), "cape": (0, 10000)}


def check_point(doc: dict) -> list[str]:
    errs = []
    n = len(doc["steps"])
    if len(doc["models"]) != n:
        errs.append(f"{doc['point']}: models length")
    for k, p in ((doc["point"], doc["p"]),):
        for name, (lo, hi) in RANGES.items():
            arr = p.get(name)
            if arr is None or len(arr) != n:
                errs.append(f"{k}.{name}: length")
                continue
            vals = [v for v in arr if v is not None]
            if name not in ("wg", "pr", "rad") and len(vals) < n * 0.9:
                errs.append(f"{k}.{name}: {n - len(vals)} nulls")
            bad = [v for v in vals if not lo <= v <= hi]
            if bad:
                errs.append(f"{k}.{name}: out of range {bad[:3]}")
        for name in ("st", "sm"):
            if len(p.get(name, [])) != 3:
                errs.append(f"{k}.{name}: layers")
    return errs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("site")
    ap.add_argument("--min-tiles", type=int, default=700)
    ap.add_argument("--max-age-h", type=float, default=30)
    a = ap.parse_args(argv)
    errs = []
    meta = json.load(open(os.path.join(a.site, "index", "meta.json")))
    run = dt.datetime.strptime(meta["runs"]["ecmwf"], "%Y-%m-%dT%HZ").replace(tzinfo=dt.timezone.utc)
    age = (dt.datetime.now(dt.timezone.utc) - run).total_seconds() / 3600
    if age > a.max_age_h:
        errs.append(f"ECMWF run is {age:.0f} h old")
    tiles = meta["tiles"]
    if len(tiles) < a.min_tiles:
        errs.append(f"only {len(tiles)} tiles")
    from .tiles import Tile
    for tid in tiles:
        zpath = os.path.join(a.site, "zones", f"{tid}.json")
        zones = json.load(open(zpath))["p"] if os.path.exists(zpath) else [["?"]] * 25
        for pid, z in zip(Tile.from_id(tid).point_ids(), zones):
            if not z:
                continue  # not published (sea / outside coverage)
            path = os.path.join(a.site, "fc", f"{pid}.json")
            if not os.path.exists(path):
                errs.append(f"missing fc/{pid}.json")
                continue
            errs += check_point(json.load(open(path)))
    for e in errs[:50]:
        print("ERROR", e)
    print(f"{len(tiles)} tiles checked, {len(errs)} errors")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
