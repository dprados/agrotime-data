"""Soil per point → `soil/{tile}.json` (docs/data-schema.md §7). Generated once.

Source: ISRIC SoilGrids 2.0 (Poggio et al. 2021, SOIL 7, 217–240, doi:10.5194/soil-7-217-2021),
licence CC BY 4.0 ("The SoilGrids maps are publicly available under the CC-BY 4.0 License",
https://files.isric.org/soilgrids/latest/data_aggregated/README.md, https://www.isric.org/about/data-policy).
Attribution: "SoilGrids 2.0 — ISRIC World Soil Information (CC BY 4.0)".

How we read it: the official 1 km aggregates of the 250 m mean predictions,
`https://files.isric.org/soilgrids/latest/data_aggregated/1000m/{prop}/{prop}_{depth}_mean_1000.tif`.
They are Cloud-Optimised GeoTIFFs (512×512 deflate tiles, Interrupted Goode Homolosine), so GDAL reads
only the byte ranges it needs over HTTP and one 512-px block covers ~100 of our tiles. No rate limit
applies (the REST "properties" API allows ~5 calls/min and is beta). A point's value is the mean of the
1 km pixels sampled on a 9 × 9 grid inside its 0.1° cell (the area a parcel snapping to that point
can be in), ignoring nodata (sea, water, built-up). A point whose cell has no soil at all is `null`.

Units in the rasters: sand/clay g/kg, soc dg/kg. 0–30 cm = thickness-weighted mean of 0–5, 5–15 and
15–30 cm (weights 5, 10, 15). Organic matter OM = SOC × 1.724 (van Bemmelen).
Field capacity / wilting point: Saxton & Rawls (2006), Soil Sci. Soc. Am. J. 70:1569–1578, eqs. 1–2.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from .tiles import Tile

PROPS = ("sand", "clay", "soc")
DEPTHS = (("0-5cm", 5), ("5-15cm", 10), ("15-30cm", 15))
BASE = "https://files.isric.org/soilgrids/latest/data_aggregated/1000m"
NODATA = -32768
SUB = 9                     # samples per side inside each 0.1° cell
OM_PER_SOC = 1.724

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MAX_RETRY": 5,
    "GDAL_HTTP_RETRY_DELAY": 2,
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "VSI_CACHE": True,
    "VSI_CACHE_SIZE": 256 * 1024 * 1024,
    "GDAL_CACHEMAX": 512,
}


def url(prop: str, depth: str) -> str:
    return f"/vsicurl/{BASE}/{prop}/{prop}_{depth}_mean_1000.tif"


# --------------------------------------------------------------------------------------------
# Saxton & Rawls (2006)
# --------------------------------------------------------------------------------------------

def saxton_rawls(sand_pct, clay_pct, om_pct):
    """(θ1500 wilting point, θ33 field capacity) in m³/m³. Eq. 1 and 2 of Saxton & Rawls (2006).

    S, C as weight fractions, OM in %w (the equations were fitted for OM ≤ 8 %, so we cap it there).
    """
    S = np.asarray(sand_pct, dtype=float) / 100.0
    C = np.asarray(clay_pct, dtype=float) / 100.0
    OM = np.minimum(np.asarray(om_pct, dtype=float), 8.0)
    t1500 = (-0.024 * S + 0.487 * C + 0.006 * OM + 0.005 * S * OM - 0.013 * C * OM
             + 0.068 * S * C + 0.031)
    wp = t1500 + (0.14 * t1500 - 0.02)
    t33 = (-0.251 * S + 0.195 * C + 0.011 * OM + 0.006 * S * OM - 0.027 * C * OM
           + 0.452 * S * C + 0.299)
    fc = t33 + (1.283 * t33 ** 2 - 0.374 * t33 - 0.015)
    return wp, fc


# --------------------------------------------------------------------------------------------
# SoilGrids reader
# --------------------------------------------------------------------------------------------

class SoilGrids:
    """Keeps the 9 rasters open (and GDAL's block cache warm) across tiles. Use as a context manager."""

    def __init__(self):
        import rasterio
        import rasterio.transform
        import rasterio.windows
        from rasterio.warp import transform
        self._rio, self._transform = rasterio, transform
        self._env = rasterio.Env(**GDAL_ENV)

    def __enter__(self):
        self._env.__enter__()
        self.ds = {(p, d): self._rio.open(url(p, d)) for p in PROPS for d, _ in DEPTHS}
        return self

    def __exit__(self, *exc):
        for ds in self.ds.values():
            ds.close()
        self._env.__exit__(*exc)

    def _sample_coords(self, tile: Tile):
        """lon/lat of SUB×SUB samples in each of the 25 cells → arrays (25, SUB*SUB)."""
        off = (np.arange(SUB) + 0.5) / SUB * 0.1 - 0.05
        oy, ox = np.meshgrid(off, off, indexing="ij")
        lat = tile.lats()[:, None] + oy.ravel()[None, :]
        lon = tile.lons()[:, None] + ox.ravel()[None, :]
        return lon, lat

    def tile_values(self, tile: Tile) -> dict[str, np.ndarray]:
        """{prop: (25,) 0–30 cm weighted mean in raster units, NaN where no data}."""
        lon, lat = self._sample_coords(tile)
        any_ds = next(iter(self.ds.values()))
        xs, ys = self._transform("EPSG:4326", any_ds.crs, lon.ravel().tolist(), lat.ravel().tolist())
        rows, cols = self._rio.transform.rowcol(any_ds.transform, xs, ys)
        rows, cols = np.asarray(rows), np.asarray(cols)
        r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
        win = self._rio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        out = {}
        for p in PROPS:
            acc = np.zeros(25)
            wsum = np.zeros(25)
            for d, w in DEPTHS:
                ds = self.ds[(p, d)]
                assert ds.transform == any_ds.transform
                arr = ds.read(1, window=win, boundless=True, fill_value=NODATA)
                v = arr[rows - r0, cols - c0].astype(float).reshape(25, -1)
                v[v == NODATA] = np.nan
                with np.errstate(all="ignore"):
                    m = np.nanmean(v, axis=1)
                ok = ~np.isnan(m)
                acc[ok] += w * m[ok]
                wsum[ok] += w
            with np.errstate(all="ignore"):
                out[p] = np.where(wsum > 0, acc / wsum, np.nan)
        return out


def tile_doc(tile: Tile, values: dict[str, np.ndarray]) -> dict:
    sand = values["sand"] / 10.0            # g/kg → %
    clay = values["clay"] / 10.0
    om = values["soc"] / 100.0 * OM_PER_SOC  # dg/kg → % SOC → % OM
    wp, fc = saxton_rawls(sand, clay, om)
    pts = []
    for k in range(25):
        if np.isnan(sand[k]) or np.isnan(clay[k]) or np.isnan(om[k]):
            pts.append(None)
            continue
        pts.append({"sand": int(round(sand[k])), "clay": int(round(clay[k])), "om": round(float(om[k]), 1),
                    "fc": round(float(fc[k]), 2), "wp": round(float(wp[k]), 2)})
    return {"v": 1, "tile": tile.id, "p": pts}


def write_soil(out_root: Path, tiles: Iterable[Tile | str], skip_existing: bool = True,
               log=print) -> dict[str, float]:
    """Write `soil/{tile}.json` for each tile; returns {tile_id: seconds}. Sort tiles for cache locality."""
    tiles = sorted(Tile.from_id(t) if isinstance(t, str) else t for t in tiles)
    out_dir = Path(out_root) / "soil"
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    with SoilGrids() as sg:
        for t in tiles:
            path = out_dir / f"{t.id}.json"
            if skip_existing and path.exists():
                continue
            t0 = time.time()
            doc = tile_doc(t, sg.tile_values(t))
            path.write_text(json.dumps(doc, separators=(",", ":")))
            timings[t.id] = time.time() - t0
            log(f"soil {t.id}: {timings[t.id]:.2f} s")
    return timings


if __name__ == "__main__":   # python -m agrotime_pipeline.soil OUT_ROOT TILE [TILE …]
    import sys
    write_soil(Path(sys.argv[1]), sys.argv[2:], skip_existing=False)
