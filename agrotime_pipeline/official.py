"""Official warnings from MeteoAlarm → `alerts/official.json` (docs/data-schema.md §5).

Sources
-------
* Warnings: MeteoAlarm JSON feeds, one per country,
  `https://feeds.meteoalarm.org/api/v1/warnings/feeds-{spain,portugal,italy,malta}`.
  Each warning is a CAP 1.2 alert (MeteoAlarm CAP profile v2.0) whose `info[].area[].geocode`
  carries an `EMMA_ID`; the feeds carry no polygons.
* Zone geometry: the official MeteoAlarm geocode file (GeoJSON, CRS84, one feature per EMMA_ID),
  published by the MeteoAlarm PM group at
  `https://gitlab.com/meteoalarm-pm-group/documents/-/raw/master/MeteoAlarm_Geocodes_<date>.json`
  (linked from the "Redistribution hub / re-user area" of meteoalarm.org). We keep a trimmed copy for
  ES/PT/IT/MT in `data/emma_zones/` (see `build_zone_cache`). Refresh it when MeteoAlarm publishes a
  new file (the feeds then start using codes our cache does not know: `build_official` logs them).

Licence (MeteoAlarm Terms and Conditions §5, checked 2026-12-01 at
https://meteoalarm.org/en/live/page/terms-and-conditions):
  "All Information on the MeteoAlarm Website may be used and redistributed under terms equivalent to
  the Creative Commons Attribution 4.0 International License (CC BY 4.0)", with extra requirements:
  - no material change of the redistributed information (we keep texts verbatim, in the source language);
  - single-country information must show the name of the national service (`src`), multi-country
    information "EUMETNET – MeteoAlarm";
  - include the time of issue (`sent`, optional field added within v1);
  - internet applications must link to https://meteoalarm.org/en/live/ and publish the disclaimer:
    "Time delays between this website and the www.meteoalarm.org website are possible. For the most
    up-to-date awareness information as published by the participating National Meteorological and
    Hydrological Services, please refer to www.meteoalarm.org."
  - operational redistribution must be real time (average delay < 5 min, never > 10 min).
    NOTE: an hourly batch pipeline does not meet that last clause; see the delivery report.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests

from .tiles import TILE_TENTHS, Tile, point_id

log = logging.getLogger(__name__)

FEEDS = {
    "ES": "https://feeds.meteoalarm.org/api/v1/warnings/feeds-spain",
    "PT": "https://feeds.meteoalarm.org/api/v1/warnings/feeds-portugal",
    "IT": "https://feeds.meteoalarm.org/api/v1/warnings/feeds-italy",
    "MT": "https://feeds.meteoalarm.org/api/v1/warnings/feeds-malta",
}
GEOCODES_URL = ("https://gitlab.com/meteoalarm-pm-group/documents/-/raw/master/"
                "MeteoAlarm_Geocodes_2026_11_13.json")
ZONES_PATH = Path(__file__).resolve().parent.parent / "data" / "emma_zones" / "emma_zones.json"
COUNTRIES = ("ES", "PT", "IT", "MT")

# Short names of the national services (the terms require showing the issuing service).
SOURCES = {"ES": "AEMET", "PT": "IPMA", "IT": "Aeronautica Militare", "MT": "Malta Met Office"}
LANG = {"ES": "es", "PT": "pt", "IT": "it", "MT": "en"}
LEVELS = {"2": "yellow", "3": "orange", "4": "red"}
SEVERITY = {"Moderate": "yellow", "Severe": "orange", "Extreme": "red"}
# MeteoAlarm awareness types that say nothing to a farm inland: 7 coastal event, 14 marine hazard.
SKIP_TYPES = frozenset({"7", "14"})
METEOALARM_LINK = "https://meteoalarm.org/en/live/"


# --------------------------------------------------------------------------------------------
# Zone geometry
# --------------------------------------------------------------------------------------------

def build_zone_cache(src: str | Path = GEOCODES_URL, out: Path = ZONES_PATH, ndigits: int = 4) -> Path:
    """Download (or read) the MeteoAlarm geocode file and keep ES/PT/IT/MT zones, rounded to 1e-4°."""
    if str(src).startswith("http"):
        r = requests.get(str(src), timeout=300)
        r.raise_for_status()
        data = r.json()
    else:
        data = json.loads(Path(src).read_text())
    zones = {}
    for f in data["features"]:
        p = f["properties"]
        if p.get("country") not in COUNTRIES or p.get("type", "EMMA_ID") != "EMMA_ID":
            continue
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings = [[[round(x, ndigits), round(y, ndigits)] for x, y, *_ in ring] for poly in polys for ring in poly]
        zones[p["code"]] = {"name": p.get("name"), "country": p["country"], "rings": rings}
    out.parent.mkdir(parents=True, exist_ok=True)
    doc = {"source": GEOCODES_URL if not str(src).startswith("http") else str(src), "license": "MeteoAlarm/EUMETNET, CC BY 4.0-equivalent terms "
           "(https://meteoalarm.org/en/live/page/terms-and-conditions)",
           "fetched": dt.date.today().isoformat(), "zones": dict(sorted(zones.items()))}
    out.write_text(json.dumps(doc, separators=(",", ":")))
    return out


@lru_cache(maxsize=4)
def load_zones(path: str = str(ZONES_PATH)) -> dict:
    """{EMMA_ID: {"name", "country", "rings": [np.ndarray (n, 2) lon/lat]}}."""
    doc = json.loads(Path(path).read_text())
    return {code: {**z, "rings": [np.asarray(r, dtype=float) for r in z["rings"]]}
            for code, z in doc["zones"].items()}


def points_in_rings(rings: list[np.ndarray], lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Even–odd ray casting over all rings (outer rings and holes, any number of polygons)."""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    inside = np.zeros(lon.shape, dtype=bool)
    for ring in rings:
        x1, y1 = ring[:, 0], ring[:, 1]
        x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
        # edges × points
        cond = (y1[:, None] > lat[None, :]) != (y2[:, None] > lat[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            xin = x1[:, None] + (lat[None, :] - y1[:, None]) * (x2 - x1)[:, None] / (y2 - y1)[:, None]
        crossings = np.count_nonzero(cond & (lon[None, :] < xin), axis=0)
        inside ^= (crossings % 2).astype(bool)
    return inside


SAMPLES_PER_SIDE = 11   # 0.05° sampling inside each tile


def zone_tiles(zone: dict) -> list[str]:
    """Ids of the tiles a zone overlaps (any sample point of the tile inside, or any vertex inside the tile)."""
    allpts = np.concatenate(zone["rings"])
    lo0, la0 = allpts.min(axis=0)
    lo1, la1 = allpts.max(axis=0)
    out = set()
    # tiles holding a vertex (catches zones smaller than the sampling step)
    for lon, lat in allpts:
        out.add(Tile.containing_tenths(math.floor(lat * 10), math.floor(lon * 10)).id)
    step = TILE_TENTHS / 10
    t_lat = np.arange(math.floor(la0 / step) * step, la1 + 1e-9, step)
    t_lon = np.arange(math.floor(lo0 / step) * step, lo1 + 1e-9, step)
    off = np.linspace(0.0, step, SAMPLES_PER_SIDE)
    for a in t_lat:
        for b in t_lon:
            tid = point_id(round(a * 10), round(b * 10))
            if tid in out:
                continue
            gl, gx = np.meshgrid(a + off, b + off, indexing="ij")
            if points_in_rings(zone["rings"], gx.ravel(), gl.ravel()).any():
                out.add(tid)
    return sorted(out)


_TILE_CACHE: dict[tuple[str, str], list[str]] = {}


def tiles_for(code: str, zones: dict, zones_key: str = "default") -> list[str]:
    k = (zones_key, code)
    if k not in _TILE_CACHE:
        _TILE_CACHE[k] = zone_tiles(zones[code])
    return _TILE_CACHE[k]


# --------------------------------------------------------------------------------------------
# Warnings
# --------------------------------------------------------------------------------------------

def fetch_feeds(session: requests.Session | None = None, timeout: int = 60) -> dict[str, list]:
    """{country: [warning, …]}. A feed that fails raises (the caller records it in meta.sources)."""
    s = session or requests.Session()
    out = {}
    for c, url in FEEDS.items():
        for attempt in range(3):
            try:
                r = s.get(url, timeout=timeout)
                r.raise_for_status()
                out[c] = r.json().get("warnings", [])
                break
            except (requests.RequestException, ValueError):
                if attempt == 2:
                    raise
    return out


def _parse_time(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def _iso(t: dt.datetime) -> str:
    return t.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _param(info: dict, name: str) -> str | None:
    for p in info.get("parameter", []) or []:
        if p.get("valueName") == name:
            return p.get("value")
    return None


def _level(info: dict) -> str | None:
    v = _param(info, "awareness_level")
    if v:
        return LEVELS.get(v.split(";")[0].strip())
    return SEVERITY.get(info.get("severity", ""))


def _pick_infos(alert: dict, country: str) -> list[dict]:
    """Infos in the national language (fallback: any non-English, then English)."""
    infos = alert.get("info", []) or []
    want = LANG.get(country, "en")
    for pred in (lambda l: l.startswith(want), lambda l: not l.startswith("en"), lambda l: True):
        sel = [i for i in infos if pred((i.get("language") or "en").lower())]
        if sel:
            return sel
    return []


def normalize(feeds: dict[str, list], now: dt.datetime, zones: dict,
              tiles_filter: set[str] | None = None, zones_key: str = "default") -> tuple[list[dict], set[str]]:
    """Warnings → contract items. Returns (items, unknown EMMA codes)."""
    items, unknown = [], set()
    for country, warnings in feeds.items():
        alerts = [w["alert"] for w in warnings if "alert" in w]
        superseded = set()
        for a in alerts:
            for ref in (a.get("references") or "").split():
                parts = ref.split(",")
                if len(parts) >= 2:
                    superseded.add(parts[1])
        for a in alerts:
            if a.get("status", "Actual") != "Actual" or a.get("msgType") == "Cancel":
                continue
            if a["identifier"] in superseded:
                continue
            infos = _pick_infos(a, country)
            for n, info in enumerate(infos):
                lvl = _level(info)
                if lvl is None:
                    continue
                atype = (_param(info, "awareness_type") or "").split(";")[0].strip()
                if atype in SKIP_TYPES:
                    continue
                expires = _parse_time(info.get("expires"))
                if expires is not None and expires <= now:
                    continue
                onset = _parse_time(info.get("onset") or info.get("effective")) or _parse_time(a.get("sent"))
                for area in info.get("area", []) or []:
                    codes = [g["value"] for g in area.get("geocode", []) or [] if g.get("valueName") == "EMMA_ID"]
                    tiles: set[str] = set()
                    for code in codes:
                        if code in zones:
                            tiles.update(tiles_for(code, zones, zones_key))
                        else:
                            unknown.add(code)
                    if tiles_filter is not None:
                        tiles &= tiles_filter
                    if not tiles:
                        continue
                    suffix = "#" + "+".join(codes) if codes else ""
                    if len(infos) > 1:
                        suffix += f"#{n}"
                    sent = _parse_time(a.get("sent"))
                    items.append({
                        "id": a["identifier"] + suffix,
                        "src": SOURCES.get(country) or info.get("senderName") or a.get("sender"),
                        "lvl": lvl,
                        "event": info.get("event") or info.get("headline"),
                        "lang": (info.get("language") or LANG[country])[:2].lower(),
                        "onset": _iso(onset) if onset else None,
                        "expires": _iso(expires) if expires else None,
                        "area": area.get("areaDesc"),
                        "tiles": sorted(tiles),
                        "url": info.get("web") or METEOALARM_LINK,
                        # optional (v1-compatible) fields required by the MeteoAlarm terms / useful to the app
                        "sent": _iso(sent) if sent else None,
                        "desc": info.get("description"),
                    })
    items.sort(key=lambda x: (x["onset"] or "", x["id"]))
    return items, unknown


def build_official(now: dt.datetime | None = None, feeds: dict | None = None, zones_path: Path = ZONES_PATH,
                   tiles_filter: set[str] | None = None, session: requests.Session | None = None) -> dict:
    """Fetch (unless `feeds` is given) and return the `alerts/official.json` document."""
    now = now or dt.datetime.now(dt.timezone.utc)
    zones = load_zones(str(zones_path))
    feeds = feeds if feeds is not None else fetch_feeds(session)
    items, unknown = normalize(feeds, now, zones, tiles_filter, zones_key=str(zones_path))
    if unknown:
        log.warning("MeteoAlarm codes missing from %s (refresh with build_zone_cache): %s",
                    zones_path, ", ".join(sorted(unknown)))
    return {"v": 1, "generated": _iso(now), "items": items}


def write_official(out_root: Path, doc: dict) -> Path:
    p = Path(out_root) / "alerts" / "official.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
    return p


if __name__ == "__main__":   # python -m agrotime_pipeline.official [out_root] | --zones
    import sys
    logging.basicConfig(level=logging.INFO)
    if sys.argv[1:2] == ["--zones"]:
        print(build_zone_cache(sys.argv[2] if len(sys.argv) > 2 else GEOCODES_URL))
    else:
        doc = build_official()
        print(write_official(Path(sys.argv[1] if len(sys.argv) > 1 else "out"), doc), len(doc["items"]))
