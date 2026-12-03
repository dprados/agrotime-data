"""AEMET OpenData automatic stations: hourly rain gauges for the observed rain (contract §8).

API (https://opendata.aemet.es, Swagger at /dist/index.html, spec /AEMET_OpenData_specification.json):
every call is two-step. ``GET {base}/api/...`` with the header ``api_key`` answers JSON
``{"descripcion", "estado", "datos", "metadatos"}``; the content is a second GET of the ``datos`` URL
(JSON, served as ISO-8859-15). The API limits the request rate per key (HTTP 429, also as
``estado: 429`` in the body): we back off and retry, and a run makes 2 requests (4 with the
validation). ``metadatos`` describes the fields; we read it when validating, never in the daily run.

Endpoints used:
- ``/api/observacion/convencional/todas``: hourly observations of all automatic stations "de las
  últimas 12 horas" (Swagger). Per record: ``idema``, ``lat``, ``lon`` (decimal degrees), ``fint``
  (UTC time of the observation, ISO) and ``prec``: rain in mm measured by the gauge in the 60
  minutes before ``fint`` (metadatos; see ``README.md`` «Observed rain»). So ``fint`` is the END of
  the hour, the same convention as the OPERA ``ACRR`` files and our store.
- ``/api/valores/climatologicos/diarios/datos/fechaini/{a}/fechafin/{b}/todasestaciones``: daily
  climatological values (validation only): ``indicativo``, ``fecha``, ``prec`` (mm of the
  07–07 UTC day starting on ``fecha``; decimal comma, ``Ip`` = < 0.1 mm, ``Acum`` = not separable).

QC per hourly value (``parse_observations``): missing ``prec`` → no value; negative → missing;
> ``MAX_MM_H`` (100 mm/h, above Spain's hourly records) → missing; a station repeating the same
value ≥ ``STUCK_MIN_MM`` for ≥ ``STUCK_HOURS`` consecutive hours → those hours missing (a stuck
sensor or a re-sent message). The feed carries no quality flags. Station-level QC against the
neighbours (blocked or "always wet" gauges) needs the stored window: ``suspect_stations``.

Licence: AEMET's legal notice allows commercial and non-commercial reuse; a value-added service
must name AEMET as the owner («Fuente: AEMET») and must not suggest that AEMET endorses it.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import time
from dataclasses import dataclass

import numpy as np
import requests

from .base import USER_AGENT, log

BASE = "https://opendata.aemet.es/opendata"
OBS_PATH = "/api/observacion/convencional/todas"
DAILY_PATH = "/api/valores/climatologicos/diarios/datos/fechaini/{a}/fechafin/{b}/todasestaciones"
H = 3600
MAX_MM_H = 100.0
STUCK_HOURS = 6
STUCK_MIN_MM = 0.3
MISSING = -1
RETAIN_DAYS = 32


class AemetError(RuntimeError):
    pass


def api_key() -> str | None:
    """The key from ``AEMET_API_KEY`` (CI secret) or the file named by ``AEMET_API_KEY_FILE``.

    Never logged. None when there is no key: the caller then runs radar-only.
    """
    k = os.environ.get("AEMET_API_KEY", "").strip()
    if k:
        return k
    path = os.environ.get("AEMET_API_KEY_FILE", "").strip()
    if path and os.path.exists(path):
        with open(path) as fh:
            k = fh.read().strip()
        return k or None
    return None


def key_expiry(key: str | None) -> str | None:
    """Expiry date (YYYY-MM-DD, UTC) read from the key itself: AEMET keys are JWTs with `exp`.
    Only the date leaves this function, never the key. None if it can't be read."""
    if not key or key.count(".") != 2:
        return None
    try:
        import base64
        part = key.split(".")[1]
        part += "=" * (-len(part) % 4)
        exp = json.loads(base64.urlsafe_b64decode(part)).get("exp")
        return dt.datetime.fromtimestamp(int(exp), dt.timezone.utc).date().isoformat() if exp else None
    except Exception:  # noqa: BLE001
        return None


class Client:
    """Two-step AEMET client with timeouts, retries and 429 back-off. Counts requests."""

    def __init__(self, key: str, timeout: float = 60.0, tries: int = 5, backoff_s: float = 10.0,
                 sleep=time.sleep):
        self.key = key
        self.timeout = timeout
        self.tries = tries
        self.backoff_s = backoff_s
        self.sleep = sleep
        self.requests = 0
        self.s = requests.Session()
        self.s.headers["User-Agent"] = USER_AGENT

    def _get(self, url: str, with_key: bool) -> requests.Response:
        headers = {"api_key": self.key} if with_key else {}
        last = None
        for attempt in range(self.tries):
            wait = self.backoff_s * (2 ** attempt)
            try:
                self.requests += 1
                r = self.s.get(url, headers=headers, timeout=self.timeout)
            except requests.RequestException as e:      # timeouts, resets: retry
                last = f"{type(e).__name__}"
                self.sleep(min(wait, 60))
                continue
            if r.status_code == 429 or r.status_code >= 500:
                ra = r.headers.get("Retry-After", "")
                last = f"HTTP {r.status_code}"
                self.sleep(min(float(ra) if ra.isdigit() else wait, 90))
                continue
            return r
        raise AemetError(f"AEMET: {last} after {self.tries} tries")

    def get(self, path: str, empty_ok: bool = False) -> list | dict:
        """Two-step request -> decoded content of ``datos``. With `empty_ok`, AEMET's
        ``estado: 404`` («No hay datos que satisfagan esos criterios») returns []."""
        for attempt in range(self.tries):
            r = self._get(BASE + path, with_key=True)
            try:
                head = r.json()
            except ValueError:
                raise AemetError(f"AEMET: HTTP {r.status_code}, not JSON") from None
            estado = int(head.get("estado", r.status_code) or 0)
            if estado == 429:
                self.sleep(min(self.backoff_s * (2 ** attempt), 90))
                continue
            if estado == 404 and empty_ok:
                return []
            if estado != 200 or not head.get("datos"):
                raise AemetError(f"AEMET: estado {estado}: {str(head.get('descripcion', ''))[:120]}")
            return decode(self._get(head["datos"], with_key=False).content)
        raise AemetError("AEMET: rate limited")

    def get_meta(self, path: str) -> dict:
        """The ``metadatos`` document of an endpoint (field descriptions). The request must
        return data: a 404 «no hay datos» (e.g. a day not published yet) has no ``metadatos``."""
        head = self._get(BASE + path, with_key=True).json()
        if not head.get("metadatos"):
            raise AemetError(f"AEMET: estado {head.get('estado')}: no metadatos")
        return decode(self._get(head["metadatos"], with_key=False).content)


def decode(raw: bytes):
    """AEMET serves its JSON as ISO-8859-15 (UTF-8 also accepted)."""
    try:
        txt = raw.decode("utf-8")
    except UnicodeDecodeError:
        txt = raw.decode("iso-8859-15")
    return json.loads(txt)


# ------------------------------------------------------------------ parsing and QC
def parse_time(s: str) -> int | None:
    """``fint`` -> UNIX s (UTC). Accepts ``…+0000``, ``…Z`` and naive (UTC) ISO strings."""
    if not s:
        return None
    s = str(s).strip().replace("Z", "+00:00")
    if len(s) >= 5 and s[-5] in "+-" and s[-3] != ":":
        s = s[:-2] + ":" + s[-2:]
    try:
        t = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return int(t.timestamp())


def _num(x) -> float | None:
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    s = str(x).strip().replace(",", ".")
    if s.lower() == "ip":           # «inapreciable» (< 0.1 mm)
        return 0.0
    try:
        return float(s)
    except ValueError:
        return None


@dataclass
class Hourly:
    """Parsed hourly gauge rain: stations (ids, lat, lon) × hour ends, mm (NaN = missing)."""
    ids: np.ndarray        # (ns,) str
    lat: np.ndarray        # (ns,) float
    lon: np.ndarray
    times: np.ndarray      # (nh,) int64 hour ends, sorted, unique
    mm: np.ndarray         # (ns, nh) float32
    stats: dict


def parse_observations(records: list[dict]) -> Hourly:
    """Records of ``convencional/todas`` -> per station and hour end, deduplicated and QC'd.

    Duplicates (same station and hour): identical values are merged; conflicting values make the
    hour missing (we cannot tell which one is right). Records off the hour are ignored.
    """
    st = {"records": len(records), "no_prec": 0, "off_hour": 0, "negative": 0, "too_high": 0,
          "conflict": 0, "stuck": 0}
    vals: dict[tuple[str, int], float | None] = {}
    pos: dict[str, tuple[float, float]] = {}
    for r in records:
        sid = str(r.get("idema") or "").strip()
        t = parse_time(r.get("fint"))
        la, lo = _num(r.get("lat")), _num(r.get("lon"))
        if not sid or t is None or la is None or lo is None:
            continue
        if t % H:
            st["off_hour"] += 1
            continue
        pos.setdefault(sid, (la, lo))
        p = _num(r.get("prec"))
        if p is None:
            st["no_prec"] += 1
            vals.setdefault((sid, t), None)
            continue
        if p < 0:
            st["negative"] += 1
            p = None
        elif p > MAX_MM_H:
            st["too_high"] += 1
            p = None
        key = (sid, t)
        if key in vals and vals[key] is not None and p is not None and abs(vals[key] - p) > 1e-6:
            st["conflict"] += 1
            vals[key] = float("nan")          # poisoned: stays missing
        elif key not in vals or vals[key] is None:
            vals[key] = p
    ids = np.array(sorted(pos), dtype=str)
    times = np.array(sorted({t for _, t in vals}), dtype=np.int64)
    mm = np.full((len(ids), len(times)), np.nan, dtype=np.float32)
    si = {s: i for i, s in enumerate(ids)}
    ti = {int(t): j for j, t in enumerate(times)}
    for (s, t), p in vals.items():
        if p is not None:
            mm[si[s], ti[t]] = p
    st["stuck"] = int(mask_stuck(times, mm))
    st["stations"] = int(len(ids))
    st["with_rain_data"] = int((~np.isnan(mm)).any(axis=1).sum())
    st["hours"] = int(len(times))
    return Hourly(ids, np.array([pos[s][0] for s in ids]), np.array([pos[s][1] for s in ids]), times, mm, st)


def mask_stuck(times: np.ndarray, mm: np.ndarray, hours: int = STUCK_HOURS, min_mm: float = STUCK_MIN_MM) -> int:
    """In place: runs of ≥ `hours` consecutive hours with the same value ≥ `min_mm` -> NaN."""
    n = 0
    if mm.shape[1] < hours:
        return 0
    contiguous = np.concatenate([[False], np.diff(times) == H])
    for i in range(mm.shape[0]):
        row = mm[i]
        start = 0
        for j in range(1, len(row) + 1):
            same = (j < len(row) and contiguous[j] and not np.isnan(row[j]) and row[j] == row[j - 1]
                    and row[j] >= min_mm)
            if not same:
                if j - start >= hours and not np.isnan(row[start]) and row[start] >= min_mm:
                    row[start:j] = np.nan
                    n += j - start
                start = j
    return n


def parse_daily(records: list[dict]) -> dict[tuple[str, str], float]:
    """Daily climatological values -> {(station, 'YYYY-MM-DD'): mm of the 07–07 UTC day}.

    ``Ip`` (< 0.1 mm) = 0; ``Acum`` and other non-numbers are skipped (missing).
    """
    out = {}
    for r in records:
        sid, day = str(r.get("indicativo") or "").strip(), str(r.get("fecha") or "")[:10]
        p = _num(r.get("prec"))
        if sid and day and p is not None and 0 <= p < 500:
            out[(sid, day)] = p
    return out


# ------------------------------------------------------------------ storage
def to_i16(mm) -> np.ndarray:
    mm = np.asarray(mm, dtype=np.float32)
    return np.where(np.isnan(mm), MISSING, np.rint(np.clip(mm, 0, 300) * 100)).astype(np.int16)


@dataclass
class GaugeStore:
    """``state/obs/gauges.npz``: ids, lat, lon (ns,), times (nh,) hour ends, p (ns, nh) int16
    hundredths of mm, −1 = missing (not fetched, no gauge or rejected). ≤ 32 days."""
    ids: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    times: np.ndarray
    p: np.ndarray
    daily: object = None        # the DailyStore loaded alongside (not saved here)

    @classmethod
    def empty(cls) -> "GaugeStore":
        return cls(np.zeros(0, dtype=str), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64),
                   np.zeros((0, 0), dtype=np.int16))

    @classmethod
    def load(cls, path: str) -> "GaugeStore":
        if not os.path.exists(path):
            return cls.empty()
        z = np.load(path, allow_pickle=False)
        return cls(z["ids"].astype(str), z["lat"].astype(float), z["lon"].astype(float),
                   z["times"].astype(np.int64), z["p"].astype(np.int16))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, ids=self.ids, lat=self.lat, lon=self.lon, times=self.times, p=self.p)
        os.replace(tmp, path)

    def mm(self) -> np.ndarray:
        return np.where(self.p >= 0, self.p / 100.0, np.nan).astype(np.float32)

    def merge(self, h: Hourly) -> int:
        """Add a fetch. Stored values win; new values only fill missing cells. -> cells filled."""
        ids = list(self.ids)
        idx = {s: i for i, s in enumerate(ids)}
        lat, lon = list(self.lat), list(self.lon)
        for s, la, lo in zip(h.ids, h.lat, h.lon):
            if s not in idx:
                idx[s] = len(ids)
                ids.append(s)
                lat.append(la)
                lon.append(lo)
        times = np.union1d(self.times, h.times).astype(np.int64)
        p = np.full((len(ids), len(times)), MISSING, dtype=np.int16)
        if self.p.size:
            p[np.ix_(np.arange(len(self.ids)), np.searchsorted(times, self.times))] = self.p
        new = to_i16(h.mm)
        rows = np.array([idx[s] for s in h.ids], dtype=int)
        cols = np.searchsorted(times, h.times)
        filled = 0
        if len(rows) and len(cols):
            cur = p[np.ix_(rows, cols)]
            take = (cur < 0) & (new >= 0)
            filled = int(take.sum())
            p[np.ix_(rows, cols)] = np.where(take, new, cur)
        self.ids, self.lat, self.lon = np.array(ids, dtype=str), np.array(lat, float), np.array(lon, float)
        self.times, self.p = times, p
        return filled

    def merge_store(self, other: "GaugeStore") -> int:
        """Add another store (e.g. the 3-hourly collector's). Stored values win. -> cells filled."""
        if not len(other.ids) or not len(other.times):
            return 0
        return self.merge(Hourly(other.ids, other.lat, other.lon, other.times, other.mm(), {}))

    def prune(self, now_ts: int, days: int = RETAIN_DAYS) -> int:
        """Drop hours older than `days` and stations without any value left."""
        keep = self.times > now_ts - days * 86400
        n = int((~keep).sum())
        self.times, self.p = self.times[keep], self.p[:, keep]
        alive = (self.p >= 0).any(axis=1) if self.p.shape[1] else np.zeros(len(self.ids), bool)
        self.ids, self.lat, self.lon, self.p = self.ids[alive], self.lat[alive], self.lon[alive], self.p[alive]
        return n


def fetch_hourly(client: Client) -> Hourly:
    data = client.get(OBS_PATH)
    if not isinstance(data, list):
        raise AemetError("AEMET: unexpected observations payload")
    return parse_observations(data)


INVENTORY_PATH = "/api/valores/climatologicos/inventarioestaciones/todasestaciones"


def dms(s: str) -> float | None:
    """Inventory coordinates ``DDMMSSH`` / ``DDDMMSSH`` (H = N/S/E/W) -> decimal degrees."""
    s = str(s or "").strip()
    if len(s) < 7 or s[-1].upper() not in "NSEW" or not s[:-1].isdigit():
        return None
    d = s[:-1]
    v = int(d[:-4]) + int(d[-4:-2]) / 60 + int(d[-2:]) / 3600
    return -v if s[-1].upper() in "SW" else v


def fetch_inventory(client: Client) -> dict[str, tuple[float, float]]:
    out = {}
    for r in client.get(INVENTORY_PATH):
        la, lo = dms(r.get("latitud")), dms(r.get("longitud"))
        if r.get("indicativo") and la is not None and lo is not None:
            out[str(r["indicativo"]).strip()] = (la, lo)
    return out


def fetch_daily(client: Client, first: dt.date, last: dt.date) -> dict[tuple[str, str], float]:
    """Daily totals (07–07 UTC of ``fecha``) of all stations; days not published yet are absent."""
    a, b = f"{first.isoformat()}T00:00:00UTC", f"{last.isoformat()}T23:59:59UTC"
    return parse_daily(client.get(DAILY_PATH.format(a=a, b=b), empty_ok=True))


# ------------------------------------------------------------------ daily climatological store
DAILY_DAYS = 30            # days kept and wanted (today − 30 … today − 1)
DAILY_CHUNK = 15           # days per request
DAILY_RECENT = 8           # the last 8 days may still be incomplete: refetched (≤ 1 a day) until full
DAILY_REFETCH_S = 20 * H
INVENTORY_EVERY_S = 7 * 86400


@dataclass
class DailyStore:
    """``state/obs/gauges_daily.npz``: AEMET daily climatological rain (07–07 UTC of each day).

    ids, lat, lon (ns,); days (nd,) int32 ordinals, sorted; p (ns, nd) int16 0.01 mm, −1 missing;
    fetched (nd,) int64 UNIX s of the last fetch of each day; inv_ts = last inventory fetch."""
    ids: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    days: np.ndarray
    p: np.ndarray
    fetched: np.ndarray
    inv_ts: int = 0

    @classmethod
    def empty(cls) -> "DailyStore":
        return cls(np.zeros(0, dtype=str), np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int32),
                   np.zeros((0, 0), dtype=np.int16), np.zeros(0, dtype=np.int64))

    @classmethod
    def load(cls, path: str) -> "DailyStore":
        if not os.path.exists(path):
            return cls.empty()
        z = np.load(path, allow_pickle=False)
        return cls(z["ids"].astype(str), z["lat"].astype(float), z["lon"].astype(float),
                   z["days"].astype(np.int32), z["p"].astype(np.int16), z["fetched"].astype(np.int64),
                   int(z["inv_ts"]))

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, ids=self.ids, lat=self.lat, lon=self.lon, days=self.days, p=self.p,
                            fetched=self.fetched, inv_ts=np.int64(self.inv_ts))
        os.replace(tmp, path)

    def mm(self) -> np.ndarray:
        return np.where(self.p >= 0, self.p / 100.0, np.nan).astype(np.float32)

    def dates(self) -> list[dt.date]:
        return [dt.date.fromordinal(int(d)) for d in self.days]

    def counts(self) -> np.ndarray:
        return (self.p >= 0).sum(axis=0) if self.p.size else np.zeros(len(self.days), dtype=int)

    def merge(self, values: dict[tuple[str, str], float], pos: dict[str, tuple[float, float]],
              days: list[dt.date], now_ts: int) -> int:
        """Store a fetch of `days`: new values replace stored ones (AEMET revises recent days).
        Stations without coordinates in `pos` are skipped. -> values stored."""
        ids = list(self.ids)
        idx = {s: i for i, s in enumerate(ids)}
        lat, lon = list(self.lat), list(self.lon)
        for (sid, _), _v in values.items():
            if sid not in idx and sid in pos:
                idx[sid] = len(ids)
                ids.append(sid)
                lat.append(pos[sid][0])
                lon.append(pos[sid][1])
        alld = np.union1d(self.days, np.array([d.toordinal() for d in days], dtype=np.int32)).astype(np.int32)
        p = np.full((len(ids), len(alld)), MISSING, dtype=np.int16)
        fetched = np.zeros(len(alld), dtype=np.int64)
        if len(self.days):
            cols = np.searchsorted(alld, self.days)
            if self.p.size:
                p[np.ix_(np.arange(len(self.ids)), cols)] = self.p
            fetched[cols] = self.fetched
        di = {int(d): k for k, d in enumerate(alld)}
        for d in days:                       # a refetched day is replaced as a whole
            p[:, di[d.toordinal()]] = MISSING
            fetched[di[d.toordinal()]] = now_ts
        n = 0
        for (sid, day), v in values.items():
            k = di.get(dt.date.fromisoformat(day).toordinal())
            if sid in idx and k is not None:
                p[idx[sid], k] = to_i16(np.array([v]))[0]
                n += 1
        self.ids, self.lat, self.lon = np.array(ids, dtype=str), np.array(lat, float), np.array(lon, float)
        self.days, self.p, self.fetched = alld, p, fetched
        return n

    def prune(self, today: dt.date, days: int = DAILY_DAYS + 2) -> None:
        keep = self.days >= (today - dt.timedelta(days=days)).toordinal()
        self.days, self.p, self.fetched = self.days[keep], self.p[:, keep], self.fetched[keep]

    def to_fetch(self, today: dt.date, now_ts: int) -> list[dt.date]:
        """Days of the wanted window that are missing, or recent and incomplete (fewer stations
        than 90 % of the median of the older days) and not fetched in the last 20 h."""
        want = [today - dt.timedelta(days=k) for k in range(DAILY_DAYS, 0, -1)]
        have = {int(d): k for k, d in enumerate(self.days)}
        cnt = self.counts()
        old = [cnt[have[d.toordinal()]] for d in want[:-DAILY_RECENT] if d.toordinal() in have]
        full = 0.9 * float(np.median(old)) if old else float("inf")
        out = []
        for d in want:
            k = have.get(d.toordinal())
            if k is None:
                out.append(d)
                continue
            if ((today - d).days <= DAILY_RECENT or cnt[k] == 0) and cnt[k] < full \
                    and now_ts - int(self.fetched[k]) >= DAILY_REFETCH_S:
                out.append(d)
        return out


def chunks(days: list[dt.date], size: int = DAILY_CHUNK) -> list[tuple[dt.date, dt.date]]:
    """Contiguous runs of `days`, split into ranges of ≤ `size` days."""
    out = []
    for d in sorted(days):
        if out and (d - out[-1][1]).days == 1 and (d - out[-1][0]).days < size:
            out[-1] = (out[-1][0], d)
        else:
            out.append((d, d))
    return out


def update_daily(path: str, client: Client, today: dt.date, pos: dict[str, tuple[float, float]],
                 now_ts: int | None = None) -> tuple[DailyStore, dict]:
    """Fetch the daily totals the store lacks (see ``to_fetch``); coordinates from `pos` (the hourly
    stations), else the stored ones, else the inventory (≤ once a week). Saves. -> (store, report)."""
    now_ts = now_ts if now_ts is not None else int(time.time())
    ds = DailyStore.load(path)
    ds.prune(today)
    todo = ds.to_fetch(today, now_ts)
    r0 = client.requests
    values: dict = {}
    for a, b in chunks(todo):
        values.update(fetch_daily(client, a, b))
    known = {**{s: (la, lo) for s, la, lo in zip(ds.ids, ds.lat, ds.lon)}, **pos}
    unknown = {s for s, _ in values if s not in known}
    if unknown and now_ts - ds.inv_ts >= INVENTORY_EVERY_S:
        known = {**fetch_inventory(client), **known}
        ds.inv_ts = now_ts
    n = ds.merge(values, known, todo, now_ts) if todo else 0
    ds.save(path)
    days = ds.dates()
    return ds, {"fetched_days": len(todo), "values": n, "requests": client.requests - r0,
                "stations": int(len(ds.ids)), "days": [days[0].isoformat(), days[-1].isoformat()] if days else None,
                "last_full_day": next((d.isoformat() for d, c in zip(reversed(days), reversed(ds.counts().tolist()))
                                       if c >= 0.9 * np.median(ds.counts())), None) if days else None}


# ------------------------------------------------------------------ geometry and station QC
def km_matrix(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distances (km) between two sets of points -> (n1, n2)."""
    la1, lo1 = np.radians(np.asarray(lat1, float))[:, None], np.radians(np.asarray(lon1, float))[:, None]
    la2, lo2 = np.radians(np.asarray(lat2, float))[None, :], np.radians(np.asarray(lon2, float))[None, :]
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


SUSPECT_RADIUS_KM = 25.0
SUSPECT_MIN_MM = 10.0


def suspect_stations(lat, lon, mm: np.ndarray, radius_km: float = SUSPECT_RADIUS_KM,
                     min_mm: float = SUSPECT_MIN_MM, min_steps: int = 24) -> np.ndarray:
    """(ns,) bool: gauges that disagree grossly with their neighbours over the stored window.

    Over the hours when the station and ≥ 2 neighbours within `radius_km` are valid, compare the
    station total with the sum of the neighbours' hourly median: *blocked* if the neighbours got ≥ `min_mm` and
    the station < 10 % of it; *spurious* if the station got ≥ `min_mm` and > 5 × the neighbours
    + `min_mm`. Real showers can do either for a few hours, not over days.
    """
    ns = len(lat)
    out = np.zeros(ns, dtype=bool)
    if ns < 3 or mm.shape[1] == 0:
        return out
    d = km_matrix(lat, lon, lat, lon)
    np.fill_diagonal(d, np.inf)
    ok = ~np.isnan(mm)
    for i in range(ns):
        nb = np.nonzero(d[i] <= radius_km)[0]
        if len(nb) < 2:
            continue
        hrs = ok[i] & (ok[nb].sum(axis=0) >= 2)
        if hrs.sum() < min_steps:
            continue
        own = float(np.nansum(mm[i, hrs]))
        nbr = float(np.nanmedian(np.where(ok[nb][:, hrs], mm[nb][:, hrs], np.nan), axis=0).sum())
        if (nbr >= min_mm and own < 0.1 * nbr) or (own >= min_mm and own > 5 * nbr + min_mm):
            out[i] = True
    return out


def collect(path: str, now: dt.datetime | None = None) -> dict:
    """3-hourly collector (workflow «Gauges»): AEMET serves only the last ~12 h, and Daily runs every
    ~12 h with possible delays, so a light job keeps every hour. Same store format as Daily's."""
    key = api_key()
    if not key:
        return {"ok": False, "detail": "no AEMET_API_KEY"}
    client = Client(key)
    gs = GaugeStore.load(path)
    h = fetch_hourly(client)
    filled = gs.merge(h)
    now = now or dt.datetime.now(dt.timezone.utc)
    pruned = gs.prune(int(now.timestamp()))
    gs.save(path)
    return {"ok": True, "requests": client.requests, "fetched_hours": int(len(h.times)), "filled": filled,
            "pruned_hours": pruned, "stored_hours": int(len(gs.times)), "stations": int(len(gs.ids))}


if __name__ == "__main__":  # python -m agrotime_pipeline.sources.aemet collect <store.npz>
    import json as _json
    import sys as _sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(_sys.argv) >= 3 and _sys.argv[1] == "collect":
        print(_json.dumps(collect(_sys.argv[2])))
    else:
        print("usage: python -m agrotime_pipeline.sources.aemet collect <store.npz>")
        _sys.exit(2)

