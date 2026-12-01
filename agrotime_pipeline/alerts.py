"""Push alerts through CloudKit (docs/data-schema.md §6).

Input (from the forecast step), per point id (§1, also the CloudKit `celda`):
    series[pid] = {"t": [...], "skt": [...], "wg": [...]}   # °C, °C, km/h; None = no data
with value `n` valid at `t0 + n*3600` (UNIX s; hourly; at least the next 36 h), and
    treat[pid] = TreatWindow | bool | None
the `tratar_manana` decision computed by the forecast step: a TreatWindow (or True) when tomorrow has
≥ 3 h in a row in green (general profile, 6–20 h local), False/None otherwise.

One record per (celda, family, Madrid date; for frost, the date of the morning ending the night): `tipo` ∈ helada_aire, helada_suelo, viento, tratar_manana,
with `valor` = air minimum / surface minimum (°C, 1 decimal) / strongest gust (km/h, integer) / hours
of the window. The app subscribes with `celda == X AND tipo == T AND valor <= U` (or `>=` for wind and
the window), U being its own threshold (crop, stage, altitude), firing on creation and update.

Flow: `detect_events` → `send_alerts` (ledger `state/alerts.json`, create / update / cleanup, dry run).
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import math
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence
from zoneinfo import ZoneInfo

import numpy as np

from . import official

log = logging.getLogger(__name__)

MADRID = ZoneInfo("Europe/Madrid")
HORIZON_H = 36
LEDGER_DAYS = 3
RECORD_TYPE = "Aviso"

FROST_WRITE_BELOW = 2.0      # °C: write a frost record when the minimum is below this (app U ≤ 2: plots up to ~300 m above the model point)
WIND_WRITE_FROM = 40.0       # km/h: write a wind record when the strongest gust reaches this
TREAT_MIN_HOURS = 3
NIGHT_SHIFT_H = 12           # frost keys use the night: Madrid date of (hour + 12 h) = its morning
WIND_STEP = 5                # app thresholds for wind are multiples of 5 km/h (frost: whole °C)
FAMILIES = ("helada_aire", "helada_suelo", "viento", "tratar_manana")


@dataclass(frozen=True)
class TreatWindow:
    start: int    # UNIX s, first green hour
    end: int      # UNIX s, end of the last green hour (exclusive)


@dataclass
class Event:
    celda: str
    tipo: str
    fecha: str          # local date (Europe/Madrid) of the event, YYYY-MM-DD
    inicio: int         # UNIX s: hour of the minimum / gust / window start
    valor: float        # °C (1 decimal), km/h (integer) or hours of the window
    lang: str
    titulo: str
    mensaje: str

    @property
    def clave(self) -> str:
        return f"{self.celda}|{self.tipo}|{self.fecha}"

    @property
    def record_name(self) -> str:
        # deterministic: the same key always maps to the same record (create once, then update)
        return "aviso_" + re.sub(r"[^A-Za-z0-9_.-]", "_", self.clave.replace("|", "__"))

    def record(self) -> dict:
        return {"recordType": RECORD_TYPE, "recordName": self.record_name, "fields": {
            "celda": self.celda, "tipo": self.tipo, "titulo": self.titulo, "mensaje": self.mensaje,
            "inicio": dt.datetime.fromtimestamp(self.inicio, dt.timezone.utc),
            "valor": float(self.valor), "clave": self.clave}}


def worse_enough(tipo: str, new: float, last: float) -> bool:
    """Update the record when a later run gets worse across a threshold some app may use.

    App thresholds are whole °C for frost (subscription `valor <= U`) and multiples of 5 km/h for
    wind (`valor >= U`). Frost: some integer U with new <= U < last. Wind: some multiple of 5 U with
    last < U <= new. So nobody misses the crossing of their threshold, and at most one update per
    degree / 5 km/h.
    """
    eps = 1e-6
    if tipo.startswith("helada_"):
        return math.ceil(round(new, 1) - eps) < round(last, 1) - eps
    if tipo == "viento":
        return math.floor(new / WIND_STEP + eps) * WIND_STEP > last + eps
    return False


# --------------------------------------------------------------------------------------------
# Country, language and local time of a point
# --------------------------------------------------------------------------------------------

def _parse_pid(pid: str) -> tuple[float, float]:
    a, b = pid.split("_")[-2:]
    return float(a), float(b)


@lru_cache(maxsize=1)
def _zone_index():
    zones = official.load_zones()
    items = []
    for code, z in zones.items():
        pts = np.concatenate(z["rings"])
        items.append((z["country"], z["rings"], pts.min(axis=0), pts.max(axis=0)))
    verts = np.concatenate([np.concatenate(z["rings"]) for z in zones.values()])
    vcountry = np.concatenate([[z["country"]] * sum(len(r) for r in z["rings"]) for z in zones.values()])
    return items, verts, vcountry


@lru_cache(maxsize=None)
def country_of(pid: str) -> str:
    """ES / PT / IT / MT from the MeteoAlarm zones (nearest zone for points at sea or abroad)."""
    lat, lon = _parse_pid(pid)
    items, verts, vcountry = _zone_index()
    for country, rings, lo, hi in items:
        if lo[0] <= lon <= hi[0] and lo[1] <= lat <= hi[1]:
            if official.points_in_rings(rings, np.array([lon]), np.array([lat]))[0]:
                return country
    d = (verts[:, 0] - lon) ** 2 * math.cos(math.radians(lat)) ** 2 + (verts[:, 1] - lat) ** 2
    return str(vcountry[int(np.argmin(d))])


def _lang(pid: str) -> str:
    c = country_of(pid)
    return "pt" if c == "PT" else "it" if c == "IT" else "es"   # Malta and abroad → es (contract)


def tz_of(pid: str) -> ZoneInfo:
    """Civil time zone of the point, for the hour shown in the message (the key uses Madrid dates)."""
    lat, lon = _parse_pid(pid)
    c = country_of(pid)
    if c == "PT":
        if lon < -20:
            return ZoneInfo("Atlantic/Azores")
        if lat < 34:
            return ZoneInfo("Atlantic/Madeira")
        return ZoneInfo("Europe/Lisbon")
    if c in ("IT", "MT"):
        return ZoneInfo("Europe/Rome")
    if lat < 30 and lon < -12:
        return ZoneInfo("Atlantic/Canary")
    return MADRID


# --------------------------------------------------------------------------------------------
# Texts (es / pt / it). Short, with the figure and the hour, written natively.
# --------------------------------------------------------------------------------------------

DAYS = {
    "es": ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"],
    "pt": ["segunda-feira", "terça-feira", "quarta-feira", "quinta-feira", "sexta-feira", "sábado", "domingo"],
    "it": ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"],
}
EARLY_HOUR = 9               # an event before 9:00 is "de madrugada"


def _on_day(lang: str, wd: int) -> str:
    d = DAYS[lang][wd]
    if lang == "es":
        return f"el {d}"
    if lang == "pt":
        return f"no {d}" if wd >= 5 else f"na {d}"
    return d


def _small_hours_of(lang: str, wd: int) -> str:
    if lang == "es":
        return f"en la madrugada del {DAYS['es'][wd]}"
    if lang == "pt":
        return f"na madrugada de {DAYS['pt'][wd]}"
    return f"nella notte tra {DAYS['it'][(wd - 1) % 7]} e {DAYS['it'][wd]}"


def _when(lang: str, ev: dt.datetime, now: dt.datetime) -> str:
    """Adverbial for an event at local time `ev`, seen at local time `now`."""
    days = (ev.date() - now.date()).days
    early = ev.hour < EARLY_HOUR
    if days <= 0:
        if early:
            return {"es": "esta madrugada", "pt": "esta madrugada", "it": "stamattina presto"}[lang]
        if ev.hour >= 21:
            return {"es": "esta noche", "pt": "esta noite", "it": "stasera"}[lang]
        return {"es": "hoy", "pt": "hoje", "it": "oggi"}[lang]
    if early:
        return _small_hours_of(lang, ev.weekday())
    if days == 1:
        return {"es": "mañana", "pt": "amanhã", "it": "domani"}[lang]
    return _on_day(lang, ev.weekday())


def _clock(t: dt.datetime) -> str:
    return f"{t.hour}:{t.minute:02d}"


def _at(lang: str, t: dt.datetime) -> str:
    """'hacia la 1:00' / 'hacia las 7:00'; 'por volta da 1:00 / das 7:00'; "verso l'1:00 / le 7:00"."""
    if t.hour == 0 and t.minute == 0:
        return {"es": "hacia medianoche", "pt": "por volta da meia-noite", "it": "verso mezzanotte"}[lang]
    one = t.hour == 1
    if lang == "es":
        return ("hacia la " if one else "hacia las ") + _clock(t)
    if lang == "pt":
        return ("por volta da " if one else "por volta das ") + _clock(t)
    return ("verso l'" if one else "verso le ") + _clock(t)


def _span(lang: str, a: dt.datetime, b: dt.datetime) -> str:
    if lang == "es":
        return f"de {_clock(a)} a {_clock(b)}"
    if lang == "pt":
        return f"das {_clock(a)} às {_clock(b)}"
    return f"dalle {_clock(a)} alle {_clock(b)}"


def _deg(v: float) -> str:
    """Always one decimal with a comma and a real minus sign: −1,4 °C, 0,6 °C, 0,0 °C."""
    r = round(v, 1)
    s = f"{abs(r):.1f}".replace(".", ",")
    return ("−" if r < 0 else "") + s + " °C"


TEXTS = {
    "es": {
        "frost_near": "Riesgo de helada {when}", "frost": "Helada {when}", "frost_hard": "Helada fuerte {when}",
        "air": "Mínima de {v} {at}", "soil": "{v} en el suelo {at}",
        "gust": "Rachas de viento {when}", "gust_strong": "Rachas fuertes {when}", "wind_m": "Hasta {v} km/h {at}",
        "treat_t": "Mañana se puede tratar", "treat_m": "Buena ventana {span}",
        "treat_m0": "Habrá al menos 3 horas seguidas con buenas condiciones",
    },
    "pt": {
        "frost_near": "Risco de geada {when}", "frost": "Geada {when}", "frost_hard": "Geada forte {when}",
        "air": "Mínima de {v} {at}", "soil": "{v} junto ao solo {at}",
        "gust": "Rajadas de vento {when}", "gust_strong": "Rajadas fortes {when}", "wind_m": "Até {v} km/h {at}",
        "treat_t": "Amanhã dá para tratar", "treat_m": "Boa janela {span}",
        "treat_m0": "Vai haver pelo menos 3 horas seguidas com boas condições",
    },
    "it": {
        "frost_near": "Rischio di gelata {when}", "frost": "Gelata {when}", "frost_hard": "Gelata intensa {when}",
        "air": "Minima di {v} {at}", "soil": "{v} al suolo {at}",
        "gust": "Raffiche di vento {when}", "gust_strong": "Raffiche forti {when}", "wind_m": "Fino a {v} km/h {at}",
        "treat_t": "Domani si può trattare", "treat_m": "Finestra buona {span}",
        "treat_m0": "Ci saranno almeno 3 ore di fila con condizioni buone",
    },
}


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def texts_for(tipo: str, lang: str, value: float, at: dt.datetime, now: dt.datetime,
              end: dt.datetime | None = None) -> tuple[str, str]:
    """(titulo, mensaje). `at`/`now`/`end` in the point's local time."""
    T = TEXTS[lang]
    when = _when(lang, at, now)
    if tipo.startswith("helada_"):
        v = round(value, 1)
        key = "frost_hard" if v <= -4 else "frost" if v < 0 else "frost_near"
        msg = (T["soil"] if tipo == "helada_suelo" else T["air"]).format(v=_deg(v), at=_at(lang, at))
        return _cap(T[key].format(when=when)), _cap(msg)
    if tipo == "viento":
        key = "gust_strong" if value >= 50 else "gust"
        return _cap(T[key].format(when=when)), T["wind_m"].format(v=int(round(value)), at=_at(lang, at))
    if tipo == "tratar_manana":
        if end is None:
            return T["treat_t"], T["treat_m0"]
        return T["treat_t"], T["treat_m"].format(span=_span(lang, at, end))
    raise ValueError(tipo)


# --------------------------------------------------------------------------------------------
# Detection
# --------------------------------------------------------------------------------------------

def _arr(x, n: int) -> np.ndarray:
    v = np.array([np.nan if e is None else e for e in x], dtype=float)
    return np.concatenate([v, np.full(n - len(v), np.nan)]) if len(v) < n else v[:n]


def detect_events(series: Mapping[str, Mapping[str, Sequence]], t0: int,
                  treat: Mapping[str, TreatWindow | bool | None] | None = None,
                  now: int | None = None, horizon_h: int = HORIZON_H) -> list[Event]:
    """At most one event per (celda, family, Madrid date) within [now, now + horizon).

    helada_aire / helada_suelo: minimum of `t` / `skt` per *night*, keyed by the Madrid date of
    (hour + 12 h), i.e. the morning that ends the night; written when < +2.0 °C.
    viento: strongest gust of the Madrid civil date, written when ≥ 40 km/h.
    tratar_manana: dated tomorrow (Madrid) when `treat[pid]` is a window of ≥ 3 h (or True).
    """
    now = int(now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp())
    events: list[Event] = []
    for pid, s in series.items():
        n = max(len(s.get(k, [])) for k in ("t", "skt", "wg"))
        if n == 0:
            continue
        times = t0 + 3600 * np.arange(n)
        sel = (times >= now - 1800) & (times < now + horizon_h * 3600)
        if not sel.any():
            continue
        lang, tz = _lang(pid), tz_of(pid)
        now_local = dt.datetime.fromtimestamp(now, tz)
        dates = np.array([dt.datetime.fromtimestamp(int(x), MADRID).date().isoformat() for x in times])
        nights = np.array([dt.datetime.fromtimestamp(int(x) + NIGHT_SHIFT_H * 3600, MADRID).date().isoformat()
                           for x in times])

        def extreme(field, fn, keys=dates):
            v = _arr(s[field], n)
            for d in sorted(set(keys[sel])):
                idx = np.flatnonzero(sel & (keys == d) & ~np.isnan(v))
                if len(idx):
                    k = idx[fn(v[idx])]
                    yield d, int(times[k]), float(v[k])

        for field, tipo in (("t", "helada_aire"), ("skt", "helada_suelo")):
            if field in s:
                for d, ts, vmin in extreme(field, np.argmin, nights):
                    if vmin < FROST_WRITE_BELOW:
                        v = round(vmin, 1)
                        ti, me = texts_for(tipo, lang, v, dt.datetime.fromtimestamp(ts, tz), now_local)
                        events.append(Event(pid, tipo, d, ts, v, lang, ti, me))
        if "wg" in s:
            for d, ts, vmax in extreme("wg", np.argmax):
                if vmax >= WIND_WRITE_FROM:
                    v = float(int(round(vmax)))
                    ti, me = texts_for("viento", lang, v, dt.datetime.fromtimestamp(ts, tz), now_local)
                    events.append(Event(pid, "viento", d, ts, v, lang, ti, me))

    tomorrow = dt.datetime.fromtimestamp(now, MADRID).date() + dt.timedelta(days=1)
    for pid, w in (treat or {}).items():
        if not w:
            continue
        lang, tz = _lang(pid), tz_of(pid)
        now_local = dt.datetime.fromtimestamp(now, tz)
        if isinstance(w, TreatWindow):
            hours = (w.end - w.start) // 3600
            if hours < TREAT_MIN_HOURS:
                continue
            at, end, start = dt.datetime.fromtimestamp(w.start, tz), dt.datetime.fromtimestamp(w.end, tz), w.start
        else:
            hours, end = TREAT_MIN_HOURS, None
            start = int(dt.datetime.combine(tomorrow, dt.time(6), MADRID).timestamp())
            at = dt.datetime.fromtimestamp(start, tz)
        ti, me = texts_for("tratar_manana", lang, hours, at, now_local, end)
        events.append(Event(pid, "tratar_manana", tomorrow.isoformat(), start, float(hours), lang, ti, me))
    return events


# --------------------------------------------------------------------------------------------
# Ledger + sending
# --------------------------------------------------------------------------------------------

def load_ledger(path: Path) -> dict:
    try:
        d = json.loads(Path(path).read_text())
        return {"v": 2, "sent": dict(d.get("sent", {}))}
    except (FileNotFoundError, ValueError):
        return {"v": 2, "sent": {}}


def save_ledger(path: Path, ledger: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"v": 2, "sent": dict(sorted(ledger["sent"].items()))},
                            ensure_ascii=False, separators=(",", ":")))


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def plan(events: Sequence[Event], ledger: dict) -> tuple[list[Event], list[Event], int]:
    """(to create, to update, unchanged) against the ledger. Duplicated keys: the worst one wins."""
    best: dict[str, Event] = {}
    for e in events:
        b = best.get(e.clave)
        if b is None or worse_enough(e.tipo, e.valor, b.valor) or \
                (e.tipo.startswith("helada_") and e.valor < b.valor) or (e.tipo == "viento" and e.valor > b.valor):
            best[e.clave] = e
    create, update, same = [], [], 0
    for k, e in best.items():
        entry = ledger["sent"].get(k)
        if entry is None:
            create.append(e)
        elif "v" in entry and worse_enough(e.tipo, e.valor, float(entry["v"])):
            update.append(e)
        else:
            same += 1
    return create, update, same + len(events) - len(best)


def send_alerts(events: Sequence[Event], ledger_path: Path, client=None, dry_run: bool = False,
                dry_run_path: Path | None = None, now: int | None = None,
                keep_days: int = LEDGER_DAYS) -> dict:
    """Create new `Aviso` records, update the ones that got clearly worse, delete those older than
    `keep_days`.

    Ledger `state/alerts.json` (v2): {"sent": {clave: {"t": created ISO, "rec": recordName,
    "v": last valor sent, "u": last update ISO}}}.
    Dry run: writes what would be created/updated/deleted to `dry_run_path` (default
    `alerts_dry_run.json` next to the ledger) and touches neither CloudKit nor the ledger.
    Returns {"new", "updates", "skipped", "created", "updated", "failed", "deleted", "delete_failed"}.
    """
    now = int(now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp())
    ledger = load_ledger(ledger_path)
    sent = ledger["sent"]
    cutoff = now - keep_days * 86400
    old = {k: v for k, v in sent.items() if _ts(v["t"]) < cutoff}
    create, update, same = plan(events, {"sent": {k: v for k, v in sent.items() if k not in old}})
    create = [e for e in create if e.clave not in old]
    summary = {"new": len(create), "updates": len(update), "skipped": same, "created": 0, "updated": 0,
               "failed": 0, "deleted": 0, "delete_failed": 0}

    def row(e: Event) -> dict:
        return {**asdict(e), "clave": e.clave, "recordName": e.record_name}

    if dry_run:
        out = Path(dry_run_path or Path(ledger_path).with_name("alerts_dry_run.json"))
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({
            "generated": _iso(now),
            "create": [row(e) for e in create],
            "update": [{**row(e), "previous": sent[e.clave].get("v")} for e in update],
            "delete": sorted(v["rec"] for v in old.values()),
        }, ensure_ascii=False, indent=1))
        return summary

    if client is None:
        raise ValueError("client is required unless dry_run")
    stamp = _iso(now)

    def apply(evs: list[Event], operation: str, counter: str):
        if not evs:
            return
        by_rec = {e.record_name: e for e in evs}
        res = client.modify([e.record() for e in evs], operation=operation)
        for r in res.ok:
            e = by_rec.get(r.get("recordName"))
            if e:
                prev = sent.get(e.clave, {})
                sent[e.clave] = {"t": prev.get("t", stamp), "rec": e.record_name, "v": e.valor, "u": stamp}
                summary[counter] += 1
        for r in res.errors:
            e = by_rec.get(r.get("recordName"))
            code = r.get("serverErrorCode")
            if e and operation == "create" and code in ("CONFLICT", "RECORD_EXISTS"):
                # already in CloudKit (ledger lost): remember it; a later worse run will update it
                sent[e.clave] = {"t": stamp, "rec": e.record_name, "v": e.valor, "u": stamp}
            else:
                summary["failed"] += 1
                log.warning("Aviso %s not %sd: %s %s", r.get("recordName"), operation, code, r.get("reason"))

    apply(create, "create", "created")
    apply(update, "forceUpdate", "updated")

    if old:
        names = {v["rec"]: k for k, v in old.items()}
        res = client.delete(list(names))
        done = {r.get("recordName") for r in res.ok}
        done |= {r.get("recordName") for r in res.errors if r.get("serverErrorCode") == "NOT_FOUND"}
        for rec, k in names.items():
            if rec in done:
                sent.pop(k, None)
                summary["deleted"] += 1
            else:
                summary["delete_failed"] += 1        # stays in the ledger, retried next run
    save_ledger(ledger_path, ledger)
    return summary


def cleanup_by_query(client, date_field: str, older_than_days: int = LEDGER_DAYS,
                     now: int | None = None) -> int:
    """Safety net for records the ledger lost: delete `Aviso` whose `date_field` (a QUERYABLE
    TIMESTAMP, e.g. `inicio`, or `___createTime` if that index exists) is older than N days."""
    now = int(now if now is not None else dt.datetime.now(dt.timezone.utc).timestamp())
    limit = (now - older_than_days * 86400) * 1000
    recs = client.query(RECORD_TYPE, [{"fieldName": date_field, "comparator": "LESS_THAN",
                                       "fieldValue": {"value": limit, "type": "TIMESTAMP"}}],
                        desired_keys=["celda"])
    if not recs:
        return 0
    return len(client.delete([r["recordName"] for r in recs]).ok)
