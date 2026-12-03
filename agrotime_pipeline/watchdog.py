"""Watchdog over the PUBLISHED data (what the app actually downloads), run on its own schedule.

Lesson from Pleno (2026-11): a source stopped answering, the pipeline kept "succeeding" or failing
quietly for weeks and the app showed nothing. Here we look at `index/meta.json` from GitHub Pages:

- stale:    `generated` older than STALE_HOURS (the daily build stopped running or deploying),
- history:  `history_until` older than HISTORY_DAYS (ERA5T lags ~5-6 days; more means the update stalled),
- observed: `obs_until` older than OBS_HOURS (radar step failing),
- sources:  any `sources[*].ok == false`.

`check(meta, now)` is pure (tested). `main` prints the problems as JSON lines and, with --github,
opens one issue per problem key (title prefix «[watchdog]») and closes the ones that recovered.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
import urllib.request

META_URL = "https://dprados.github.io/agrotime-data/v1/index/meta.json"
STALE_HOURS = 26      # two runs a day: one missed run is tolerated, two are not
HISTORY_DAYS = 9      # ERA5T lag (~6 days) + margin
OBS_HOURS = 36        # radar backfills 30 days, but the app treats >36 h as unavailable
KEY_WARN_DAYS = 21    # AEMET OpenData keys last ~3 months: ask for a new one 3 weeks ahead
TITLE = "[watchdog] "

SOURCE_NAMES = {
    "ecmwf": "Previsión ECMWF", "icon-eu": "Previsión ICON-EU", "arome": "Previsión AROME",
    "history": "Histórico (ERA5)", "observed": "Lluvia observada (radar OPERA)",
    "gauges": "Pluviómetros AEMET", "alerts": "Avisos push (CloudKit)",
}


def _ts(s: str | None) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def check(meta: dict, now: dt.datetime) -> dict[str, str]:
    """Problems as {key: human message}. Empty = healthy."""
    out: dict[str, str] = {}
    gen = _ts(meta.get("generated"))
    if gen is None or (now - gen).total_seconds() > STALE_HOURS * 3600:
        age = "desconocida" if gen is None else f"{(now - gen).total_seconds() / 3600:.0f} h"
        out["stale"] = f"Los datos publicados no se actualizan (antigüedad {age}). ¿Se ha parado el workflow Daily?"
    hu = meta.get("history_until")
    if hu:
        d = dt.date.fromisoformat(hu)
        if (now.date() - d).days > HISTORY_DAYS:
            out["history"] = f"El histórico se quedó en {hu} ({(now.date() - d).days} días)."
    ou = meta.get("obs_until")
    if ou is not None:
        age_h = (now.timestamp() - float(ou)) / 3600
        if age_h > OBS_HOURS:
            out["observed-stale"] = f"La lluvia observada (radar) se quedó hace {age_h:.0f} h."
    ke = meta.get("aemet_key_expires")
    if ke:
        left = (dt.date.fromisoformat(ke) - now.date()).days
        if left <= KEY_WARN_DAYS:
            out["aemet-key"] = (f"La clave de AEMET OpenData caduca el {ke} ({max(left, 0)} días). Pide una nueva en "
                                "https://opendata.aemet.es/centrodedescargas/altaUsuario, guárdala con "
                                "`pbpaste | tr -d '[:space:]' > TodaysApp/aemet_api_key.txt` y actualiza el secreto: "
                                "`gh secret set AEMET_API_KEY -R dprados/agrotime-data < TodaysApp/aemet_api_key.txt`. "
                                "Sin clave la app sigue con radar solo.")
    for name, s in (meta.get("sources") or {}).items():
        if isinstance(s, dict) and s.get("ok") is False:
            out[f"source:{name}"] = f"{SOURCE_NAMES.get(name, name)} falla: {str(s.get('detail'))[:300]}"
    return out


def _gh(*args: str) -> str:
    return subprocess.run(["gh", *args], check=True, capture_output=True, text=True).stdout


def sync_issues(problems: dict[str, str]) -> None:
    open_issues = json.loads(_gh("issue", "list", "--state", "open", "--search", "[watchdog] in:title",
                                 "--json", "number,title", "--limit", "100"))
    by_key = {i["title"][len(TITLE):].split(" · ")[0]: i["number"] for i in open_issues if i["title"].startswith(TITLE)}
    for key, msg in problems.items():
        if key in by_key:
            _gh("issue", "comment", str(by_key[key]), "--body", f"Sigue igual ({dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC): {msg}")
        else:
            _gh("issue", "create", "--title", f"{TITLE}{key} · {msg[:80]}", "--body",
                f"{msg}\n\nDetectado por el watchdog sobre {META_URL}. Se cierra solo cuando se recupere.")
    for key, num in by_key.items():
        if key not in problems:
            _gh("issue", "close", str(num), "--comment", "Recuperado: el watchdog ya no ve el problema.")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=META_URL)
    ap.add_argument("--github", action="store_true", help="open/close issues with gh")
    a = ap.parse_args(argv)
    try:
        with urllib.request.urlopen(a.url, timeout=60) as r:
            meta = json.load(r)
    except Exception as e:  # noqa: BLE001  (Pages down or meta missing is itself a problem)
        meta = {}
        print(json.dumps({"fetch_error": str(e)}))
    problems = check(meta, dt.datetime.now(dt.timezone.utc))
    for k, v in problems.items():
        print(json.dumps({k: v}, ensure_ascii=False))
    if a.github:
        sync_issues(problems)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
