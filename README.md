# agrotime-data

Open data pipeline for **Agrotime**, the farm weather app (Spain, Portugal, Italy).
GitHub Actions builds the data twice a day and publishes static JSON on GitHub Pages:
`https://dprados.github.io/agrotime-data/v1/`. The contract is in the app repository
(`docs/data-schema.md`).

| Workflow | When | What |
|---|---|---|
| `daily.yml` | 10:05 and 22:05 UTC | Forecast (ECMWF + ICON-EU + AROME), history update, point → warning zone map, push alerts (CloudKit), validation, deploy |
| `backfill.yml` | Manual | Initial daily history from ARCO-ERA5 (resumable) |

Internal state (per-tile history, alert ledger, last 00z hours, 32 days of hourly radar rain per point) lives in `actions/cache` with a
backup as the asset of the `state` release.

## Sources and licences
- ECMWF IFS open data 0.1° — CC BY 4.0
- DWD ICON-EU — CC BY 4.0 («Quelle: Deutscher Wetterdienst»)
- Météo-France AROME — Licence Ouverte Etalab 2.0 («Source : Météo-France»)
- Copernicus Climate Change Service, ERA5 (ARCO-ERA5 on Google Cloud) — CC BY 4.0
- ISRIC SoilGrids 2.0 — CC BY 4.0
- EUMETNET OPERA radar composites (hourly `ACRR`) — CC BY 4.0 («Radar: EUMETNET OPERA (CC BY 4.0)»)
- AEMET OpenData automatic stations (hourly rain gauges, Spain) — AEMET legal notice: reuse allowed,
  commercial or not; value-added services must say «Fuente: AEMET» and must not imply AEMET endorses them.
  Needs a free API key: secret `AEMET_API_KEY` (locally also `AEMET_API_KEY_FILE=<path>`); without it, radar only.
- MeteoAlarm geocodes (EUMETNET). Warnings are **not** republished here: the app reads MeteoAlarm live, as its terms require.

## Run locally
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m agrotime_pipeline.daily --site out/v1 --state state --tiles 42.5_-2.5 --no-push
```

## Observed rain (OPERA radar) — `agrotime_pipeline/observed.py`, contract §8
Each daily run downloads the hourly `ACRR` composites (GeoTIFF, ~2.2 MB, file time = END of the
hour) of the last 72 h that are not in `state/obs/hourly.npz` yet, from the 30-day S3 cache
(`config.OPERA_BASES`, primary → backup; on 2026-12-02 only the ECMWF backup had composites).
It never keeps a grid: each file is read in the window around our points (~0.8 M pixels), sampled
and dropped. Initial or catch-up load: `python -m agrotime_pipeline.observed --backfill-hours 720`.

**Per hour and point:** 11 × 11 pixel neighbourhood; quality < 0.3 or no coverage = missing,
`undetect` = 0; value = median of the 3 × 3 core (~6 km, the size of a 0.1° cell) after
rejecting pixels > 120 mm/h, isolated spikes (> 2 mm and > 4 × p90 of the neighbourhood + 1 mm)
and known clutter pixels. **Persistent clutter:** a core pixel wet in > 30 % of the hours with a
dry neighbourhood is masked in later runs; a point whose own value is wet in > 10 % of those
hours is published as the neighbourhood median. **Coverage:** ≥ 90 % valid hours over the last
14 days, not counting hours when the whole composite was degraded. Italy is excluded
(`config.OPERA_EXCLUDE`): no Italian radar feeds OPERA.

**Validation (18 Nov – 1 Dec 2026, 14 days, all files from the cache):**
- The two clutter cases reported on 24 Nov: 43.2,−6.7 (one pixel at 197 mm; raw 3 × 3 mean
  67 mm) → 26.7 mm published (Open-Meteo 13.3 mm, reported ~14 mm: still ~2× high, the whole core
  is above its neighbourhood that day); 42.2,−4.2 (raw 30 mm) → flagged as persistent clutter,
  1.6 mm published (Open-Meteo 4.9 mm, reported ~5 mm).
- Against daily Open-Meteo archive rain (a model, ERA5/IFS, not gauges) at 100 random points:
  raw radar daily corr 0.53, max 78 mm/day; with the filter 0.69 and 36 mm/day; on the published
  files (52 covered points in ES/PT): corr 0.81, MAE 0.96 mm/day, radar = 58 % of the model,
  63 % of the model's ≥ 1 mm days detected, 1 % false alarms. 16 % of the day totals are null
  (< 22 valid hours; 18 Nov had 3 missing files).
- Domain-wide, days > 100 mm/point dropped from 43 (raw) to 10; max day from 700 mm to 154 mm.
- Italy north: radar = 12 % of the model even where "valid" → excluded.
- France (outside our tiles, for reference): radar 119 % of the model at 4 points.

**Real run, 2026-12-02 11:00Z, 749 tiles (18 725 points, Italy not sampled):** last 24 h: 25 files,
54.6 MB, 9 s, peak RSS 190 MB. 30-day backfill: 469 files (the cache held 11 Nov onwards), 1.1 GB,
127 s, peak RSS 380 MB, state 2.1 MB. Output: 543 files, 1.6 MB (median 2 KB, max 6.3 KB; gzip
median 0.3 KB). Covered: 5 684 of 7 234 published Iberian points (79 %); 0 in Italy, Canarias,
Madeira and Azores.

### Rain gauges (AEMET) — `sources/aemet.py`, merge in `observed.py`
Why: the radar alone gave 58 % of the model rain in Iberia (no ground truth) and ~21 % of the
Iberian points are `covered: false` at times (e.g. around Valladolid). AEMET's automatic stations
are the ground truth we can get for free.

**Fetch (each run, 2 requests):** `GET /api/observacion/convencional/todas` (two-step: the answer
holds a `datos` URL, fetched without the key; JSON in ISO-8859-15). Hourly records of all stations
for the last 12 h (Swagger: «de las últimas 12 horas»). `prec` = mm in the 60 min before `fint`,
`fint` = UTC end of the hour, so it lines up with the OPERA hours. 429/5xx/timeouts: exponential
back-off (10, 20, 40… s, honouring `Retry-After`), 5 tries. Stored in `state/obs/gauges.npz`
(ids, lat, lon, hour ends, int16 0.01 mm, −1 missing), 32 days, stored values win over re-fetches.
**Gaps:** with the runs at ~10:17 and ~22:17 UTC and a 12 h window, a late cron leaves hours
missing; they stay missing (null in `h`, day null if < 22 h), never invented.

**QC:** per value: negative or > 100 mm/h → missing; the same value ≥ 0.3 mm for ≥ 6 consecutive
hours → missing (stuck); conflicting duplicates of a station-hour → missing. Per station over the
window (`suspect_stations`), against the hourly median of ≥ 2 neighbours ≤ 25 km: blocked (the
neighbours got ≥ 10 mm, it < 10 %) or spurious (≥ 10 mm and > 5 × the neighbours + 10 mm) →
not used at all. The feed has no quality flags.

**(a) Mean-field bias.** Pairs = hours of the last `BIAS_DAYS` = 14 with gauge and radar valid and
either ≥ 0.2 mm; the radar at a gauge is the published series of its nearest grid point (3 × 3-pixel
median, ≤ 0.05° away: what the app shows for a parcel there). Per region, ratio = Σgauge / Σradar
over the pairs, leaving out gauges whose own ratio is > 4 × off the regional median, with ≥ 30 wet
pairs from ≥ 3 gauges and ≥ 5 mm of radar; clamped to [0.5, 3]. Region: the 1° box of the point,
else its aligned 2° box, else all the gauges. Applied as a factor to every hour of the covered points
within 50 km of a gauge that went into it (`src: "radar+gauges"`); Portugal inland, Italy and the
islands stay raw. *Why 14 days and 1°:* the radar bias depends on the distance to the radar and the
rain type, so it is regional and changes over weeks, not hours; a 1° box (~110 × 85 km) holds ~5–8
AEMET stations, and 14 days is the shortest window that, in a normal fortnight with 2–4 rain days,
gives ≥ 30 wet hourly pairs there (7 days often does not). Too few → the 2° box → the network.

**(c) Guard.** Every run, leave-one-out on the gauges over local days (≥ 12 common hours): each
gauge is predicted by the raw radar and by the radar × the ratio computed **without** it. If in a
region the corrected MAE is higher than the raw one, that region keeps the raw radar
(`regions_disabled` in the report).

**(b) Points without reliable radar** (`covered: false` by the radar rule), hour by hour: IDW
(power 2) of the gauges valid that hour within 25 km if there are ≥ 2, else the nearest valid gauge
within 10 km, else missing. Covered if ≥ 90 % of the hours the gauge store holds (with a normal share
of valid points) over the last 14 days have a value (`src: "gauges"`). Canarias, Ceuta and Melilla get
observed rain this way.

**Failure modes:** no key or AEMET failing → radar-only output as before (`meta.sources.gauges.ok =
false` with the reason); a bug in the merge → radar only too (logged). Cost: ~1–2 s and ~20 MB.

Validation against the AEMET **daily** climatological values (07–07 UTC, independent of the hourly
feed, 28 days): `python -m agrotime_pipeline.observed --validate-days 28` (module `gauge_validation.py`).

