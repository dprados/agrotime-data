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

**Last 00z hours (`ifs_hourly.npz`).** Saved by the 00z run and appended to the history by the next day's run.
ECMWF's S3 sometimes answers "SlowDown"; missing indexes are retried once, one by one. If the step-0 index
(orography) is still missing, the file stores NaN elevation and the history falls back to ERA5 orography
(2026-12-15: a `None` elevation made `np.load` fail and the history step stayed degraded).

## Sources and licences
- ECMWF IFS open data 0.1° — CC BY 4.0. Two mirrors (`config.ECMWF_MIRRORS`: AWS S3, then data.ecmwf.int); if one fails or
  comes back incomplete mid-download, the build retries the whole run from the next (S3 answered only 503 on 2026-12-03).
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
Why: the radar alone gave 58 % of the model rain in Iberia (no ground truth) and ~20 % of the
Iberian points are `covered: false` at times (e.g. inland Jaén, Galicia). AEMET's automatic stations
are the ground truth we can get for free.

**Hourly gauges (each run 2 requests, plus the «Gauges» workflow every 3 h):**
`GET /api/observacion/convencional/todas` (two-step: the answer holds a `datos` URL, fetched without
the key; JSON in ISO-8859-15). Checked on 2026-12-03 in the endpoint's `metadatos` and payload:
`prec` = «Precipitación acumulada, medida por el pluviómetro, durante los 60 minutos anteriores a la
hora indicada por … 'fint'» (an hourly amount, not a running total); `fint` = «Fecha hora final del
período de observación … (hora UTC)», always on the hour (`…T08:00:00+0000`). It lines up with the
OPERA hours. One call returns ~13 hours (e.g. 20Z–08Z, 851 stations, 827 with a gauge; the last hour
is still filling: 557 stations). 429/5xx/timeouts: exponential back-off (10, 20, 40… s, honouring
`Retry-After`), 5 tries. Stored in `state/obs/gauges.npz` (ids, lat, lon, hour ends, int16 0.01 mm,
−1 missing), 32 days, stored values win over re-fetches; Daily also merges the collector's store.
Hours nobody fetched stay missing (null in `h`, day null if < 22 h), never invented.

**Daily climatological totals (calibration from day one):** the hourly store only starts filling
when the gauges are switched on, so the ratios also use
`/api/valores/climatologicos/diarios/datos/fechaini/…/fechafin/…/todasestaciones`. `metadatos`:
`prec` = «Precipitación diaria de 07 a 07», published «1 vez al día, con un retardo de 4 días».
The day of `fecha` D runs from 07 UTC on D to 07 UTC on D+1 (checked against the radar: daily
correlation 0.82 aligned, 0.19 and 0.07 shifted by ∓1 day). Stored in `state/obs/gauges_daily.npz`
(30 days, 0.01 mm); a run fetches only missing days, and the last 8 days again (≤ once in 20 h) until
they are complete, in ≤ 15-day requests (404 «no hay datos» = not published yet). Coordinates: the
hourly stations', else the inventory (≤ once a week). First run 6 requests, then 0–2.

**QC:** per value: negative or > 100 mm/h → missing; the same value ≥ 0.3 mm for ≥ 6 consecutive
hours → missing (stuck); conflicting duplicates of a station-hour → missing. Per station (hourly
window, and the daily values over ≥ 7 days), against the median of ≥ 2 neighbours ≤ 25 km:
blocked (the neighbours got ≥ 10 mm, it < 10 %) or spurious (≥ 10 mm and > 5 × the neighbours +
10 mm) → not used at all. The feed has no quality flags.

**(a) Mean-field bias.** Pairs of the last `BIAS_DAYS` = 28 days at each gauge: hourly (gauge or
radar ≥ 0.2 mm) and AEMET days (gauge or radar ≥ 1 mm, counting as 3 hourly pairs; skipped on the
days the same station already gives ≥ 20 hourly values). The radar at a gauge is the published
series of its nearest grid point (3 × 3-pixel median, ≤ 0.05° away: what the app shows for a parcel
there). Per region, ratio = Σgauge / Σradar over the pairs, leaving out gauges whose own ratio is
> 4 × off the regional median, with ≥ 30 wet pairs from ≥ 3 gauges and ≥ 5 mm of radar; clamped to
[0.5, 3]. Region: the 1° box of the point, else its aligned 2° box, else all the gauges. Applied as
a factor to every hour of the covered points within 50 km of a gauge that went into it
(`src: "radar+gauges"`); Portugal inland, Italy and the islands stay raw. *Why 28 days and 1°:* the
bias is regional (distance to the radar, rain type) and changes over weeks; a 1° box holds ~5–15
AEMET stations. Applying the ratio of the previous n days only to the next day (causal check, AEMET
days 25 Nov–2 Dec 2026): MAE 0.92 (3 d), 0.83 (7 d), 0.77 (14 d) vs 0.80 raw: longer is better, and
28 days is the whole window the daily store holds.

**(c) Guard.** Every run, leave-one-out on daily cells (the AEMET days, then local days from the
hourly store): each gauge is predicted by the raw radar and by the radar × the ratio computed
**without** it. Where the corrected MAE is higher than the raw one, that region keeps the raw radar
(`regions_disabled`; 23 of the 1°/2° regions on 2026-12-03, e.g. La Rioja `1deg:42_-3`).

**(d) Daily totals near gauges (`BLEND_DAILY`).** Where ≥ 2 usable gauges lie within 15 km of a
point, each local-day total `d` = w · IDW(those gauges' day totals) + (1 − w) · radar day total, with
w = clamp(1 − d_nearest / 15 km) (so 1 at a gauge, 0.5 at 7.5 km). It needs the gauges' local-day
totals (≥ 22 hours each in the hourly store), so it builds up from the switch-on day; `h` is not
touched (corrected radar), and `src` stays `"radar+gauges"`. Adopted after leave-one-out on the
AEMET days (28 days, 104 gauges with another 2 within 15 km, mean w 0.49): MAE 1.58 → 1.09 mm/day,
correlation 0.835 → 0.909, ratio 0.93 → 0.96, better in 17 of 18 regions.

**(b) Points without reliable radar** (`covered: false` by the radar rule), hour by hour: IDW
(power 2) of the gauges valid that hour within 25 km if there are ≥ 2, else the nearest valid gauge
within 10 km, else missing. Covered if ≥ 90 % of the hours the gauge store holds (with a normal share
of valid points) over the last 14 days have a value (`src: "gauges"`). Canarias, Ceuta and Melilla get
observed rain this way.

**Failure modes:** no key or AEMET failing → radar-only output as before (`meta.sources.gauges.ok =
false` with the reason); the daily values failing → hourly gauges only; a bug in the merge → radar
only (logged).

**Validation** (`python -m agrotime_pipeline.observed --validate-days 28`, module
`gauge_validation.py`): leave-one-out against the AEMET daily totals, 11 Nov–2 Dec 2026, 811 located
stations, 617 usable with radar, 8 requests, 4.5 s. Daily totals (mm/day), last 8 days / all days:
- raw radar: MAE 0.80 / 1.16, Σradar/Σgauges 0.49 / 0.63, correlation 0.81 / 0.80;
- radar × regional ratio (without the gauge): MAE 0.67 / 1.18, ratio 0.75 / 0.99, corr 0.85 / 0.82
  (the totals become right; the day-to-day error barely moves, hence the per-region guard);
- other gauges only (IDW): MAE 0.85, ratio 1.03, corr 0.92; where there is no reliable radar: MAE
  1.77, ratio 1.00, corr 0.88 (rainier days there: mean 4.2 mm).

**Real run, 2026-12-03 08:45Z, 749 tiles** (30-day radar store, 13 hours of hourly gauges, 30
daily days): 859 stations, 850 usable, 6 suspect; 8 requests on the first run (2 hourly + 6 daily),
2 on the next; merge 3.3 s, peak RSS 530 MB (radar only: 1.3 s, 190 MB). Published Iberian points
(35.5–44.5 N, 10 W–4.5 E, 7 234): covered 80.1 % → 90.5 % (`radar+gauges` 3 067, `radar` 2 728,
`gauges` 751); with longitude > 7 W (Spain): 85.3 % → 95.7 %; Canarias 0 → 60 %. Ratios found
(1° boxes): 0.68 (43_-6, Asturias west) to the clamp 3.0 (Andalucía west, Madrid 40_-4, Toledo
39_-5); network 1.58. The «Gauges» workflow then keeps the hourly store complete.

**DWD ICON-EU (2026-12-04):** DWD retired the regular-lat-lon files (`icon-eu/grib/...bz2`) and now publishes only the native triangular grid under `weather/nwp/v1/m/icon-eu/p/<VAR>/r/<run>/s/PT<step>H00M.grib2`. `sources/icon_native.py` reads the cell centres (`CLAT`/`CLON`) and resamples each field onto the old regular 0.0625° grid with nearest neighbour (scipy `cKDTree`), so the rest of the pipeline is unchanged. Needs `scipy`.
