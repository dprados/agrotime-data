# agrotime-data

Open data pipeline for **Agrotime**, the farm weather app (Spain, Portugal, Italy).
GitHub Actions builds the data twice a day and publishes static JSON on GitHub Pages:
`https://dprados.github.io/agrotime-data/v1/`. The contract is in the app repository
(`docs/data-schema.md`).

| Workflow | When | What |
|---|---|---|
| `daily.yml` | 10:05 and 22:05 UTC | Forecast (ECMWF + ICON-EU + AROME), history update, point → warning zone map, push alerts (CloudKit), validation, deploy |
| `backfill.yml` | Manual | Initial daily history from ARCO-ERA5 (resumable) |

Internal state (per-tile history, alert ledger, last 00z hours) lives in `actions/cache` with a
backup as the asset of the `state` release.

## Sources and licences
- ECMWF IFS open data 0.1° — CC BY 4.0
- DWD ICON-EU — CC BY 4.0 («Quelle: Deutscher Wetterdienst»)
- Météo-France AROME — Licence Ouverte Etalab 2.0 («Source : Météo-France»)
- Copernicus Climate Change Service, ERA5 (ARCO-ERA5 on Google Cloud) — CC BY 4.0
- ISRIC SoilGrids 2.0 — CC BY 4.0
- MeteoAlarm geocodes (EUMETNET). Warnings are **not** republished here: the app reads MeteoAlarm live, as its terms require.

## Run locally
```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt -r requirements-dev.txt
.venv/bin/python -m pytest -q
.venv/bin/python -m agrotime_pipeline.daily --site out/v1 --state state --tiles 42.5_-2.5 --no-push
```
