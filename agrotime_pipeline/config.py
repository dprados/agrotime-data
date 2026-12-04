"""Pipeline constants. The data contract is docs/data-schema.md (v1)."""
from __future__ import annotations

SCHEMA_VERSION = 1
PUBLIC_BASE = "https://dprados.github.io/agrotime-data/v1"

# Output time axis: hourly 0–120 h, then 3-hourly to 144 h and 6-hourly to 360 h (from the ECMWF run).
STEPS = list(range(0, 121)) + list(range(123, 145, 3)) + list(range(150, 361, 6))

# ------------------------------------------------------------------- ECMWF IFS 0.1° (CC BY 4.0)
ECMWF_MIRRORS = [
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
    "https://data.ecmwf.int/forecasts",
]
ECMWF_RESOL = "0p1"
ECMWF_STEPS = list(range(0, 145, 3)) + list(range(150, 361, 6))
# (param, level) -> output name. Level None = surface field.
ECMWF_FIELDS = {
    ("2t", None): "t", ("2d", None): "td", ("10u", None): "u", ("10v", None): "v",
    ("10fg", None): "wg", ("tp", None): "tp_acc", ("ssrd", None): "ssrd_acc", ("tcc", None): "cc",
    ("skt", None): "skt", ("mucape", None): "cape",
    ("sot", 1): "st1", ("sot", 2): "st2", ("sot", 3): "st3",
    ("vsw", 1): "sm1", ("vsw", 2): "sm2", ("vsw", 3): "sm3",
}
# Gust names change with the step length (10fg / 10fg3 / 10fg6).
ECMWF_ALIASES = {"10fg": ("10fg", "10fg3", "10fg6")}

# ------------------------------------------------------------------ DWD ICON-EU 0.0625° (CC BY 4.0)
# DWD reorganised its open-data server in 2026: /weather/nwp/v1/m/<model>/p/<VAR>/r/<run>/s/PT<step>H00M.grib2 (plain GRIB2).
ICON_EU_BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p"
ICON_EU_VARS = {"t_2m": "T_2M", "td_2m": "TD_2M", "u_10m": "U_10M", "v_10m": "V_10M",
                "vmax_10m": "VMAX_10M", "tot_prec": "TOT_PREC", "clct": "CLCT"}
ICON_EU_STEPS = list(range(0, 79)) + list(range(81, 121, 3))
ICON_EU_DOMAIN = (29.5, 70.5, -23.5, 62.5)

# --------------------------------------------------------------- Météo-France AROME 0.025° (Licence Ouverte)
AROME_BASE = "https://meteofrance-pnt.s3.rbx.io.cloud.ovh.net"
AROME_BLOCKS = ["00H06H", "07H12H", "13H18H", "19H24H", "25H30H", "31H36H", "37H42H", "43H48H"]
AROME_DOMAIN = (37.5, 55.4, -12.0, 16.0)
AROME_EDGE_MARGIN = 0.5
AROME_WANTED = {"2t": "t", "2r": "rh", "10u": "u", "10v": "v", "max_i10fg": "wg", "tp": "tp_acc",
                "ssrd": "ssrd_acc"}

# Blending: hours of cross-fade at the end of each high-resolution model.
FADE_HOURS = 6

ATTRIBUTION = [
    "ECMWF (CC BY 4.0)",
    "Deutscher Wetterdienst (CC BY 4.0)",
    "Météo-France (Licence Ouverte Etalab 2.0)",
    "Copernicus Climate Change Service, ERA5 (CC BY 4.0)",
    "MeteoAlarm / EUMETNET",
    "ISRIC SoilGrids (CC BY 4.0)",
    "EUMETNET OPERA radar (CC BY 4.0)",
    "Fuente: AEMET (pluviómetros de las estaciones automáticas, AEMET OpenData)",
]

# ------------------------------------------------------- EUMETNET OPERA radar composites (CC BY 4.0)
# 30-day S3 cache of the composites; the first base that has a file wins (primary → backup).
OPERA_BASES = [
    "https://s3.waw3-1.cloudferro.com/openradar-24h",
    "https://object-store.os-api.cci1.ecmwf.int/openradar-24h-backup",
]
OPERA_ATTRIBUTION = "Radar: EUMETNET OPERA (CC BY 4.0)"
OPERA_MIN_QUALITY = 0.3        # OPERA quality1 (0–1); below this a pixel is missing
# Boxes (lat_min, lat_max, lon_min, lon_max) never sampled and published as `covered: false`.
# Italy: no Italian radar feeds OPERA (2026-12); what the composite shows there comes from French,
# Swiss, Slovenian and Croatian radars at long range and gave 12 % of the model rain over
# 18 Nov–1 Dec 2026 in the north (Po valley, Bologna). Better «sin radar» than a dry lie.
OPERA_EXCLUDE = [(35.5, 47.5, 6.5, 19.0)]

# ------------------------------------------------------- AEMET OpenData rain gauges (Spain)
# Legal notice (aemet.es/es/nota_legal): reuse allowed, commercial or not; a value-added service
# must name AEMET as the owner: «Fuente: AEMET». The API key comes from AEMET_API_KEY (CI secret)
# or the file named by AEMET_API_KEY_FILE; without it the observed rain is radar only.
AEMET_ATTRIBUTION = "Fuente: AEMET"
