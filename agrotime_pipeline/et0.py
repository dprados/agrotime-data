"""Daily reference evapotranspiration, FAO-56 Penman-Monteith (Allen et al. 1998).

Equation numbers refer to FAO Irrigation and Drainage Paper 56. Everything is vectorised
(numpy arrays broadcast together); NaN in any input gives NaN.

- ET0 (eq. 6) with G = 0 for daily steps (eq. 42).
- Δ at T = (Tmax + Tmin)/2 (eq. 13), es = mean of e°(Tmax) and e°(Tmin) (eq. 12).
- ea from the mean dew point (eq. 14) unless given directly.
- Atmospheric pressure from elevation (eq. 7), γ (eq. 8).
- Measured Rs; Ra (eq. 21), Rso = (0.75 + 2e-5 z) Ra (eq. 37), Rns with albedo 0.23 (eq. 38),
  Rnl (eq. 39) with Rs/Rso clipped to [0.3, 1] (FAO-56 limits Rs/Rso ≤ 1; the 0.3 floor follows ASCE-EWRI 2005).
- Wind at 2 m from any height with eq. 47.
"""
from __future__ import annotations

import numpy as np

SIGMA = 4.903e-9      # MJ K-4 m-2 day-1
GSC = 0.0820          # MJ m-2 min-1
ALBEDO = 0.23


def sat_vp(t_c):
    """e°(T) in kPa (eq. 11)."""
    t_c = np.asarray(t_c, dtype=float)
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


def wind_2m(u_z, z: float = 10.0):
    """Wind speed at 2 m from height z (eq. 47). For z = 10 m the factor is 0.748."""
    return np.asarray(u_z, dtype=float) * 4.87 / np.log(67.8 * z - 5.42)


def pressure_kpa(elev_m):
    """Atmospheric pressure (eq. 7)."""
    return 101.3 * ((293.0 - 0.0065 * np.asarray(elev_m, dtype=float)) / 293.0) ** 5.26


def extraterrestrial_radiation(lat_deg, doy):
    """Ra in MJ m-2 day-1 (eqs. 21-25)."""
    phi = np.radians(np.asarray(lat_deg, dtype=float))
    j = np.asarray(doy, dtype=float)
    dr = 1 + 0.033 * np.cos(2 * np.pi / 365 * j)
    delta = 0.409 * np.sin(2 * np.pi / 365 * j - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1.0, 1.0))
    return 24 * 60 / np.pi * GSC * dr * (ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))


def et0_daily(tmax, tmin, rs, u2, lat_deg, doy, elev_m, tdew=None, ea=None):
    """FAO-56 daily ET0 in mm/day.

    tmax, tmin: °C; rs: measured solar radiation MJ m-2 day-1; u2: wind at 2 m (m/s);
    lat_deg: latitude; doy: day of year; elev_m: elevation (m);
    tdew: mean dew point (°C) or ea: actual vapour pressure (kPa).
    """
    tmax = np.asarray(tmax, dtype=float)
    tmin = np.asarray(tmin, dtype=float)
    rs = np.asarray(rs, dtype=float)
    u2 = np.asarray(u2, dtype=float)
    if ea is None:
        if tdew is None:
            raise ValueError("need tdew or ea")
        ea = sat_vp(tdew)
    ea = np.asarray(ea, dtype=float)

    tmean = (tmax + tmin) / 2
    delta = 4098 * sat_vp(tmean) / (tmean + 237.3) ** 2
    gamma = 0.665e-3 * pressure_kpa(elev_m)
    es = (sat_vp(tmax) + sat_vp(tmin)) / 2

    ra = extraterrestrial_radiation(lat_deg, doy)
    rso = (0.75 + 2e-5 * np.asarray(elev_m, dtype=float)) * ra
    rns = (1 - ALBEDO) * rs
    ratio = np.clip(np.divide(rs, rso, out=np.full(np.broadcast(rs, rso).shape, np.nan), where=rso > 0), 0.3, 1.0)
    rnl = (SIGMA * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
           * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0.0))) * (1.35 * ratio - 0.35))
    rn = rns - rnl
    g = 0.0
    num = 0.408 * delta * (rn - g) + gamma * 900 / (tmean + 273) * u2 * (es - ea)
    den = delta + gamma * (1 + 0.34 * u2)
    return np.maximum(num / den, 0.0)
