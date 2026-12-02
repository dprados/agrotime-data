"""Blend ECMWF, ICON-EU and AROME onto the contract time axis and write `fc/{tile}.json`.

Priority AROME (0–48 h) > ICON-EU (0–120 h) > ECMWF, with linear cross-fades of
`config.FADE_HOURS` at the end of each high-resolution model. Soil, skin temperature,
radiation (outside AROME) and CAPE always come from ECMWF.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import warnings

import numpy as np

from . import config
from .sources.points import PointData
from .tiles import Tile

STATE_FIELDS = ("t", "td", "u", "v", "cc", "skt", "st1", "st2", "st3", "sm1", "sm2", "sm3", "cape")
# Model agreement (contract §3, `p.tsp`): 2 m temperature spread between models over the first hours.
SPREAD_HOURS = 72
ACC_FIELDS = ("tp_acc", "ssrd_acc")
H = 3600


def parse_run(run: str) -> int:
    return int(dt.datetime.strptime(run, "%Y-%m-%dT%HZ").replace(tzinfo=dt.timezone.utc).timestamp())


def target_times(t0: int) -> tuple[np.ndarray, np.ndarray]:
    steps = np.array(config.STEPS, dtype=np.int64)
    return t0 + steps * H, steps


# ------------------------------------------------------------------ resampling
def interp_state(src_t: np.ndarray, vals: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Linear in time, per point; NaN outside the source range or across missing values."""
    n = vals.shape[0]
    out = np.full((n, len(tgt)), np.nan, dtype=np.float32)
    if len(src_t) == 0:
        return out
    k = np.searchsorted(src_t, tgt, side="left")
    exact = (k < len(src_t)) & (src_t[np.minimum(k, len(src_t) - 1)] == tgt)
    inside = (tgt >= src_t[0]) & (tgt <= src_t[-1])
    k0 = np.clip(k - 1, 0, len(src_t) - 1)
    k1 = np.clip(k, 0, len(src_t) - 1)
    span = (src_t[k1] - src_t[k0]).astype(float)
    w = np.where(span > 0, (tgt - src_t[k0]) / np.where(span > 0, span, 1), 0.0)
    interp = vals[:, k0] * (1 - w) + vals[:, k1] * w
    interp[:, exact] = vals[:, k1[exact]]
    out[:, inside] = interp[:, inside]
    return out


def hourly_rates(run_t: int, src_t: np.ndarray, acc: np.ndarray, hours: np.ndarray) -> np.ndarray:
    """Accumulated-since-run -> amount per hour ending at each `hours` time (spread evenly).

    NaN for hours outside (run_t, src_t[-1]].
    """
    t = np.concatenate([[run_t], src_t[src_t > run_t]])
    a = np.concatenate([np.zeros((acc.shape[0], 1), np.float32), acc[:, src_t > run_t]], axis=1)
    inc = np.diff(a, axis=1)                      # amount in (t[i], t[i+1]]
    inc = np.where(inc < 0, 0, inc)               # numerical noise
    per_h = inc / (np.diff(t) / H)[None, :]
    out = np.full((acc.shape[0], len(hours)), np.nan, dtype=np.float32)
    idx = np.searchsorted(t, hours, side="left") - 1  # interval containing (hour-1h, hour]
    ok = (hours > t[0]) & (hours <= t[-1])
    out[:, ok] = per_h[:, idx[ok]]
    return out


def interval_sum(rates_h: np.ndarray, hours: np.ndarray, tgt: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Sum hourly amounts over each target interval (previous target step → this one)."""
    out = np.full((rates_h.shape[0], len(tgt)), np.nan, dtype=np.float32)
    pos = {int(h): i for i, h in enumerate(hours)}
    for k in range(1, len(tgt)):
        d = int(steps[k] - steps[k - 1])
        cols = [pos.get(int(tgt[k] - j * H)) for j in range(d)]
        if any(c is None for c in cols):
            continue
        out[:, k] = rates_h[:, cols].sum(axis=1)
    return out


def gust_on(src_t: np.ndarray, g: np.ndarray, tgt: np.ndarray, steps: np.ndarray) -> np.ndarray:
    """Max gust over each target interval from a source whose values are maxima since its previous time."""
    out = np.full((g.shape[0], len(tgt)), np.nan, dtype=np.float32)
    for k in range(len(tgt)):
        if k == 0:
            continue
        lo = tgt[k] - (steps[k] - steps[k - 1]) * H
        # Source intervals (src_t[i-1], src_t[i]] overlapping (lo, tgt[k]].
        sel = (src_t > lo) & (np.concatenate([[src_t[0] - 1], src_t[:-1]]) < tgt[k])
        if sel.any():
            with np.errstate(all="ignore"):
                out[:, k] = np.nanmax(g[:, sel], axis=1)
    return out


def weights(src: PointData | None, tgt: np.ndarray) -> np.ndarray:
    """Per-target-time weight (1 inside the model's range, linear fade over its last hours)."""
    if src is None or len(src.times) == 0:
        return np.zeros(len(tgt))
    start, end = parse_run(src.run), src.times[-1]
    fade = config.FADE_HOURS * H
    w = np.clip((end - tgt) / fade, 0, 1)
    w[(tgt <= start) | (tgt > end)] = 0
    return w


# ------------------------------------------------------------------ blend
def resample(src: PointData, tgt: np.ndarray, steps: np.ndarray) -> dict[str, np.ndarray]:
    run_t = parse_run(src.run)
    out = {}
    for k in STATE_FIELDS:
        if k in src.fields:
            out[k] = interp_state(src.times, src.fields[k], tgt)
    hours = np.arange(tgt[0] - 6 * H, tgt[-1] + H, H)
    for k in ACC_FIELDS:
        if k in src.fields:
            rh = hourly_rates(run_t, src.times, src.fields[k], hours)
            out[k.replace("_acc", "")] = interval_sum(rh, hours, tgt, steps)
    if "wg" in src.fields:
        out["wg"] = gust_on(src.times, src.fields["wg"], tgt, steps)
    return out


def temperature_spread(members: list[np.ndarray], steps: np.ndarray,
                       hours: int = SPREAD_HOURS) -> np.ndarray:
    """Max − min of 2 m temperature between the models that have a value at each step.

    `members`: (N, nt) arrays already resampled to the target times (NaN = no data).
    NaN where fewer than two models have data or beyond `hours`.
    """
    stack = np.stack(members)                                   # (M, N, nt)
    have = np.isfinite(stack).sum(axis=0)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # all-NaN slices
        spread = np.nanmax(stack, axis=0) - np.nanmin(stack, axis=0)
    spread = spread.astype(np.float32)
    spread[(have < 2) | (np.asarray(steps)[None, :] > hours)] = np.nan
    return spread


def blend(ecmwf: PointData, icon: PointData | None, arome: PointData | None):
    """-> (t0, steps, fields{name: (N, nt)}, model_per_step[str]).

    `fields["tsp"]` is the 2 m temperature spread between models (see `temperature_spread`).
    """
    t0 = parse_run(ecmwf.run)
    tgt, steps = target_times(t0)
    base = resample(ecmwf, tgt, steps)
    members = [base["t"].copy()] if "t" in base else []
    names = ["ecmwf"] * len(tgt)
    best = np.zeros(len(tgt))
    for src, only in ((icon, ("t", "td", "u", "v", "wg", "tp", "cc")),
                      (arome, ("t", "td", "u", "v", "wg", "tp", "ssrd"))):
        if src is None:
            continue
        w = weights(src, tgt)
        if not w.any():
            continue
        r = resample(src, tgt, steps)
        if "t" in r and members:
            members.append(r["t"])
        for k in only:
            if k not in r or k not in base:
                continue
            hi = r[k]
            ok = np.isfinite(hi)
            mixed = base[k] * (1 - w[None, :]) + hi * w[None, :]
            base[k] = np.where(ok, mixed, base[k])
        for i in np.nonzero(w >= np.maximum(best, 0.5))[0]:
            names[i] = src.name
            best[i] = w[i]
    if members:
        base["tsp"] = temperature_spread(members, steps)
    return t0, steps, base, names


# ------------------------------------------------------------------ output
def _ints(a: np.ndarray, scale: float) -> list:
    v = np.round(a * scale)
    return [None if not np.isfinite(x) else int(x) for x in v]


def point_record(f: dict[str, np.ndarray], i: int) -> dict:
    u, v = f["u"][i], f["v"][i]
    ws = np.hypot(u, v) * 3.6
    wd = (270.0 - np.degrees(np.arctan2(v, u))) % 360.0
    steps = np.array(config.STEPS)
    dt_s = np.diff(np.concatenate([[steps[0]], steps])) * H
    rad = np.where(dt_s > 0, f["ssrd"][i] / np.where(dt_s > 0, dt_s, 1), np.nan)
    return {
        "t": _ints(f["t"][i], 10), "td": _ints(f["td"][i], 10),
        "ws": _ints(ws, 10), "wd": _ints(wd, 1), "wg": _ints(f["wg"][i] * 3.6, 10),
        "pr": _ints(f["tp"][i], 10), "rad": _ints(rad, 1), "cc": _ints(f["cc"][i] * 100, 1),
        "skt": _ints(f["skt"][i], 10),
        "st": [_ints(f[k][i], 10) for k in ("st1", "st2", "st3")],
        "sm": [_ints(f[k][i], 1000) for k in ("sm1", "sm2", "sm3")],
        "cape": _ints(f["cape"][i], 1),
        **_spread(f, i),
    }


def _spread(f: dict[str, np.ndarray], i: int) -> dict:
    """`tsp` only up to the last step with a value (≤ 72 h), so the file stays small; omitted if empty."""
    if "tsp" not in f:
        return {}
    vals = _ints(f["tsp"][i], 10)
    last = max((k for k, x in enumerate(vals) if x is not None), default=-1)
    return {"tsp": vals[:last + 1]} if last >= 0 else {}


def write_points(out_dir: str, tiles: list[Tile], t0: int, steps, fields, models, run: str,
                 elev: np.ndarray, generated: str, only: set[str] | None = None) -> dict[str, int]:
    """One `fc/{point}.json` per point (contract §3). Points are laid out tile after tile (25 each)
    in `tiles` order. Returns {point_id: bytes}."""
    os.makedirs(os.path.join(out_dir, "fc"), exist_ok=True)
    sizes = {}
    head = {"v": config.SCHEMA_VERSION, "run": run, "generated": generated, "t0": int(t0),
            "steps": [int(s) for s in steps], "models": models}
    for ti, tile in enumerate(tiles):
        for k, pid in enumerate(tile.point_ids()):
            if only is not None and pid not in only:
                continue
            i = ti * 25 + k
            e = elev[i]
            doc = {"v": head["v"], "point": pid, "run": run, "generated": generated, "t0": head["t0"],
                   "steps": head["steps"], "elev": None if not np.isfinite(e) else int(round(float(e))),
                   "models": models, "p": point_record(fields, i)}
            raw = json.dumps(doc, separators=(",", ":")).encode()
            with open(os.path.join(out_dir, "fc", f"{pid}.json"), "wb") as fh:
                fh.write(raw)
            sizes[pid] = len(raw)
    return sizes
