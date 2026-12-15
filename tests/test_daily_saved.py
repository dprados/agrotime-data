"""The saved 00z run must survive a missing ECMWF orography (step-0 index failed, 2026-12-14)."""
import datetime as dt

import numpy as np

from agrotime_pipeline import daily
from agrotime_pipeline.tiles import Tile

TILE = Tile.from_id("42.5_-2.5")
N = len(TILE.point_ids())


def _fields(steps):
    shape = (N, len(steps))
    return {k: np.ones(shape) for k in ("t", "td", "skt", "tp", "ssrd", "u", "v", "sm1")}


def _capture(monkeypatch):
    seen = {}

    def fake_append(day, times, by_point, state_hist, elev_by_point=None):
        seen["elev"] = elev_by_point
        return [day.isoformat()]

    monkeypatch.setattr(daily.history, "append_ifs", fake_append)
    return seen


def test_missing_orography_is_saved_as_nan_and_falls_back(tmp_path, monkeypatch):
    path = str(tmp_path / "ifs.npz")
    steps = list(range(0, 31, 3))
    daily.save_ifs_hourly(path, 1_797_200_000, steps, _fields(steps), [TILE], None, "2026-12-14T00Z")
    seen = _capture(monkeypatch)
    assert daily.append_saved_day(path, str(tmp_path), dt.date(2026, 12, 15)) == ["2026-12-14"]
    assert seen["elev"] is None  # append_ifs then uses ERA5 orography


def test_old_file_with_none_orography_still_loads(tmp_path, monkeypatch):
    path = str(tmp_path / "ifs.npz")
    a = np.ones((N, 11))
    np.savez_compressed(path, run="2026-12-14T00Z", times=np.arange(11), tiles=np.array([TILE.id]),
                        elev=np.array(None, dtype=object), t=a, td=a, skt=a, pr=a, rad=a, ws10=a, sm1=a)
    seen = _capture(monkeypatch)
    assert daily.append_saved_day(path, str(tmp_path), dt.date(2026, 12, 15)) == ["2026-12-14"]
    assert seen["elev"] is None


def test_orography_kept_when_present(tmp_path, monkeypatch):
    path = str(tmp_path / "ifs.npz")
    steps = list(range(0, 31, 3))
    daily.save_ifs_hourly(path, 1_797_200_000, steps, _fields(steps), [TILE], np.full(N, 420.0), "2026-12-14T00Z")
    seen = _capture(monkeypatch)
    daily.append_saved_day(path, str(tmp_path), dt.date(2026, 12, 15))
    assert set(seen["elev"].values()) == {420.0}
