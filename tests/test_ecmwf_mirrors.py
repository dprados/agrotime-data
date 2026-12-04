"""ECMWF: a mirror that fails mid-download must not end the build (2026-12-03, S3 answered only 503)."""
import datetime as dt

import numpy as np

from agrotime_pipeline.sources import ecmwf
from agrotime_pipeline.sources.base import SourceStatus

NOW = dt.datetime(2026, 12, 3, 21, 35, tzinfo=dt.timezone.utc)
S3, ECMWF = ecmwf.config.ECMWF_MIRRORS


def _run(monkeypatch, behaviour):
    monkeypatch.setattr(ecmwf, "http_exists", lambda url: True)
    tried = []

    def fake(mirror, run, lats, lons, t0, workers, steps):
        tried.append(mirror)
        return behaviour[mirror]()
    monkeypatch.setattr(ecmwf, "_fetch_from", fake)
    out = ecmwf.fetch(np.array([40.0]), np.array([-3.0]), NOW)
    return out, tried


def _raise():
    raise RuntimeError("too many 503 error responses")


def test_falls_back_when_first_mirror_raises(monkeypatch):
    good = ("data", SourceStatus("ecmwf", True, 1.0, "ok"))
    (data, st), tried = _run(monkeypatch, {S3: _raise, ECMWF: lambda: good})
    assert tried == [S3, ECMWF] and data == "data" and st.ok


def test_falls_back_when_first_mirror_is_incomplete(monkeypatch):
    partial = ("partial", SourceStatus("ecmwf", False, 1.0, "10/900 fields"))
    good = ("full", SourceStatus("ecmwf", True, 1.0, "ok"))
    (data, st), tried = _run(monkeypatch, {S3: lambda: partial, ECMWF: lambda: good})
    assert data == "full" and st.ok


def test_every_mirror_down_reports_failure_without_raising(monkeypatch):
    (data, st), tried = _run(monkeypatch, {S3: _raise, ECMWF: _raise})
    assert data is None and not st.ok and tried == [S3, ECMWF]
