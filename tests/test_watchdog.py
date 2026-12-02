import datetime as dt

from agrotime_pipeline.watchdog import check

NOW = dt.datetime(2026, 12, 2, 18, 0, tzinfo=dt.timezone.utc)


def meta(**kw):
    base = {"generated": "2026-12-02T12:43:27Z", "history_until": "2026-12-01",
            "obs_until": NOW.timestamp() - 3 * 3600,
            "sources": {"ecmwf": {"ok": True}, "observed": {"ok": True}, "alerts": {"ok": True}}}
    base.update(kw)
    return base


def test_healthy():
    assert check(meta(), NOW) == {}


def test_stale_and_missing_generated():
    assert "stale" in check(meta(generated="2026-12-01T10:00:00Z"), NOW)
    assert "stale" in check({}, NOW)


def test_history_obs_and_sources():
    p = check(meta(history_until="2026-11-20", obs_until=NOW.timestamp() - 40 * 3600,
                   sources={"alerts": {"ok": False, "detail": "AUTH"}, "ecmwf": {"ok": True}}), NOW)
    assert set(p) == {"history", "observed-stale", "source:alerts"}
    assert "Avisos push" in p["source:alerts"]
