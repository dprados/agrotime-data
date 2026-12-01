import datetime as dt

import numpy as np

from agrotime_pipeline import official as o

NOW = dt.datetime(2026, 12, 1, 12, tzinfo=dt.timezone.utc)

SQUARE = {"name": "Zona", "country": "ES",
          "rings": [np.array([[-2.45, 42.45], [-2.05, 42.45], [-2.05, 42.6], [-2.45, 42.6], [-2.45, 42.45]])]}
TINY = {"name": "Islote", "country": "ES",   # smaller than the 0.05° sampling step
        "rings": [np.array([[-3.21, 40.21], [-3.2, 40.21], [-3.2, 40.22], [-3.21, 40.21]])]}
ZONES = {"ES001": SQUARE, "ES002": TINY}


def info(lang, level="2; yellow; Moderate", atype="6; low-temperature", onset="2026-12-02T00:00:00+01:00",
         expires="2026-12-02T10:00:00+01:00", code="ES001", event="Aviso de temperaturas mínimas"):
    return {"language": lang, "event": event, "onset": onset, "expires": expires,
            "web": "https://www.aemet.es/es/eltiempo/prediccion/avisos",
            "parameter": [{"valueName": "awareness_level", "value": level},
                          {"valueName": "awareness_type", "value": atype}],
            "area": [{"areaDesc": "Ribera", "geocode": [{"valueName": "EMMA_ID", "value": code}]}]}


def alert(ident, infos, msg="Alert", refs=None):
    a = {"identifier": ident, "msgType": msg, "status": "Actual", "sent": "2026-12-01T10:00:00+00:00",
         "info": infos}
    if refs:
        a["references"] = refs
    return {"alert": a}


def test_point_in_polygon_with_hole():
    outer = np.array([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]], float)
    hole = np.array([[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]], float)
    res = o.points_in_rings([outer, hole], np.array([0.5, 2, 3.5, 5]), np.array([0.5, 2, 3.5, 2]))
    assert res.tolist() == [True, False, True, False]


def test_zone_tiles():
    assert o.zone_tiles(SQUARE) == ["42.0_-2.5", "42.5_-2.5"]
    assert o.zone_tiles(TINY) == ["40.0_-3.5"]


def test_normalize_filters_and_shape():
    feeds = {"ES": [
        alert("A1", [info("es-ES"), info("en-GB", event="Low temperature warning")]),
        alert("A2", [info("es-ES", level="1; green; Minor")]),                                  # green
        alert("A3", [info("es-ES", expires="2026-12-01T10:00:00+01:00")]),                     # expired
        alert("A4", [info("es-ES", atype="7; coastalevent")]),                                 # coastal
        alert("A5", [info("es-ES", level="3; orange; Severe", code="ES999")]),                 # unknown zone
        alert("OLD", [info("es-ES", level="3; orange; Severe")]),
        alert("NEW", [info("es-ES", level="4; red; Extreme")], msg="Update", refs="x,OLD,2026-12-01T09:00:00Z"),
    ]}
    items, unknown = o.normalize(feeds, NOW, ZONES, zones_key="test")
    assert unknown == {"ES999"}
    assert [i["id"] for i in items] == ["A1#ES001", "NEW#ES001"]
    a1 = items[0]
    assert a1 == {"id": "A1#ES001", "src": "AEMET", "lvl": "yellow", "event": "Aviso de temperaturas mínimas",
                  "lang": "es", "onset": "2026-12-01T23:00:00Z", "expires": "2026-12-02T09:00:00Z",
                  "area": "Ribera", "tiles": ["42.0_-2.5", "42.5_-2.5"],
                  "url": "https://www.aemet.es/es/eltiempo/prediccion/avisos",
                  "sent": "2026-12-01T10:00:00Z", "desc": None}
    assert items[1]["lvl"] == "red"


def test_tiles_filter_and_language_pick():
    feeds = {"IT": [alert("I1", [info("en-GB", code="ES001"), info("it-IT", code="ES001", event="Allerta")])]}
    items, _ = o.normalize(feeds, NOW, ZONES, tiles_filter={"42.5_-2.5"}, zones_key="test")
    assert len(items) == 1 and items[0]["lang"] == "it" and items[0]["event"] == "Allerta"
    assert items[0]["tiles"] == ["42.5_-2.5"] and items[0]["src"] == "Aeronautica Militare"


def test_real_zone_cache():
    zones = o.load_zones()
    assert len(zones) > 250 and {"ES", "PT", "IT", "MT"} <= {z["country"] for z in zones.values()}
    # Prelitoral sur de Tarragona
    assert "41.0_0.5" in o.zone_tiles(zones["ES193"])
    # Bragança
    assert "41.5_-7.0" in o.zone_tiles(zones["PT008"])
