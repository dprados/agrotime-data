import datetime as dt
import json

from zoneinfo import ZoneInfo

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from agrotime_pipeline import alerts as A
from agrotime_pipeline.cloudkit import CloudKit, Result

UTC = dt.timezone.utc
NOW = int(dt.datetime(2026, 12, 1, 19, 0, tzinfo=UTC).timestamp())     # 20:00 in Madrid
T0 = NOW


def h(when_utc: dt.datetime) -> int:
    return int((when_utc.timestamp() - T0) // 3600)


def flat(v, n=36):
    return [v] * n


def series_with(field, idx, value, base):
    s = {"t": flat(5.0), "skt": flat(5.0), "wg": flat(10.0)}
    s[field] = flat(base)
    s[field][idx] = value
    return s


DAWN = dt.datetime(2026, 12, 2, 6, 0, tzinfo=UTC)        # 7:00 Madrid, 6:00 Lisbon/Canarias
AFTERNOON = dt.datetime(2026, 12, 2, 15, 0, tzinfo=UTC)  # 16:00 Rome


def test_country_language_tz():
    assert (A.country_of("42.5_-2.5"), A._lang("42.5_-2.5")) == ("ES", "es")
    assert (A.country_of("41.0_-8.6"), A._lang("41.0_-8.6")) == ("PT", "pt")
    assert A._lang("37.7_-25.5") == "pt" and str(A.tz_of("37.7_-25.5")) == "Atlantic/Azores"
    assert A._lang("32.7_-16.9") == "pt" and str(A.tz_of("32.7_-16.9")) == "Atlantic/Madeira"
    assert A._lang("45.5_9.2") == "it"
    assert str(A.tz_of("28.1_-15.4")) == "Atlantic/Canary"


def test_detect_families_and_texts():
    series = {
        "42.5_-2.5": series_with("t", h(DAWN), -3.24, 2.0),
        "41.0_-8.6": series_with("t", h(DAWN), -2.6, 3.0),
        "28.1_-15.4": series_with("skt", h(DAWN), -0.4, 4.0),
        "45.5_9.2": series_with("wg", h(AFTERNOON), 62.4, 20.0),
    }
    ev = {(e.celda, e.tipo): e for e in A.detect_events(series, T0, now=NOW)}
    assert set(ev) == {("42.5_-2.5", "helada_aire"), ("41.0_-8.6", "helada_aire"),
                       ("28.1_-15.4", "helada_suelo"), ("45.5_9.2", "viento")}
    e = ev[("42.5_-2.5", "helada_aire")]
    assert (e.titulo, e.mensaje) == ("Helada en la madrugada del miércoles", "Mínima de −3,2 °C hacia las 7:00")
    assert e.fecha == "2026-12-02" and e.clave == "42.5_-2.5|helada_aire|2026-12-02" and e.valor == -3.2
    assert e.record()["fields"]["valor"] == -3.2
    e = ev[("41.0_-8.6", "helada_aire")]
    assert (e.titulo, e.mensaje) == ("Geada na madrugada de quarta-feira", "Mínima de −2,6 °C por volta das 6:00")
    e = ev[("28.1_-15.4", "helada_suelo")]
    assert (e.titulo, e.mensaje) == ("Helada en la madrugada del miércoles", "−0,4 °C en el suelo hacia las 6:00")
    e = ev[("45.5_9.2", "viento")]
    assert (e.titulo, e.mensaje, e.valor) == ("Raffiche forti domani", "Fino a 62 km/h verso le 16:00", 62.0)


def test_write_thresholds():
    s = {"42.5_-2.5": series_with("t", h(DAWN), 2.0, 5.0),        # not below +2.0 → nothing
         "42.6_-2.5": series_with("skt", h(DAWN), 0.94, 5.0),     # 0.9 → near-frost record
         "42.7_-2.5": series_with("wg", h(AFTERNOON), 39.6, 10.0),
         "42.8_-2.5": series_with("wg", h(AFTERNOON), 40.0, 10.0)}
    ev = {(e.celda, e.tipo): e for e in A.detect_events(s, T0, now=NOW)}
    assert set(ev) == {("42.6_-2.5", "helada_suelo"), ("42.8_-2.5", "viento")}
    assert ev[("42.6_-2.5", "helada_suelo")].titulo == "Riesgo de helada en la madrugada del miércoles"
    assert ev[("42.6_-2.5", "helada_suelo")].mensaje == "0,9 °C en el suelo hacia las 7:00"
    assert ev[("42.8_-2.5", "viento")].titulo == "Rachas de viento mañana"


def test_hour_articles_and_nights():
    rome, mad, lis = ZoneInfo("Europe/Rome"), ZoneInfo("Europe/Madrid"), ZoneInfo("Europe/Lisbon")
    one = dt.datetime(2026, 12, 2, 1, 0)
    assert A._at("es", one) == "hacia la 1:00" and A._at("es", one.replace(hour=7)) == "hacia las 7:00"
    assert A._at("pt", one) == "por volta da 1:00" and A._at("pt", one.replace(hour=7)) == "por volta das 7:00"
    assert A._at("it", one) == "verso l'1:00" and A._at("it", one.replace(hour=7)) == "verso le 7:00"
    now = dt.datetime(2026, 12, 1, 20, 0, tzinfo=rome)      # Tuesday evening
    assert A._when("it", dt.datetime(2026, 12, 2, 1, tzinfo=rome), now) == "nella notte tra martedì e mercoledì"
    assert A._when("es", dt.datetime(2026, 12, 2, 1, tzinfo=mad), now) == "en la madrugada del miércoles"
    assert A._when("pt", dt.datetime(2026, 12, 2, 1, tzinfo=lis), now) == "na madrugada de quarta-feira"
    assert A._when("es", dt.datetime(2026, 12, 2, 15, tzinfo=mad), now) == "mañana"
    assert A._when("es", dt.datetime(2026, 12, 3, 15, tzinfo=mad), now) == "el jueves"
    assert A._when("pt", dt.datetime(2026, 12, 5, 15, tzinfo=lis), now) == "no sábado"
    assert A._deg(-1.44) == "−1,4 °C" and A._deg(-1.0) == "−1,0 °C" and A._deg(0.6) == "0,6 °C"
    assert A._deg(-0.04) == "0,0 °C"
    s = {"42.5_-2.5": series_with("t", h(dt.datetime(2026, 12, 2, 0, tzinfo=UTC)), -1.0, 5.0)}   # 1:00 Madrid
    (e,) = A.detect_events(s, T0, now=NOW)
    assert e.mensaje == "Mínima de −1,0 °C hacia la 1:00"


def test_frost_per_madrid_date_and_horizon():
    s = {"t": flat(3.0, 60), "skt": flat(3.0, 60), "wg": flat(0.0, 60)}
    s["t"][h(DAWN)] = -1.0                 # 2 Dec, 07:00 Madrid
    s["t"][h(DAWN) + 24] = -5.0            # 3 Dec, 07:00 Madrid (35 h ahead: inside)
    s["t"][50] = -9.0                      # 50 h ahead: outside the 36 h window
    evs = A.detect_events({"42.5_-2.5": s}, T0, now=NOW)
    assert sorted((e.tipo, e.fecha, e.valor) for e in evs) == [
        ("helada_aire", "2026-12-02", -1.0), ("helada_aire", "2026-12-03", -5.0)]
    assert {e.titulo for e in evs} == {"Helada en la madrugada del miércoles", "Helada fuerte en la madrugada del jueves"}


def test_worse_enough_integer_thresholds():
    w = A.worse_enough
    assert w("helada_suelo", 0.0, 0.6) and w("helada_aire", -1.0, -0.1) and w("helada_aire", -2.0, -1.4)
    assert not w("helada_suelo", 0.1, 0.6) and not w("helada_aire", -1.9, -1.4)
    assert not w("helada_aire", -2.9, -2.0) and w("helada_aire", -3.0, -2.0)
    assert not w("helada_aire", -1.0, -1.0) and not w("helada_aire", 0.5, -1.0)       # better
    assert w("viento", 45.0, 44.0) and w("viento", 50.0, 49.0) and w("viento", 60.0, 41.0)
    assert not w("viento", 49.0, 45.0) and not w("viento", 54.0, 50.0) and not w("viento", 40.0, 47.0)
    assert not w("tratar_manana", 9.0, 3.0)


def test_frost_key_is_the_night():
    s = {"t": flat(5.0, 60), "skt": flat(5.0, 60), "wg": flat(0.0, 60)}
    s["skt"][h(dt.datetime(2026, 12, 1, 22, tzinfo=UTC))] = -0.5     # 23:00 Madrid, 1 Dec
    s["skt"][h(dt.datetime(2026, 12, 2, 5, tzinfo=UTC))] = -2.3      # 6:00 Madrid, 2 Dec, same night
    s["wg"][h(dt.datetime(2026, 12, 1, 22, tzinfo=UTC))] = 45.0      # wind keeps the civil date
    s["wg"][h(dt.datetime(2026, 12, 2, 5, tzinfo=UTC))] = 47.0
    evs = sorted((e.tipo, e.fecha, e.valor) for e in A.detect_events({"42.5_-2.5": s}, T0, now=NOW))
    assert evs == [("helada_suelo", "2026-12-02", -2.3), ("viento", "2026-12-01", 45.0),
                   ("viento", "2026-12-02", 47.0)]


def test_treat_tomorrow():
    start = int(dt.datetime(2026, 12, 2, 8, tzinfo=UTC).timestamp())
    evs = A.detect_events({}, T0, treat={"42.5_-2.5": A.TreatWindow(start, start + 5 * 3600),
                                         "42.6_-2.5": A.TreatWindow(start, start + 2 * 3600),
                                         "45.5_9.2": True, "41.0_-8.6": False}, now=NOW)
    ev = {e.celda: e for e in evs}
    assert set(ev) == {"42.5_-2.5", "45.5_9.2"}
    e = ev["42.5_-2.5"]
    assert e.clave == "42.5_-2.5|tratar_manana|2026-12-02" and e.valor == 5.0
    assert (e.titulo, e.mensaje) == ("Mañana se puede tratar", "Buena ventana de 9:00 a 14:00")
    assert ev["45.5_9.2"].titulo == "Domani si può trattare"


class FakeCK:
    def __init__(self):
        self.created, self.deleted, self.updates = [], [], []

    def modify(self, records, operation="create"):
        res = Result()
        for r in records:
            if operation == "create" and r["recordName"] in self.created:
                res.errors.append({"recordName": r["recordName"], "serverErrorCode": "CONFLICT"})
            else:
                (self.created if operation == "create" else self.updates).append(
                    r["recordName"] if operation == "create" else (r["recordName"], r["fields"]["valor"]))
                res.ok.append({"recordName": r["recordName"]})
        return res

    def delete(self, names):
        self.deleted += list(names)
        return Result(ok=[{"recordName": n} for n in names])


def _events(tmin=-1.4, gust=45.0):
    s = series_with("skt", h(DAWN), tmin, 5.0)
    s["wg"][h(AFTERNOON)] = gust
    return A.detect_events({"42.5_-2.5": s}, T0, now=NOW)


def test_send_ledger_updates_and_cleanup(tmp_path):
    led = tmp_path / "state" / "alerts.json"
    ck = FakeCK()
    s = A.send_alerts(_events(), led, client=ck, now=NOW)
    assert s["created"] == 2 and s["new"] == 2
    sent = json.loads(led.read_text())["sent"]
    assert {k: v["v"] for k, v in sent.items()} == {"42.5_-2.5|helada_suelo|2026-12-02": -1.4,
                                                    "42.5_-2.5|viento|2026-12-02": 45.0}
    # worse but no integer °C / multiple of 5 km/h crossed: untouched
    s = A.send_alerts(_events(-1.9, 49.0), led, client=ck, now=NOW + 3600)
    assert (s["new"], s["updates"], s["skipped"]) == (0, 0, 2) and ck.updates == []
    # better: untouched
    s = A.send_alerts(_events(0.5, 41.0), led, client=ck, now=NOW + 3600)
    assert s["updates"] == 0
    # crosses −2 °C and 50 km/h: update the same records
    s = A.send_alerts(_events(-2.0, 50.0), led, client=ck, now=NOW + 7200)
    assert s["updated"] == 2 and sorted(ck.updates) == [
        ("aviso_42.5_-2.5__helada_suelo__2026-12-02", -2.0), ("aviso_42.5_-2.5__viento__2026-12-02", 50.0)]
    sent2 = json.loads(led.read_text())["sent"]
    assert sent2["42.5_-2.5|helada_suelo|2026-12-02"]["v"] == -2.0
    assert sent2["42.5_-2.5|helada_suelo|2026-12-02"]["t"] == sent["42.5_-2.5|helada_suelo|2026-12-02"]["t"]
    # compared with the last value sent (−2.0 / 50): −2.9 and 54 cross nothing
    s = A.send_alerts(_events(-2.9, 54.0), led, client=ck, now=NOW + 7200)
    assert s["updates"] == 0
    s = A.send_alerts(_events(-3.0, 55.0), led, client=ck, now=NOW + 7200)
    assert s["updated"] == 2
    # lost ledger: CloudKit says CONFLICT → recorded as sent, not as failure
    led.unlink()
    s = A.send_alerts(_events(), led, client=ck, now=NOW)
    assert s["failed"] == 0 and len(json.loads(led.read_text())["sent"]) == 2
    # 3 days later the records are deleted and the keys forgotten
    s = A.send_alerts([], led, client=ck, now=NOW + 3 * 86400 + 60)
    assert s["deleted"] == 2 and sorted(ck.deleted) == sorted(ck.created)
    assert json.loads(led.read_text())["sent"] == {}


def test_dry_run_writes_only_outbox(tmp_path):
    led = tmp_path / "alerts.json"
    A.send_alerts(_events(), led, client=FakeCK(), now=NOW)
    out = tmp_path / "outbox.json"
    s = A.send_alerts(_events(-3.0, 45.0), led, client=None, dry_run=True, dry_run_path=out, now=NOW + 60)
    assert (s["new"], s["updates"]) == (0, 1)
    d = json.loads(out.read_text())
    assert d["create"] == [] and d["delete"] == []
    assert [(u["recordName"], u["valor"], u["previous"]) for u in d["update"]] == [
        ("aviso_42.5_-2.5__helada_suelo__2026-12-02", -3.0, -1.4)]
    assert json.loads(led.read_text())["sent"]["42.5_-2.5|helada_suelo|2026-12-02"]["v"] == -1.4


def _client(**kw):
    pem = ec.generate_private_key(ec.SECP256R1()).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return CloudKit(container="iCloud.test", env="development", key_id="kid", key_pem=pem, **kw)


class FakeResp:
    def __init__(self, data, status=200):
        self.status_code, self._d, self.headers, self.text = status, data, {}, json.dumps(data)

    def json(self):
        return self._d


class FakeSession:
    def __init__(self, responses):
        self.responses, self.bodies, self.headers = list(responses), [], []

    def post(self, url, data, headers, timeout):
        self.bodies.append(json.loads(data))
        self.headers.append(headers)
        return self.responses.pop(0)


def test_cloudkit_omit_fields_batches_and_retry(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    recs = [A.Event(f"test_0.0_{i}", "viento", "2026-12-02", NOW, 55.0, "es", "t", "m").record() for i in range(250)]
    first = [{"recordName": r["recordName"]} for r in recs[:199]] + \
            [{"recordName": recs[199]["recordName"], "serverErrorCode": "THROTTLED", "retryAfter": 0}]
    sess = FakeSession([FakeResp({}, 503), FakeResp({"records": first}),
                        FakeResp({"records": [{"recordName": recs[199]["recordName"]}]}),
                        FakeResp({"records": [{"recordName": r["recordName"]} for r in recs[200:249]] +
                                  [{"recordName": recs[249]["recordName"], "serverErrorCode": "BAD_REQUEST"}]})])
    ck = _client(omit_fields=["inicio", "valor", "clave"], session=sess)
    res = ck.modify(recs)
    assert len(res.ok) == 249 and [e["serverErrorCode"] for e in res.errors] == ["BAD_REQUEST"]
    assert [len(b["operations"]) for b in sess.bodies] == [200, 200, 1, 50]
    assert set(sess.bodies[1]["operations"][0]["record"]["fields"]) == {"celda", "tipo", "titulo", "mensaje"}
    h0 = sess.headers[0]
    assert h0["X-Apple-CloudKit-Request-KeyID"] == "kid" and h0["X-Apple-CloudKit-Request-SignatureV1"]


def test_cloudkit_query_pagination():
    sess = FakeSession([FakeResp({"records": [{"recordName": "a"}], "continuationMarker": "m1"}),
                        FakeResp({"records": [{"recordName": "b"}]})])
    ck = _client(session=sess)
    recs = ck.query("Aviso", {"celda": "test_0.0_0.0"}, limit=1)
    assert [r["recordName"] for r in recs] == ["a", "b"]
    assert sess.bodies[0]["query"]["filterBy"] == [
        {"fieldName": "celda", "comparator": "EQUALS", "fieldValue": {"value": "test_0.0_0.0", "type": "STRING"}}]
    assert sess.bodies[1]["continuationMarker"] == "m1"
