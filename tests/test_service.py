"""The HTTP service: same answers as the training code and the page, and safe with strangers."""
from __future__ import annotations

import hashlib
import json
import logging

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from service import app as srv
from service import core
from src.production import health as H
from src.production import online as O

KEY = "ipo_test_key_for_unit_tests_only"
DEAL = {"price": 22, "range_low": 18, "range_high": 20, "shares_offered": 15e6, "market_average_pop": 0.2}


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("IPO_API_KEYS", hashlib.sha256(KEY.encode()).hexdigest())
    monkeypatch.delenv("IPO_ALLOW_OPEN", raising=False)
    monkeypatch.setenv("IPO_RATE_PER_MIN", "1000")
    with TestClient(srv.app) as c:
        c.headers["X-API-Key"] = KEY
        yield c


def test_service_matches_training_code(client):
    st, rng = O.current_state(), np.random.default_rng(5)
    n = 0
    for lo, w, z, mk in zip(rng.uniform(8, 60, 60), rng.uniform(1, 1.3, 60), rng.uniform(0.6, 1.6, 60), rng.uniform(0, 0.6, 60)):
        hi, price = lo * w, lo * z
        r = client.post("/v1/forecast", json={"price": price, "range_low": lo, "range_high": hi, "shares_offered": 4e7, "market_average_pop": mk})
        if r.status_code == 422:
            continue
        n += 1
        where = "above" if price > hi else "below" if price < lo else "within"
        assert r.json()["expected_return"] == pytest.approx(O.forecast(st, price / ((lo + hi) / 2) - 1, where, mk)["forecast"], abs=1e-4)
    assert n > 35


def test_service_matches_page(client):
    from tests.test_web import run_js
    j = run_js({"deals": [{"price": 22, "lo": 18, "hi": 20, "shares": 15e6, "market": 0.2}]})[0]
    r = client.post("/v1/forecast", json={**DEAL, "candidate_prices": [20.9]}).json()
    assert r["expected_return"] == pytest.approx(j["forecast"], abs=1e-9)
    assert r["ladder"][0]["left_on_table_usd"] == pytest.approx(j["ladder"]["left"], rel=1e-9)
    assert r["ladder"][0]["chance_below_offer"] == j["ladder"]["breaks"]


def test_strangers_are_refused(client):
    for k in ("", "wrong", hashlib.sha256(KEY.encode()).hexdigest()):       # the hash itself is not a key
        assert client.post("/v1/forecast", json=DEAL, headers={"X-API-Key": k}).status_code == 401
    assert client.get("/v1/model", headers={"X-API-Key": ""}).status_code == 401
    assert client.get("/readyz", headers={"X-API-Key": ""}).status_code == 200


@pytest.mark.parametrize("bad", [
    {"price": -1}, {"price": 1e400}, {"price": "NaN"}, {"price": None}, {"range_low": 30}, {"shares_offered": 10}, {"shares_offered": 1e300},
    {"market_average_pop": 9}, {"surprise": 1}, {"candidate_prices": [1] * 51}, {"candidate_prices": [0]}, {"deal_id": "a\nb"}, {"price": 90}])
def test_junk_is_refused_not_crashed(client, bad):
    body = json.dumps({**DEAL, **bad})
    r = client.post("/v1/forecast", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422 and r.headers["X-Request-ID"]


def test_large_body_and_rate_limit(client):
    assert client.post("/v1/forecast", content=b"x" * 20_000).status_code == 413
    srv.S["rate"], srv.S["buckets"] = 3, {}
    codes = [client.post("/v1/forecast", json=DEAL).status_code for _ in range(5)]
    assert codes[:3] == [200] * 3 and codes[-1] == 429


def test_audit_line_has_model_and_inputs_but_no_key(client, caplog, monkeypatch):
    monkeypatch.setattr(srv.log, "propagate", True)
    with caplog.at_level(logging.INFO, logger="ipo"):
        r = client.post("/v1/forecast", json={**DEAL, "deal_id": "PROJECT-X"})
    lines = [json.loads(m) for m in caplog.messages if m.startswith("{")]
    f = next(x for x in lines if x["event"] == "forecast")
    assert f["request_id"] == r.headers["X-Request-ID"] and f["inputs"]["deal_id"] == "PROJECT-X" and len(f["model"]) == 64
    assert KEY not in json.dumps(lines)


def test_refuses_to_start_unsafely(monkeypatch):
    for env in ({}, {"IPO_API_KEYS": "plain-key"}):
        monkeypatch.delenv("IPO_API_KEYS", raising=False)
        monkeypatch.delenv("IPO_ALLOW_OPEN", raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        with pytest.raises(RuntimeError):
            with TestClient(srv.app):
                pass


def test_edited_model_file_is_refused(tmp_path):
    a = json.loads(core.ARTIFACT.read_text())
    a["range"]["k"] = 0.01
    (tmp_path / "x.json").write_text(json.dumps(a))
    with pytest.raises(RuntimeError, match="fingerprint"):
        core.load(tmp_path / "x.json")


def test_health_stands_down_when_it_should():
    rng = np.random.default_rng(1)
    y = rng.normal(0.2, 0.2, 60)
    good = [{"date": f"d{i:02d}", "actual": v, "equal": v + e, "market_level": 0.2} for i, (v, e) in enumerate(zip(y, rng.normal(0, 0.05, 60)))]
    assert H.health(good, "2026-12-01", "2026-12-20")["status"] == "ok"
    assert H.health(good, "2026-06-01", "2026-12-20")["status"] == "watch"
    broken = good[:40] + [{**g, "equal": g["actual"] + 1.0} for g in good[40:]]
    h = H.health(broken, "2026-12-01", "2026-12-20")
    assert h["status"] == "stand_down" and len(h["reasons"]) >= 2


def test_add_deal_needs_two_sources_to_agree(tmp_path):
    import shutil
    p = tmp_path / "f.csv"
    shutil.copy(O.FRESH, p)
    for kw in ({"close_b": 33.0}, {"close_b": float("nan")}):
        with pytest.raises(ValueError, match="disagree"):
            O.add_deal("ZZZZ", "x", "2026-12-01", 22.0, 18.0, 20.0, 30.0, path=p, **kw)
    with pytest.raises(ValueError, match="future"):
        O.add_deal("ZZZZ", "x", "2099-12-01", 22.0, 18.0, 20.0, 30.0, path=p)
    O.add_deal("ZZZZ", "x", "2026-12-01", 22.0, 18.0, 20.0, 30.0, path=p, close_b=30.1)
