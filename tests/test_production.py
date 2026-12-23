"""Tests for the production layer. Every test runs in its own temporary
IPO_PRODUCTION_HOME, so the real registry and logs are never touched."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.production import config as pconfig
from src.production.domain import DomainChecker
from src.production.ledger import Ledger
from src.production.registry import RegistryError, conformal_half_width

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((ROOT / "examples" / "deal_example.json").read_text())


@pytest.fixture(scope="module")
def prod_home(tmp_path_factory):
    """One registered champion shared by the slower tests in this module."""
    import os
    home = tmp_path_factory.mktemp("prod")
    old = os.environ.get("IPO_PRODUCTION_HOME")
    os.environ["IPO_PRODUCTION_HOME"] = str(home)
    from src.production.registry import register
    info = register(note="test")
    yield home, info
    if old is None:
        os.environ.pop("IPO_PRODUCTION_HOME", None)
    else:
        os.environ["IPO_PRODUCTION_HOME"] = old


def deal(**changes):
    d = {k: v for k, v in EXAMPLE.items() if not k.startswith("_")}
    d.update(changes)
    return d


# ---------------------------------------------------------------- schema

def test_valid_example_passes():
    from src.production.schema import validate_deal
    v = validate_deal(deal())
    assert v.ok, v.errors


@pytest.mark.parametrize("changes, fragment", [
    ({"deal_type": "SPAC"}, "out of scope"),
    ({"base_offer_price": 4.0}, "below $5"),
    ({"shares_offered": 1000000}, "below $100M"),
    ({"exchange": "LSE"}, "not a US exchange"),
    ({"filing_range_low": 30.0, "filing_range_high": 20.0}, "0 < low <= high"),
    ({"shares_outstanding_post": 1000}, "smaller than shares_offered"),
    ({"vix_level": 400}, "plausible"),
    ({"vc_backed": 0.5}, "0 or 1"),
    ({"base_offer_price": None}, "missing"),
    ({"first_trade_date": "2025-06-01"}, "before pricing_date"),
    ({"base_offer_price": 60.0}, "price revision"),
])
def test_bad_or_out_of_scope_input_is_refused(changes, fragment):
    from src.production.schema import validate_deal
    v = validate_deal(deal(**changes))
    assert not v.ok
    assert any(fragment in e for e in v.errors), v.errors


def test_missing_field_is_refused_not_filled():
    from src.production.schema import validate_deal
    d = deal()
    d.pop("vix_level")
    v = validate_deal(d)
    assert not v.ok and "missing fields" in v.errors[0]


def test_features_match_training_feature_code():
    """The service must build features exactly as the training set did."""
    from src.deal_features import compute_deal_features
    from src.production.schema import features_at_price, validate_deal
    d = validate_deal(deal()).deal
    x = features_at_price(d, 31.0).iloc[0]
    import pandas as pd
    ref = compute_deal_features(pd.Series({
        "offer_price": 31.0, "shares_offered": d.shares_offered,
        "shares_outstanding_post": d.shares_outstanding_post, "vc_backed": True,
        "filing_range_low": 27.0, "filing_range_high": 28.0, "lead_underwriters": ""}))
    assert x["log_gross_proceeds"] == pytest.approx(ref["log_gross_proceeds"])
    assert x["price_revision_pct"] == pytest.approx(31.0 / 27.5 - 1)
    assert x["share_overhang"] == pytest.approx(ref["share_overhang"])


# ---------------------------------------------------------------- conformal + domain

def test_conformal_half_width_is_the_kth_order_statistic():
    r = np.arange(1, 29, dtype=float)                   # 28 residuals 1..28
    k = math.ceil(29 * 0.9)                             # 27
    assert conformal_half_width(r, 0.10) == 27.0 == r[k - 1]
    assert conformal_half_width(r[:5], 0.10) == float("inf")  # too few for 90%


def test_repo_conformal_uses_correct_order_statistic():
    """Regression test for the v24 fix: 27 calibration scores, alpha 0.10,
    must give the 26th smallest, not the maximum."""
    from src import model as m
    y = np.zeros(28)
    pred = np.arange(28, dtype=float)                   # |residual| = 0..27
    out = m.loocv_conformal_intervals(y, pred, alpha=0.10)
    cal0 = np.sort(np.delete(np.abs(y - pred), 0))      # 1..27
    assert out["half_width"][0] == cal0[26 - 1]


def test_domain_checker_flags_extrapolation():
    import pandas as pd
    X = pd.DataFrame({"a": np.linspace(0, 10, 20), "is_tech": [0, 1] * 10})
    dc = DomainChecker.fit(X, {"range_tolerance": 0.25, "caution_nn_quantile": 0.9,
                               "ood_nn_multiple_of_max": 1.5})
    tick = [str(i) for i in range(20)]
    assert dc.check(pd.DataFrame({"a": [5.0], "is_tech": [1]}), X, tick)["level"] == "IN_DOMAIN"
    assert dc.check(pd.DataFrame({"a": [11.0], "is_tech": [1]}), X, tick)["range_flags"][0]["level"] == "CAUTION"
    assert dc.check(pd.DataFrame({"a": [20.0], "is_tech": [1]}), X, tick)["level"] == "OUT_OF_DOMAIN"


# ---------------------------------------------------------------- ledger

def test_ledger_detects_any_edit(tmp_path):
    led = Ledger(tmp_path / "log.jsonl")
    for i in range(3):
        led.append("x", {"i": i})
    assert led.verify() == (True, None, 3)
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    e = json.loads(lines[1])
    e["payload"]["i"] = 99
    lines[1] = json.dumps(e)
    (tmp_path / "log.jsonl").write_text("\n".join(lines) + "\n")
    ok, bad, _ = led.verify()
    assert not ok and bad == 1
    with pytest.raises(RuntimeError):
        led.append("x", {"i": 3})


def test_ledger_detects_deleted_line(tmp_path):
    led = Ledger(tmp_path / "log.jsonl")
    for i in range(3):
        led.append("x", {"i": i})
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    (tmp_path / "log.jsonl").write_text("\n".join([lines[0], lines[2]]) + "\n")
    assert led.verify()[0] is False


# ---------------------------------------------------------------- registry, predict, monitor

def test_registered_model_reproduces_headline(prod_home):
    _, info = prod_home
    assert info["status"] == "SHADOW"
    assert info["loocv_q2"] == pytest.approx(0.45, abs=0.01)


def test_tampered_artefact_is_refused(prod_home):
    from src.production.registry import champion_id, load_model
    home, _ = prod_home
    art = home / "models" / "registry" / champion_id() / "model.joblib"
    original = art.read_bytes()
    try:
        art.write_bytes(original + b"x")
        with pytest.raises(RegistryError, match="does not match its recorded hash"):
            load_model(champion_id())
    finally:
        art.write_bytes(original)


def test_prediction_output_and_pricing_curve(prod_home):
    from src.production.predict import predict_deal
    r = predict_deal(deal(), log=False)
    b = r["base_case"]
    assert b["interval_90"][0] < b["expected_return"] < b["interval_90"][1]
    curve = r["pricing_curve"]
    rets = [c["expected_return"] for c in curve]
    assert rets == sorted(rets, reverse=True), "higher price must mean a lower expected pop"
    at_base = next(c for c in curve if c["offer_price"] == 31.0)
    assert at_base["expected_return"] == pytest.approx(b["expected_return"], abs=1e-4)
    assert len(r["comparables"]) == 3
    assert r["domain"]["level"] in ("IN_DOMAIN", "CAUTION", "OUT_OF_DOMAIN")
    assert any("SHADOW" in w for w in r["warnings"])


def test_prediction_is_logged_and_timing_is_checked(prod_home):
    from src.production.config import get_paths
    from src.production.predict import predict_deal
    early = predict_deal(deal(), log=True, now="2025-06-04T22:00:00+00:00")
    late = predict_deal(deal(), log=True, now="2025-06-05T15:00:00+00:00")
    assert early["logged_before_open"] and not late["logged_before_open"]
    assert Ledger(get_paths().prediction_log).verify()[0]


def test_outcome_needs_two_agreeing_sources(prod_home):
    from src.production.monitor import OutcomeRefused, record_outcome
    with pytest.raises(OutcomeRefused, match="disagree"):
        record_outcome("CRCL", "2025-06-05", 31.0, 83.23, "exchange", 83.50, "vendor")
    with pytest.raises(OutcomeRefused, match="different"):
        record_outcome("CRCL", "2025-06-05", 31.0, 83.23, "exchange", 83.23, "exchange")
    o = record_outcome("CRCL", "2025-06-05", 31.0, 83.23, "exchange", 83.23, "vendor",
                       now="2025-06-05T21:00:00+00:00")
    assert o["first_day_return"] == pytest.approx(83.23 / 31 - 1)


def test_monitor_scores_only_pre_open_prediction(prod_home):
    from src.production.monitor import run_monitor
    rep = run_monitor(apply=False)
    assert rep["metrics"]["n_scored"] == 1
    assert rep["pairs"][0]["ticker"] == "CRCL"
    assert "no verdict before" in rep["metrics"]["note"]


def test_monitor_trigger_moves_model_to_review(prod_home, monkeypatch):
    from src.production import monitor as mon
    from src.production.registry import champion_id, load_model, set_status, status_of
    _, meta, _ = load_model(champion_id())
    bad = [{"ticker": f"T{i}", "first_trade_date": "2025-01-01", "predicted_return": 1.0,
            "interval_90": [0.9, 1.1], "actual_return": -0.1, "domain_level": "IN_DOMAIN",
            "features": {f: float(meta["training"]["X"][f][i % 28]) for f in meta["features"]},
            "model_id": champion_id()} for i in range(16)]
    m = mon.compute_metrics(bad, meta, pconfig.load_config())
    assert m["recommended_status"] == "REVIEW"
    assert any("below" in t for t in m["triggers"])
    monkeypatch.setattr(mon, "compute_metrics", lambda pairs, meta, cfg: m)
    rep = mon.run_monitor(apply=True)
    assert rep["status_after"] == "REVIEW" and status_of(champion_id()) == "REVIEW"
    from src.production.predict import PredictionRefused, predict_deal
    with pytest.raises(PredictionRefused, match="REVIEW"):
        predict_deal(deal(), log=False)
    set_status(champion_id(), "SHADOW", by="Test Validator", note="test reset")


def test_owner_cannot_validate_own_model(prod_home):
    from src.production.registry import champion_id, set_status
    owner = pconfig.load_config()["model"]["owner"]
    with pytest.raises(RegistryError, match="other than the model owner"):
        set_status(champion_id(), "ACTIVE", by=owner, note="self sign-off")


def test_replay_reproduces_frozen_holdout(prod_home):
    from src.production.monitor import replay
    rep = replay(str(ROOT / "data" / "holdout" / "holdout_primary_20.csv"))
    assert rep["metrics"]["n_scored"] == 20
    ho = json.loads((ROOT / "reports" / "holdout_report.json").read_text())
    assert rep["metrics"]["r2_os_vs_training_mean"] == pytest.approx(ho["r2_os_vs_training_mean"], abs=1e-6)


# ---------------------------------------------------------------- hostile input

HOSTILE = [None, "", float("nan"), float("inf"), -float("inf"), -1, 0, 1e308, "abc", [], {}, True, "1e400",
           [float("nan")], [float("inf")], [1e-300], 10 ** 400]


def test_hostile_input_never_crashes_or_returns_junk(prod_home):
    from src.production.predict import PredictionRefused, predict_deal

    def finite(o):
        if isinstance(o, float):
            return math.isfinite(o)
        if isinstance(o, dict):
            return all(map(finite, o.values()))
        return all(map(finite, o)) if isinstance(o, list) else True

    for key in deal():
        for bad in HOSTILE:
            try:
                assert finite(predict_deal(deal(**{key: bad}), log=False)), (key, bad)
            except PredictionRefused:
                pass
    for raw in ([], None, "x"):
        with pytest.raises(PredictionRefused):
            predict_deal(raw, log=False)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 0.0, -5.0])
def test_outcome_refuses_impossible_prices(prod_home, bad):
    from src.production.monitor import OutcomeRefused, record_outcome
    with pytest.raises(OutcomeRefused, match="positive, finite"):
        record_outcome("CRCL", "2025-06-05", 31.0, bad, "a", 83.23, "b")


def test_later_trade_date_cannot_rescue_a_late_prediction():
    from src.production.monitor import _official_prediction
    late = {"logged_at_utc": "2025-06-05T20:00:00+00:00",
            "payload": {"ticker": "X", "deal": {"first_trade_date": "2025-06-05"}}}
    cfg = pconfig.load_config()
    assert _official_prediction([late], "X", "2025-06-05", cfg) is None
    assert _official_prediction([late], "X", "2025-06-09", cfg) is None


def test_far_above_range_deal_carries_a_shape_warning(prod_home):
    from src.production.predict import predict_deal
    r = predict_deal(deal(base_offer_price=36.0), log=False)
    assert any(w.startswith("SHAPE") for w in r["warnings"])
    assert any(w.startswith("CROSS-CHECK") for w in r["warnings"])
    assert "vix_level" in r["cross_check"]["inputs_the_model_ignores"]
