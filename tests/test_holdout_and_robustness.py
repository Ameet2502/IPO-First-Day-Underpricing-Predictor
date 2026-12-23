"""Tests for the frozen-spec holdout harness and the robustness checks."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import holdout as h  # noqa: E402
from src import model as m  # noqa: E402
from src import robustness as rb  # noqa: E402


# ---------------------------------------------------------------- robustness

def test_drop_top_k_q2_exposes_a_score_carried_by_outliers():
    # 10 ordinary deals the model predicts at the mean, plus 2 huge pops it nails.
    y = np.array([0.05] * 10 + [1.0, 1.1])
    pred = np.array([0.05] * 10 + [0.95, 1.05])
    res = rb.drop_top_k_q2(y, pred, ks=(1, 2))
    assert res["all"] > 0.95
    # With the pops removed there is nothing left to explain: the score collapses.
    assert res["drop_top_2"] < res["all"] - 0.5 or np.isnan(res["drop_top_2"])


def test_drop_top_k_skips_k_that_would_leave_too_few_deals():
    y = np.arange(6, dtype=float)
    res = rb.drop_top_k_q2(y, y + 0.1, ks=(1, 5))
    assert "drop_top_1" in res and "drop_top_5" not in res


def test_top_contributors_shares_sum_sensibly():
    y = np.array([0.0, 0.0, 0.0, 3.0])
    top = rb.top_contributors(y, ["A", "B", "C", "D"], n=1)
    assert top[0]["ticker"] == "D" and top[0]["share_of_total_variance"] > 0.7


def test_bootstrap_ci_brackets_the_point_estimate_and_is_reproducible():
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    pred = y + rng.normal(scale=0.5, size=40)
    a = rb.bootstrap_ci(y, pred, n_resamples=300)
    b = rb.bootstrap_ci(y, pred, n_resamples=300)
    assert a == b
    assert a["q2_ci95"][0] <= a["q2"] <= a["q2_ci95"][1]
    assert a["spearman_ci95"][0] <= a["spearman"] <= a["spearman_ci95"][1]


def test_rank_metrics_perfect_ordering():
    y = np.array([0.1, 0.5, 0.9, 2.0])
    r = rb.rank_metrics(y, np.array([1, 2, 3, 4.0]))
    assert r["spearman"] == pytest.approx(1.0) and r["kendall_tau"] == pytest.approx(1.0)
    assert r["top_half_agreement"] == 1.0


def test_target_variant_check_runs_with_a_simple_model():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=25)})
    y = pd.Series(0.3 + 0.5 * X["a"].values + rng.normal(scale=0.1, size=25)).clip(lower=-0.5)
    fn = lambda XX, yy: m.loocv_predict(XX, yy, m.baseline_ols_factory)  # noqa: E731
    out = rb.target_variant_check(X, y, fn)
    assert set(out) == {"log1p_target", "rank_target"}
    assert out["rank_target"]["spearman"] > 0.8


# ------------------------------------------------------------ frozen-spec harness

@pytest.fixture(scope="module")
def train_df():
    return m.load_dataset()


def test_a_fresh_spec_verifies_against_the_code_and_data(train_df):
    spec = h.build_spec(train_df)
    assert h.spec_hash_ok(spec)
    assert h.verify_spec(spec, train_df) == []


def test_editing_the_spec_by_hand_is_detected(train_df):
    spec = h.build_spec(train_df)
    spec["features"] = spec["features"][:-1]
    assert not h.spec_hash_ok(spec)
    assert any("hash" in p for p in h.verify_spec(spec, train_df))


def test_changing_the_code_after_the_freeze_is_detected(train_df, monkeypatch):
    spec = h.build_spec(train_df)
    monkeypatch.setattr(m, "BASELINE_FEATURES", m.BASELINE_FEATURES[:-1])
    problems = h.verify_spec(spec, train_df)
    assert any("features" in p for p in problems)


def test_changing_the_training_data_after_the_freeze_is_detected(train_df):
    spec = h.build_spec(train_df)
    changed = train_df.copy()
    changed.loc[changed.index[0], "day1_return"] += 0.05
    assert any("training data" in p for p in h.verify_spec(spec, changed))


def _fake_holdout_raw(n=18, seed=3):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        offer = float(rng.uniform(10, 60))
        low = offer * rng.uniform(0.8, 1.0)
        rows.append({
            "ticker": f"H{i:02d}", "ipo_date": f"2026-0{1 + i % 9}-15", "is_tech": int(rng.integers(0, 2)),
            "offer_price": offer, "shares_offered": float(rng.uniform(5e6, 5e7)),
            "shares_outstanding_post": float(rng.uniform(1e8, 5e8)),
            "lead_underwriters": "goldman sachs;morgan stanley", "vc_backed": int(rng.integers(0, 2)),
            "filing_range_low": low, "filing_range_high": low * 1.1,
            "vix_level": float(rng.uniform(12, 30)), "day1_close": offer * float(rng.uniform(0.9, 1.6)),
        })
    return pd.DataFrame(rows)


def test_holdout_frame_uses_the_training_feature_definitions():
    raw = _fake_holdout_raw(4)
    out = h.build_holdout_frame(raw)
    r0 = raw.iloc[0]
    mid = (r0.filing_range_low + r0.filing_range_high) / 2
    assert out.loc[0, "price_revision_pct"] == pytest.approx((r0.offer_price - mid) / mid)
    assert out.loc[0, "day1_return"] == pytest.approx(r0.day1_close / r0.offer_price - 1)
    assert list(m.BASELINE_FEATURES) == [c for c in m.BASELINE_FEATURES if c in out.columns]


def test_holdout_frame_refuses_to_impute_missing_deal_terms():
    raw = _fake_holdout_raw(3)
    raw.loc[1, "filing_range_low"] = np.nan
    with pytest.raises(ValueError, match="missing feature values"):
        h.build_holdout_frame(raw)


def test_scoring_end_to_end_and_verdict_logic(train_df):
    spec = h.build_spec(train_df)
    spec["n_restarts_optimizer"] = 0          # speed only; verify_spec is not called here
    ho = h.build_holdout_frame(_fake_holdout_raw(18))
    res = h.score_holdout(train_df, ho, spec)
    assert res["n_holdout_deals"] == 18 and res["n_training_deals"] == len(train_df)
    assert res["verdict"] in {"PASS", "FAIL"}
    assert len(res["per_deal"]) == 18
    few = h.score_holdout(train_df, ho.head(5), spec)
    assert few["verdict"] == "INSUFFICIENT_DEALS"
    assert "VERDICT" in h.format_holdout_report(res)


def test_scoring_refuses_when_holdout_overlaps_training(train_df, tmp_path, monkeypatch):
    spec = h.build_spec(train_df)
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps(spec))
    raw = _fake_holdout_raw(16)
    raw.loc[0, "ticker"] = train_df["ticker"].iloc[0]
    csv = tmp_path / "ho.csv"
    raw.to_csv(csv, index=False)
    with pytest.raises(SystemExit, match="training set"):
        h.cmd_score(csv, path=spec_path, out=tmp_path / "report.json")


def test_freeze_is_locked_once_a_holdout_report_exists(tmp_path, monkeypatch):
    fake_report = tmp_path / "holdout_report.json"
    fake_report.write_text("{}")
    monkeypatch.setattr(h, "REPORT_PATH", fake_report)
    with pytest.raises(SystemExit, match="locked"):
        h.cmd_freeze(force=False, path=tmp_path / "spec.json")
