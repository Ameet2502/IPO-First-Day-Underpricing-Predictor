"""Tests for the evaluation layer: permutation test, walk-forward, backtest."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import evaluation as ev  # noqa: E402
from src import model as model_mod  # noqa: E402
from src import run_pipeline  # noqa: E402


def _ols_loocv(X, y):
    return model_mod.loocv_predict(X, y, model_mod.baseline_ols_factory)


def test_permutation_test_detects_real_signal():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=30), "b": rng.normal(size=30)})
    y = pd.Series(2.0 * X["a"] + 0.1 * rng.normal(size=30))
    res = ev.permutation_test_q2(X, y, _ols_loocv, n_permutations=39, n_jobs=1)
    assert res["observed_q2"] > 0.9
    assert res["p_value"] == pytest.approx(1 / 40)
    assert res["significant_at_5pct"]


def test_permutation_test_does_not_flag_pure_noise():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"a": rng.normal(size=30), "b": rng.normal(size=30)})
    y = pd.Series(rng.normal(size=30))
    res = ev.permutation_test_q2(X, y, _ols_loocv, n_permutations=39, n_jobs=1)
    assert not res["significant_at_5pct"]
    assert 0 < res["p_value"] <= 1


class _SpyRegressor:
    """Records the index of every training set it is fitted on."""
    seen: list = []

    def fit(self, X, y):
        _SpyRegressor.seen.append(list(X.index))
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


def test_walk_forward_never_trains_on_same_day_or_future_deals():
    dates = pd.Series(pd.to_datetime(
        ["2020-01-01", "2020-02-01", "2020-03-01", "2020-03-01", "2020-04-01", "2020-05-01"]))
    X = pd.DataFrame({"x": np.arange(6.0)})
    y = pd.Series([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    _SpyRegressor.seen = []
    wf = ev.walk_forward_predict(X, y, dates, _SpyRegressor, min_train=2)

    # Burn-in: rows 0 and 1 have fewer than 2 prior deals.
    assert wf["pred"].isna().tolist() == [True, True, False, False, False, False]
    # The two same-day deals (rows 2, 3) are each trained on rows 0-1 only.
    assert _SpyRegressor.seen[0] == [0, 1] and _SpyRegressor.seen[1] == [0, 1]
    for train_idx, test_idx in zip(_SpyRegressor.seen, [2, 3, 4, 5]):
        assert all(dates[i] < dates[test_idx] for i in train_idx)
    # Benchmark is the expanding mean of PRIOR returns.
    assert wf.loc[4, "hist_mean"] == pytest.approx(np.mean([0.1, 0.2, 0.3, 0.4]))


def test_r2_out_of_sample_reference_points():
    y = np.array([1.0, 2.0, 3.0])
    bench = np.array([2.0, 2.0, 2.0])
    assert ev.r2_out_of_sample(y, bench, bench) == pytest.approx(0.0)
    assert ev.r2_out_of_sample(y, y, bench) == pytest.approx(1.0)
    assert ev.r2_out_of_sample(y, 2 * bench, bench) < 0


def test_allocation_backtest_arithmetic():
    actual = np.array([0.10, 0.20, -0.10, 0.50])
    selected = np.array([True, False, False, True])
    r = ev.allocation_backtest(actual, selected, n_permutations=200)
    assert r["mean_return_selected"] == pytest.approx(0.30)
    assert r["mean_return_all"] == pytest.approx(0.175)
    assert r["excess_return"] == pytest.approx(0.125)
    assert r["broken_deals_total"] == 1 and r["broken_deals_avoided"] == 1
    assert r["hit_rate_selected"] == 1.0
    assert 0 < r["p_value"] <= 1


def test_allocation_backtest_handles_select_all_or_none():
    actual = np.array([0.1, -0.2, 0.3])
    assert np.isnan(ev.allocation_backtest(actual, np.ones(3, bool))["p_value"])
    assert np.isnan(ev.allocation_backtest(actual, np.zeros(3, bool))["p_value"])


def test_run_evaluation_end_to_end_on_seed_data(tmp_path):
    res = ev.run_evaluation(n_permutations=3, n_jobs=1, out_dir=tmp_path)
    assert set(res["permutation_test"]) == {
        "baseline_OLS", "full_Ridge", "baseline_GPR_ARD", "full_LightGBM_control"}
    for r in res["walk_forward"].values():
        assert r["n_forecasts"] > 0
    assert (tmp_path / "evaluation.json").exists()
    wf = pd.read_csv(tmp_path / "walk_forward_predictions.csv")
    # Every walk-forward forecast had at least the minimum number of prior deals.
    made = wf["wf_pred_full_Ridge"].notna()
    assert (wf.loc[made, "wf_n_prior_deals"] >= ev.WALK_FORWARD_MIN_TRAIN).all()


def test_model_mode_requires_a_dataset():
    with pytest.raises(SystemExit):
        run_pipeline.main(["--mode", "model"])
