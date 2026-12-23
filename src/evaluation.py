"""
Evaluation layer: is the signal real, does it survive time, and is it worth
money?

`model.py` answers "how well does each model predict, out of sample, under
LOOCV?" That leaves three questions an investment committee or a quant
interviewer asks next, and this module answers each one on the same
dataset, with the same fold-safe pipelines:

1. IS IT REAL? (permutation test on Q2)
   A modest positive Q2 at n=28 could easily be luck. The test shuffles
   day1_return across companies (destroying any genuine feature-target
   link while keeping every distribution intact), reruns the identical
   LOOCV procedure on each shuffle, and reports how often pure noise scores
   at least as well as the real data. p = (1 + #null >= observed) /
   (1 + n_permutations), the standard finite-sample-valid estimator (never
   exactly 0). A model whose Q2 does not beat this null has not shown
   evidence of signal, whatever its point estimate says.

2. DOES IT SURVIVE TIME? (walk-forward evaluation)
   LOOCV lets a 2021 IPO be predicted by a model that has seen 2024 IPOs.
   For anything an investor would actually use, the only honest test is
   chronological: predict each IPO using ONLY deals that priced strictly
   before it. Scored with the Campbell-Thompson (2008) out-of-sample R2:
   R2_OS = 1 - SSE(model) / SSE(historical mean), where the benchmark is
   the expanding mean of all PRIOR first-day returns -- exactly what a
   naive investor could have known on that date. This is the standard
   bar in the return-predictability literature, and much harder to beat
   than the full-sample mean that Q2 compares against.

3. IS IT WORTH MONEY? (IPO allocation backtest)
   A model can have a low R2 and still rank deals usefully. The backtest
   asks: had an investor subscribed only to the deals the model ranks
   highest, would their average first-day return beat subscribing to every
   deal? Significance comes from a permutation test of the same-size
   random selection. Two versions:
     - cross-sectional (LOOCV predictions, select the top half by
       predicted return; the median threshold uses the whole sample, so
       this is a ranking test, not a tradeable rule), and
     - walk-forward (real-time rule: subscribe if the model's prediction
       beats the median first-day return of all PRIOR deals; no look-ahead
       anywhere).
   Equal-weighted per deal. The caveat that matters, and is printed with
   the result: real allocations are rationed in exactly the hot deals the
   model likes (Rock's 1986 winner's curse), so any backtest return here
   is an UPPER bound on what an outside investor would earn.

Everything is deterministic given SEED, so reruns reproduce exactly.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import model as m
from . import robustness

logger = logging.getLogger(__name__)

SEED = 20260917
N_PERMUTATIONS_DEFAULT = 199          # p-value resolution 1/200
WALK_FORWARD_MIN_TRAIN = 12           # deals needed before the first forecast
BACKTEST_PERMUTATIONS = 10000         # cheap: no refitting, just reshuffles

# GPR's marginal-likelihood optimizer restarts are the expensive part of a
# fit. The permutation test refits LOOCV 200x, so it uses n_restarts=0 for
# BOTH the observed statistic and every null draw. Computing the observed
# Q2 with the same reduced setting keeps the comparison apples-to-apples;
# it may differ slightly from the headline n_restarts=5 Q2 in model.py.
GPR_RESTARTS_FOR_PERMUTATION = 0
GPR_RESTARTS_FOR_WALK_FORWARD = 2


# --------------------------------------------------------------------------
# Scoring helpers
# --------------------------------------------------------------------------

def q2_score(y: np.ndarray, pred: np.ndarray) -> float:
    """Out-of-sample R2 against the full-sample mean (what model.py calls Q2)."""
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - pred) ** 2) / ss_tot)


def r2_out_of_sample(y: np.ndarray, pred: np.ndarray, benchmark: np.ndarray) -> float:
    """Campbell-Thompson (2008) R2_OS: 1 - SSE(model)/SSE(benchmark), where
    the benchmark is a real-time forecast (here, the expanding historical
    mean). Positive means the model beat what a naive investor knew then."""
    y, pred, benchmark = (np.asarray(a, dtype=float) for a in (y, pred, benchmark))
    sse_bench = float(np.sum((y - benchmark) ** 2))
    if sse_bench <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - pred) ** 2) / sse_bench)


# --------------------------------------------------------------------------
# 1. Permutation test on LOOCV Q2
# --------------------------------------------------------------------------

def permutation_test_q2(
    X: pd.DataFrame,
    y: pd.Series,
    loocv_fn,
    n_permutations: int = N_PERMUTATIONS_DEFAULT,
    seed: int = SEED,
    n_jobs: int = -1,
) -> dict:
    """`loocv_fn(X, y) -> np.ndarray` must run the full fold-safe LOOCV
    procedure and return out-of-fold predictions. It is called once on the
    real target and once per shuffled target."""
    y = pd.Series(np.asarray(y, dtype=float), index=X.index)
    observed = q2_score(y.values, loocv_fn(X, y))

    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(y)) for _ in range(n_permutations)]

    def _one(order):
        y_perm = pd.Series(y.values[order], index=X.index)
        return q2_score(y_perm.values, loocv_fn(X, y_perm))

    null = np.array(Parallel(n_jobs=n_jobs)(delayed(_one)(o) for o in perms), dtype=float)
    p_value = float((1 + np.sum(null >= observed)) / (1 + n_permutations))
    return {
        "observed_q2": observed,
        "null_q2": null.tolist(),
        "null_mean": float(np.mean(null)),
        "null_95th_percentile": float(np.percentile(null, 95)),
        "p_value": p_value,
        "n_permutations": int(n_permutations),
        "significant_at_5pct": bool(p_value < 0.05),
    }


# --------------------------------------------------------------------------
# 2. Walk-forward (chronological) evaluation
# --------------------------------------------------------------------------

def walk_forward_predict(
    X: pd.DataFrame,
    y: pd.Series,
    dates: pd.Series,
    estimator_factory,
    min_train: int = WALK_FORWARD_MIN_TRAIN,
) -> pd.DataFrame:
    """Predict each deal from deals that priced STRICTLY before it.

    Returns one row per deal (original index order) with columns:
      pred            model forecast (NaN during the burn-in period)
      hist_mean       expanding mean of prior day1 returns (the benchmark)
      hist_median     expanding median of prior day1 returns (the
                      real-time subscription hurdle for the backtest)
      n_train         number of prior deals used
    Same-day deals never see each other: the training set is `dates < d`,
    not `<=`, so two IPOs pricing on one day are both treated as unknown.
    """
    dates = pd.to_datetime(dates)
    y = pd.Series(np.asarray(y, dtype=float), index=X.index)
    out = pd.DataFrame(
        {"pred": np.nan, "hist_mean": np.nan, "hist_median": np.nan, "n_train": 0},
        index=X.index,
    )
    for idx in X.index:
        train_mask = (dates < dates.loc[idx]).values
        n_train = int(train_mask.sum())
        out.loc[idx, "n_train"] = n_train
        if n_train < min_train:
            continue
        model = estimator_factory()
        model.fit(X.loc[train_mask], y.loc[train_mask])
        out.loc[idx, "pred"] = float(model.predict(X.loc[[idx]])[0])
        out.loc[idx, "hist_mean"] = float(y.loc[train_mask].mean())
        out.loc[idx, "hist_median"] = float(y.loc[train_mask].median())
    return out


def walk_forward_metrics(y: pd.Series, wf: pd.DataFrame) -> dict:
    mask = wf["pred"].notna().values
    yy = np.asarray(y, dtype=float)[mask]
    pred = wf["pred"].values[mask]
    bench = wf["hist_mean"].values[mask]
    if mask.sum() < 3:
        return {"n_forecasts": int(mask.sum()), "r2_os_vs_hist_mean": float("nan")}
    return {
        "n_forecasts": int(mask.sum()),
        "r2_os_vs_hist_mean": r2_out_of_sample(yy, pred, bench),
        "mae_model": float(np.mean(np.abs(yy - pred))),
        "mae_hist_mean": float(np.mean(np.abs(yy - bench))),
        "direction_hit_rate": float(np.mean(np.sign(pred) == np.sign(yy))),
    }


# --------------------------------------------------------------------------
# 3. IPO allocation backtest
# --------------------------------------------------------------------------

def allocation_backtest(
    actual: np.ndarray,
    selected: np.ndarray,
    n_permutations: int = BACKTEST_PERMUTATIONS,
    seed: int = SEED,
) -> dict:
    """Equal-weighted first-day return of the model-selected deals vs. all
    deals in the same evaluation set. p-value: probability that a random
    selection of the SAME number of deals does at least as well."""
    actual = np.asarray(actual, dtype=float)
    selected = np.asarray(selected, dtype=bool)
    n, k = len(actual), int(selected.sum())
    res = {
        "n_deals": n,
        "n_selected": k,
        "mean_return_all": float(actual.mean()) if n else float("nan"),
        "mean_return_selected": float(actual[selected].mean()) if k else float("nan"),
        "mean_return_rejected": float(actual[~selected].mean()) if k < n else float("nan"),
        "hit_rate_selected": float(np.mean(actual[selected] > 0)) if k else float("nan"),
        "hit_rate_all": float(np.mean(actual > 0)) if n else float("nan"),
        "broken_deals_total": int(np.sum(actual < 0)),
        "broken_deals_avoided": int(np.sum((actual < 0) & ~selected)),
    }
    if k == 0 or k == n:
        res.update({"excess_return": float("nan"), "p_value": float("nan")})
        return res
    observed = res["mean_return_selected"] - res["mean_return_all"]
    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations)
    for i in range(n_permutations):
        pick = rng.choice(n, size=k, replace=False)
        null[i] = actual[pick].mean() - res["mean_return_all"]
    res["excess_return"] = float(observed)
    res["p_value"] = float((1 + np.sum(null >= observed)) / (1 + n_permutations))
    return res


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def _prepare(dataset_path: str | Path | None):
    if dataset_path is None:
        df = m.load_dataset()
    else:
        df = m._add_derived_targets(m._add_tech_dummy(pd.read_csv(dataset_path)))
    y = df["day1_return"].astype(float)
    full_cols = m.full_feature_columns(df)
    emb_cols, other_cols = m._embedding_and_other_columns(full_cols)
    X_base = m._clean_X(df, m.BASELINE_FEATURES)
    X_full = m._clean_X(df, full_cols)
    return df, y, X_base, X_full, emb_cols, other_cols


def run_evaluation(
    dataset_path: str | Path | None = None,
    n_permutations: int = N_PERMUTATIONS_DEFAULT,
    n_jobs: int = -1,
    out_dir: Path | None = None,
) -> dict:
    df, y, X_base, X_full, emb_cols, other_cols = _prepare(dataset_path)
    out_dir = Path(out_dir) if out_dir is not None else m.REPORTS
    out_dir.mkdir(parents=True, exist_ok=True)

    ridge_factory = m.ridge_full_factory(emb_cols, other_cols)
    lgbm_factory = m.gbm_regressor_factory(emb_cols, other_cols)
    gpr_perm_factory = m.gpr_ard_factory(m.BASELINE_FEATURES, n_restarts=GPR_RESTARTS_FOR_PERMUTATION)
    gpr_wf_factory = m.gpr_ard_factory(m.BASELINE_FEATURES, n_restarts=GPR_RESTARTS_FOR_WALK_FORWARD)

    # Each spec: (X, LOOCV function, walk-forward factory)
    specs = {
        "baseline_OLS": (X_base, lambda X, yy: m.loocv_predict(X, yy, m.baseline_ols_factory),
                         m.baseline_ols_factory),
        "full_Ridge": (X_full, lambda X, yy: m.loocv_predict(X, yy, ridge_factory), ridge_factory),
        "baseline_GPR_ARD": (X_base, lambda X, yy: m.loocv_predict_gpr(X, yy, gpr_perm_factory)[0],
                             gpr_wf_factory),
        # The tree-ensemble "negative control" from model.py. Tested here too:
        # if it posts the best LOOCV Q2 (it can, at small n), the permutation
        # and walk-forward tests are what say whether that score is real.
        "full_LightGBM_control": (X_full, lambda X, yy: m.loocv_predict(X, yy, lgbm_factory),
                                  lgbm_factory),
    }

    results: dict = {
        "n": int(len(df)),
        "seed": SEED,
        "permutation_test": {},
        "walk_forward": {},
        "allocation_backtest": {},
        "notes": {
            "gpr_restarts_for_permutation": GPR_RESTARTS_FOR_PERMUTATION,
            "gpr_restarts_for_walk_forward": GPR_RESTARTS_FOR_WALK_FORWARD,
            "walk_forward_min_train": WALK_FORWARD_MIN_TRAIN,
            "backtest_caveat": (
                "Equal-weighted per deal and assumes full allocation. Real allocations are "
                "rationed in hot deals (Rock 1986 winner's curse), so backtest returns are an "
                "upper bound on what an outside investor would earn."
            ),
        },
    }

    loocv_preds: dict[str, np.ndarray] = {}
    for name, (X, loocv_fn, _) in specs.items():
        logger.info("Permutation test (%d shuffles): %s", n_permutations, name)
        perm = permutation_test_q2(X, y, loocv_fn, n_permutations=n_permutations, n_jobs=n_jobs)
        results["permutation_test"][name] = perm
        loocv_preds[name] = loocv_fn(X, y)

    wf_table = pd.DataFrame({
        "ticker": df["ticker"], "ipo_date": df["ipo_date"], "regime": df["regime"],
        "actual_day1_return": y,
    })
    dates = pd.to_datetime(df["ipo_date"])
    for name, (X, _, factory) in specs.items():
        logger.info("Walk-forward evaluation: %s", name)
        wf = walk_forward_predict(X, y, dates, factory)
        results["walk_forward"][name] = walk_forward_metrics(y, wf)
        wf_table[f"wf_pred_{name}"] = wf["pred"].values
        if "wf_hist_mean" not in wf_table:
            wf_table["wf_hist_mean"] = wf["hist_mean"].values
            wf_table["wf_hist_median"] = wf["hist_median"].values
            wf_table["wf_n_prior_deals"] = wf["n_train"].values
    wf_table.sort_values("ipo_date").to_csv(out_dir / "walk_forward_predictions.csv", index=False)

    actual = y.values
    for name in ("baseline_GPR_ARD", "full_Ridge"):
        pred = loocv_preds[name]
        cross = allocation_backtest(actual, pred >= np.median(pred))
        wf_pred = wf_table[f"wf_pred_{name}"].values
        live = ~np.isnan(wf_pred)
        real_time = allocation_backtest(
            actual[live], wf_pred[live] > wf_table["wf_hist_median"].values[live],
        )
        results["allocation_backtest"][name] = {
            "cross_sectional_top_half_loocv": cross,
            "walk_forward_real_time_rule": real_time,
        }

    # Robustness: how much of each score is carried by the biggest pops, how
    # wide is the sampling uncertainty, and does the ranking survive when the
    # target is transformed to shrink giant pops? (src/robustness.py)
    logger.info("Robustness checks")
    results["robustness"] = robustness.run_robustness(
        y, df["ticker"].tolist(), loocv_preds,
        refit_specs={n: (specs[n][0], specs[n][1]) for n in ("baseline_GPR_ARD", "baseline_OLS")},
    )

    (out_dir / "evaluation.json").write_text(json.dumps(results, indent=2))
    results["_loocv_preds"] = loocv_preds   # in-memory only, for figures
    results["_walk_forward_table"] = wf_table
    return results


def _fmt_p(p) -> str:
    if p is None or not np.isfinite(p):
        return "= n/a"
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def _fmt_pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 100:+.1f}%"


def print_evaluation_report(res: dict) -> None:
    print("\n=== IS IT REAL? Permutation test on LOOCV Q2 ===")
    print(f"(day1_return shuffled {next(iter(res['permutation_test'].values()))['n_permutations']}x; "
          "p = share of shuffles scoring >= the real data)")
    for name, r in res["permutation_test"].items():
        verdict = "signal" if r["significant_at_5pct"] else "not distinguishable from noise"
        print(f"  {name:<18} Q2 = {r['observed_q2']:+.3f}   null 95th pct = "
              f"{r['null_95th_percentile']:+.3f}   p {_fmt_p(r['p_value'])}   -> {verdict}")

    k = len(res["permutation_test"])
    thr = 0.05 / k
    passed = [n for n, r in res["permutation_test"].items() if r["p_value"] < thr]
    print(f"  Bonferroni for {k} models: need p < {thr:.4f}; passes: {', '.join(passed) or 'none'}")

    print("\n=== DOES IT SURVIVE TIME? Walk-forward (each IPO predicted only from earlier IPOs) ===")
    print("R2_OS = 1 - SSE(model)/SSE(expanding historical mean)  [Campbell-Thompson 2008]")
    for name, r in res["walk_forward"].items():
        if not np.isfinite(r.get("r2_os_vs_hist_mean", float("nan"))):
            print(f"  {name:<18} too few forecasts ({r['n_forecasts']})")
            continue
        print(f"  {name:<18} forecasts = {r['n_forecasts']:>2}   R2_OS = {r['r2_os_vs_hist_mean']:+.3f}   "
              f"MAE model/benchmark = {r['mae_model']:.3f}/{r['mae_hist_mean']:.3f}   "
              f"direction hit rate = {r['direction_hit_rate']:.0%}")

    print("\n=== IS IT WORTH MONEY? IPO allocation backtest (equal-weighted day-1 return) ===")
    for name, r in res["allocation_backtest"].items():
        for label, b in (("ranking test (LOOCV, top half)", r["cross_sectional_top_half_loocv"]),
                         ("real-time rule (walk-forward)", r["walk_forward_real_time_rule"])):
            p = _fmt_p(b.get("p_value", float("nan")))
            print(f"  {name:<18} {label:<32} picked {b['n_selected']:>2}/{b['n_deals']:<2}  "
                  f"picked {_fmt_pct(b['mean_return_selected'])} vs all {_fmt_pct(b['mean_return_all'])}  "
                  f"excess {_fmt_pct(b.get('excess_return'))}  p {p}  "
                  f"breaks avoided {b['broken_deals_avoided']}/{b['broken_deals_total']}")
    print(f"  Caveat: {res['notes']['backtest_caveat']}")

    if "robustness" in res:
        print(robustness.format_robustness_report(res["robustness"]))
