"""
Robustness checks for the headline result.

The headline LOOCV Q2 (+0.45 for the 6-feature GP) is one number from 28
deals, and a handful of huge first-day pops can carry a squared-error score.
These checks ask: how much of the score is just the biggest pops, how wide is
the uncertainty around it, and does the ranking signal survive when big
pops are down-weighted?

Everything here works on out-of-fold predictions that already exist (no
refitting), except `target_variant_check`, which refits the same LOOCV
procedure on a transformed target.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261120
TOP_K_GRID = (1, 2, 3, 5)


def _q2(y: np.ndarray, pred: np.ndarray) -> float:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot <= 0:
        return float("nan")
    return float(1.0 - np.sum((y - pred) ** 2) / ss_tot)


def drop_top_k_q2(y: np.ndarray, pred: np.ndarray, ks=TOP_K_GRID) -> dict:
    """Q2 recomputed after removing the k largest ACTUAL first-day returns
    from the scored set (the predictions themselves are unchanged). If Q2
    collapses as k grows, the score is mostly 'did it call the biggest
    pops', not general predictive skill."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    order = np.argsort(-y)
    out = {"all": _q2(y, pred)}
    for k in ks:
        if k >= len(y) - 3:
            continue
        keep = np.ones(len(y), bool)
        keep[order[:k]] = False
        out[f"drop_top_{k}"] = _q2(y[keep], pred[keep])
    return out


def top_contributors(y: np.ndarray, tickers, n: int = 4) -> list[dict]:
    """Share of the total variance (the Q2 denominator) contributed by each
    of the n most extreme deals."""
    y = np.asarray(y, float)
    ss = (y - y.mean()) ** 2
    share = ss / ss.sum()
    idx = np.argsort(-share)[:n]
    return [{"ticker": str(tickers[i]), "actual_return": float(y[i]),
             "share_of_total_variance": float(share[i])} for i in idx]


def bootstrap_ci(y: np.ndarray, pred: np.ndarray, n_resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> dict:
    """Percentile bootstrap over deals (resample (y, out-of-fold pred) pairs
    with replacement) for Q2 and Spearman rho. This treats the LOOCV
    predictions as fixed, so it captures sampling noise in WHICH deals are
    in the sample, not model-refit noise."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    q2s, rhos = [], []
    for _ in range(n_resamples):
        i = rng.integers(0, n, n)
        if np.ptp(y[i]) == 0:
            continue
        q2s.append(_q2(y[i], pred[i]))
        rho = stats.spearmanr(y[i], pred[i]).statistic
        if np.isfinite(rho):
            rhos.append(rho)
    q2s, rhos = np.array(q2s), np.array(rhos)
    return {
        "q2": _q2(y, pred),
        "q2_ci95": [float(np.percentile(q2s, 2.5)), float(np.percentile(q2s, 97.5))],
        "share_of_resamples_q2_below_zero": float(np.mean(q2s < 0)),
        "spearman": float(stats.spearmanr(y, pred).statistic),
        "spearman_ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))],
        "n_resamples": int(n_resamples),
    }


def rank_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """Scale-free checks: do the predictions order the deals correctly,
    regardless of how big the pops were?"""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    hi = y >= np.median(y)
    pick = pred >= np.median(pred)
    return {
        "spearman": float(stats.spearmanr(y, pred).statistic),
        "kendall_tau": float(stats.kendalltau(y, pred).statistic),
        "top_half_agreement": float(np.mean(hi == pick)),
        "median_abs_error": float(np.median(np.abs(y - pred))),
    }


def target_variant_check(X: pd.DataFrame, y: pd.Series, loocv_fn) -> dict:
    """Refit the same LOOCV on two transformed targets that shrink the
    influence of giant pops:

    * log1p(return): converted back before scoring so Q2 is comparable
    * rank of return (0..1): scored by Spearman only, since its scale is
      not dollars-per-dollar comparable

    `loocv_fn(X, y) -> out-of-fold predictions` is the same callable the
    permutation test uses."""
    y = pd.Series(np.asarray(y, float), index=X.index)
    out: dict = {}
    if (y > -0.999).all():
        pred_log = loocv_fn(X, np.log1p(y))
        pred_back = np.expm1(pred_log)
        out["log1p_target"] = {"q2_back_transformed": _q2(y.values, pred_back),
                               "spearman": float(stats.spearmanr(y.values, pred_back).statistic)}
    ranks = y.rank(pct=True)
    pred_rank = loocv_fn(X, ranks)
    out["rank_target"] = {"spearman": float(stats.spearmanr(y.values, pred_rank).statistic)}
    return out


def run_robustness(y: pd.Series, tickers, loocv_preds: dict[str, np.ndarray],
                   refit_specs: dict | None = None) -> dict:
    """`loocv_preds`: model name -> out-of-fold predictions.
    `refit_specs`: optional model name -> (X, loocv_fn) for target variants."""
    yv = np.asarray(y, float)
    res: dict = {"top_contributors": top_contributors(yv, list(tickers)), "models": {}}
    for name, pred in loocv_preds.items():
        res["models"][name] = {
            "drop_top_k": drop_top_k_q2(yv, pred),
            "bootstrap": bootstrap_ci(yv, pred),
            "rank_metrics": rank_metrics(yv, pred),
        }
    for name, (X, fn) in (refit_specs or {}).items():
        res["models"].setdefault(name, {})["target_variants"] = target_variant_check(X, y, fn)
    return res


def format_robustness_report(res: dict) -> str:
    lines = ["", "=== ROBUSTNESS (does the score depend on a few big pops?) ==="]
    tc = ", ".join(f"{c['ticker']} {c['actual_return']:+.0%} ({c['share_of_total_variance']:.0%})"
                   for c in res["top_contributors"])
    lines.append(f"  Deals with the largest share of total variance: {tc}")
    for name, r in res["models"].items():
        d = r.get("drop_top_k", {})
        if d:
            parts = "  ".join(f"{k.replace('drop_top_', 'minus top ')}: {v:+.2f}" for k, v in d.items())
            lines.append(f"  {name}: Q2 {parts}")
        b = r.get("bootstrap")
        if b:
            lines.append(f"    bootstrap 95% CI  Q2 [{b['q2_ci95'][0]:+.2f}, {b['q2_ci95'][1]:+.2f}] "
                         f"({b['share_of_resamples_q2_below_zero']:.0%} of resamples below 0);  "
                         f"Spearman {b['spearman']:+.2f} [{b['spearman_ci95'][0]:+.2f}, "
                         f"{b['spearman_ci95'][1]:+.2f}]")
        rk = r.get("rank_metrics")
        if rk:
            lines.append(f"    ranking only: Kendall tau {rk['kendall_tau']:+.2f}, top-half agreement "
                         f"{rk['top_half_agreement']:.0%}")
        tv = r.get("target_variants")
        if tv:
            bits = []
            if "log1p_target" in tv:
                bits.append(f"log-return target Q2 {tv['log1p_target']['q2_back_transformed']:+.2f}")
            if "rank_target" in tv:
                bits.append(f"rank target Spearman {tv['rank_target']['spearman']:+.2f}")
            lines.append("    " + "; ".join(bits))
    return "\n".join(lines)
