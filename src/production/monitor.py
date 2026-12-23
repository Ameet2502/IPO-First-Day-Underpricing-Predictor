"""Outcomes analysis and ongoing monitoring.

record_outcome(): after the first close, store the actual close from TWO
  sources. If they disagree by more than the tolerance, the outcome is
  refused until someone resolves it and says how.

run_monitor(): verify both logs, pair each outcome with the last prediction
  logged before the open, and apply the rules in configs/production.yaml.
  A breach moves the champion to REVIEW automatically. Nothing here ever
  moves a model back to a usable status: that needs a human sign-off.

replay(): run the same monitor over the frozen holdout deals, in memory,
  without touching the live logs. It shows what the monitor would have
  reported had the model been live from April to August 2025.

Scoring uses the FINAL offer price: the logged prediction fixes the expected
first-day close, so the expected return at the price actually chosen is that
close divided by the final price, minus one (the pricing-curve assumption).
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
from scipy import stats

from .config import get_paths, load_config
from .ledger import Ledger, utc_now
from .predict import PredictionRefused, predict_deal
from .registry import champion_id, load_model, set_status, status_of


class OutcomeRefused(RuntimeError):
    pass


def record_outcome(ticker: str, first_trade_date: str, final_offer_price: float,
                   close_primary: float, source_primary: str,
                   close_secondary: float, source_secondary: str,
                   resolved_close: float | None = None, resolution_note: str = "",
                   cfg: dict | None = None, now: str | None = None) -> dict:
    cfg = cfg or load_config()
    tol = float(cfg["logging"]["outcome_price_tolerance_usd"])
    if not source_primary.strip() or not source_secondary.strip():
        raise OutcomeRefused("both price sources must be named")
    if source_primary.strip().lower() == source_secondary.strip().lower():
        raise OutcomeRefused("the two price sources must be different")
    date.fromisoformat(first_trade_date)
    prices = {"final_offer_price": final_offer_price, "close_primary": close_primary,
              "close_secondary": close_secondary}
    if resolved_close is not None:
        prices["resolved_close"] = resolved_close
    for name, v in prices.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise OutcomeRefused(f"{name}: must be a positive, finite price, got {v!r}")
    diff = abs(float(close_primary) - float(close_secondary))
    if diff > tol:
        if resolved_close is None or not resolution_note.strip():
            raise OutcomeRefused(f"sources disagree by ${diff:.2f} (> ${tol:.2f}): pass resolved_close "
                                 "and a resolution_note saying which source is right and why")
        close = float(resolved_close)
    else:
        close = float(close_primary)
    payload = {
        "ticker": ticker.strip().upper(), "first_trade_date": first_trade_date,
        "final_offer_price": float(final_offer_price), "day1_close": close,
        "first_day_return": close / float(final_offer_price) - 1.0,
        "sources": {source_primary: float(close_primary), source_secondary: float(close_secondary)},
        "resolution_note": resolution_note,
    }
    return Ledger(get_paths().outcome_log).append("outcome", payload, now=now)["payload"]


# --------------------------------------------------------------------------
# Pairing and metrics
# --------------------------------------------------------------------------

def _official_prediction(preds: list[dict], ticker: str, trade_date: str, cfg: dict) -> dict | None:
    """Last prediction for the ticker logged before the first-trade cutoff."""
    hh, mm = (int(v) for v in cfg["logging"]["market_open_utc"].split(":"))
    cutoff = datetime.fromisoformat(f"{trade_date}T{hh:02d}:{mm:02d}:00+00:00")
    best = None
    for e in preds:
        p = e["payload"]
        # The trade date must be the one stated when the prediction was made:
        # otherwise a later date entered with the outcome could turn a late
        # prediction into an "official" one.
        if p["ticker"] == ticker and p["deal"]["first_trade_date"] == trade_date and datetime.fromisoformat(e["logged_at_utc"]) < cutoff:
            best = e
    return best


def pair_prediction_outcome(pred: dict, outcome: dict) -> dict:
    b = pred["base_case"]
    p = outcome["final_offer_price"]
    close0 = b["expected_first_day_close"]
    lo, hi = b["close_interval_90"]
    return {
        "ticker": outcome["ticker"],
        "first_trade_date": outcome["first_trade_date"],
        "predicted_return": close0 / p - 1.0,
        "interval_90": [lo / p - 1.0, hi / p - 1.0],
        "actual_return": outcome["first_day_return"],
        "domain_level": pred["domain"]["level"],
        "features": pred["features_at_base_price"],
        "model_id": pred["model"]["model_id"],
    }


def psi(expected: np.ndarray, actual: np.ndarray, bins: int, binary: bool = False) -> float:
    """Population stability index of `actual` against `expected`."""
    eps = 1e-4
    if binary:
        e = np.array([np.mean(expected == 0), np.mean(expected == 1)])
        a = np.array([np.mean(actual == 0), np.mean(actual == 1)])
    else:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e = np.histogram(expected, edges)[0] / len(expected)
        a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, eps, None), np.clip(a, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_with_null(expected: np.ndarray, actual: np.ndarray, bins: int, binary: bool,
                  n_perm: int = 999, seed: int = 20261223) -> tuple[float, float]:
    """PSI plus a permutation p-value. With 28 training deals and a 20-deal
    window, PSI is large by chance alone: under no shift its expected value
    is roughly (bins - 1) x (1/n_train + 1/n_window), about 0.26 here, which
    is above the usual 0.25 rule of thumb. So the rule only fires when the
    PSI is also unlikely under random relabelling of the pooled deals."""
    obs = psi(expected, actual, bins, binary)
    pooled = np.concatenate([expected, actual])
    n_e = len(expected)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        if psi(perm[:n_e], perm[n_e:], bins, binary) >= obs:
            hits += 1
    return obs, (1 + hits) / (1 + n_perm)


def compute_metrics(pairs: list[dict], meta: dict, cfg: dict) -> dict:
    mon = cfg["monitoring"]
    n = len(pairs)
    out = {"n_scored": n, "min_deals_for_verdict": mon["min_deals_for_verdict"], "triggers": [], "watch": []}
    if n == 0:
        return out
    y = np.array([p["actual_return"] for p in pairs])
    yhat = np.array([p["predicted_return"] for p in pairs])
    bench = meta["training"]["benchmark_mean_return"]
    sse_b = float(np.sum((y - bench) ** 2))
    out["r2_os_vs_training_mean"] = float(1 - np.sum((y - yhat) ** 2) / sse_b) if sse_b > 0 else None
    out["mae_model"] = float(np.mean(np.abs(y - yhat)))
    out["mae_benchmark"] = float(np.mean(np.abs(y - bench)))
    if n >= 3 and np.ptp(y) > 0 and np.ptp(yhat) > 0:
        res = stats.spearmanr(y, yhat, alternative="greater")
        out["spearman_rho"], out["spearman_one_sided_p"] = float(res.statistic), float(res.pvalue)

    w = pairs[-mon["rolling_window"]:]
    covered = [p["interval_90"][0] <= p["actual_return"] <= p["interval_90"][1] for p in w]
    out["interval_coverage_window"] = float(np.mean(covered))
    out["ood_share_window"] = float(np.mean([p["domain_level"] == "OUT_OF_DOMAIN" for p in w]))
    out["caution_or_worse_share_window"] = float(np.mean([p["domain_level"] != "IN_DOMAIN" for p in w]))
    Xt = pd.DataFrame(meta["training"]["X"])
    out["psi_window"], out["psi_p_value"] = {}, {}
    for f in meta["features"]:
        v, pv = psi_with_null(Xt[f].to_numpy(float), np.array([p["features"][f] for p in w], float),
                              int(mon["psi_bins"]), binary=f in ("is_tech", "vc_backed"))
        out["psi_window"][f], out["psi_p_value"][f] = v, pv
    out["window_size"] = len(w)

    if n >= mon["min_deals_for_verdict"]:
        if out["r2_os_vs_training_mean"] is not None and out["r2_os_vs_training_mean"] < mon["min_r2_os"]:
            out["triggers"].append(f"R2 vs training mean {out['r2_os_vs_training_mean']:+.3f} below {mon['min_r2_os']}")
        rho, p = out.get("spearman_rho"), out.get("spearman_one_sided_p")
        if rho is None or rho <= 0 or p >= mon["spearman_max_one_sided_p"]:
            out["triggers"].append(f"rank correlation not significant (rho {rho}, one-sided p {p})")
        if out["interval_coverage_window"] < mon["min_interval_coverage"]:
            out["triggers"].append(f"90% interval coverage {out['interval_coverage_window']:.0%} "
                                   f"below {mon['min_interval_coverage']:.0%}")
        if out["ood_share_window"] > mon["max_ood_share"]:
            out["triggers"].append(f"out-of-domain share {out['ood_share_window']:.0%} above {mon['max_ood_share']:.0%}")
    for f, v in out["psi_window"].items():
        pv = out["psi_p_value"][f]
        significant = pv < mon["psi_max_p"]
        if n >= mon["min_deals_for_verdict"] and v > mon["psi_review"] and significant:
            out["triggers"].append(f"input drift on {f}: PSI {v:.2f} above {mon['psi_review']} (permutation p {pv:.3f})")
        elif v > mon["psi_watch"] and significant:
            out["watch"].append(f"input drift on {f}: PSI {v:.2f} (permutation p {pv:.3f})")
    out["recommended_status"] = "REVIEW" if out["triggers"] else None
    if n < mon["min_deals_for_verdict"]:
        out["note"] = f"{n} scored deals: no verdict before {mon['min_deals_for_verdict']}"
    return out


def run_monitor(apply: bool = True, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    paths = get_paths()
    model_id = champion_id()
    _, meta, _ = load_model(model_id)
    pl, ol = Ledger(paths.prediction_log), Ledger(paths.outcome_log)
    integrity = {}
    for name, led in (("predictions", pl), ("outcomes", ol)):
        ok, bad, n = led.verify()
        integrity[name] = {"ok": ok, "first_broken": bad, "entries": n}
    report = {"generated_at_utc": utc_now(), "model_id": model_id, "status_before": status_of(model_id),
              "mode": "live", "integrity": integrity, "log_heads": {"predictions": pl.head(), "outcomes": ol.head()}}

    if not all(v["ok"] for v in integrity.values()):
        report["metrics"] = {"triggers": ["a log's hash chain is broken"], "watch": []}
        report["recommended_status"] = "BLOCKED"
    else:
        preds = [e for e in pl.entries() if e["kind"] == "prediction" and e["payload"]["model"]["model_id"] == model_id]
        latest: dict[str, dict] = {}
        for e in ol.entries():
            latest[e["payload"]["ticker"]] = e["payload"]
        pairs, unmatched = [], []
        for t, o in sorted(latest.items(), key=lambda kv: kv[1]["first_trade_date"]):
            pe = _official_prediction(preds, t, o["first_trade_date"], cfg)
            if pe is None:
                unmatched.append(t)
            else:
                pairs.append(pair_prediction_outcome(pe["payload"], o))
        metrics = compute_metrics(pairs, meta, cfg)
        report.update({"metrics": metrics, "unscored_outcomes_no_prediction_before_open": unmatched,
                       "pairs": pairs, "recommended_status": metrics.get("recommended_status")})

    rec, before = report["recommended_status"], report["status_before"]
    escalate = apply and rec is not None and (
        (rec == "BLOCKED" and before != "BLOCKED") or (rec == "REVIEW" and before not in ("REVIEW", "BLOCKED")))
    if escalate:
        set_status(model_id, report["recommended_status"], by="monitor (automatic)",
                   note="; ".join(report["metrics"]["triggers"]), cfg=cfg)
        report["status_after"] = report["recommended_status"]
    else:
        report["status_after"] = status_of(model_id)
    _write_reports(report, "monitoring_report")
    return report


def replay(holdout_csv: str, cfg: dict | None = None) -> dict:
    """The live monitor run over the frozen holdout deals, in memory only."""
    cfg = cfg or load_config()
    model_id = champion_id()
    _, meta, _ = load_model(model_id)
    df = pd.read_csv(holdout_csv)
    df = df[df["day1_close"].notna()]
    pairs, refused = [], []
    for _, r in df.iterrows():
        trade = date.fromisoformat(str(r["ipo_date"]))
        raw = {
            "ticker": r["ticker"], "pricing_date": (trade - timedelta(days=1)).isoformat(),
            "first_trade_date": trade.isoformat(), "exchange": "NASDAQ",  # not recorded in the holdout file
            "deal_type": "OPERATING_COMPANY", "base_offer_price": r["offer_price"],
            "filing_range_low": r["filing_range_low"], "filing_range_high": r["filing_range_high"],
            "shares_offered": r["shares_offered"], "shares_outstanding_post": r["shares_outstanding_post"],
            "is_tech": int(r["is_tech"]), "vc_backed": int(r["vc_backed"]), "vix_level": r["vix_level"],
            "lead_underwriters": r.get("lead_underwriters", ""),
        }
        try:
            pred = predict_deal(raw, log=False, now=f"{raw['pricing_date']}T22:00:00+00:00", cfg=cfg)
        except PredictionRefused as e:
            refused.append({"ticker": r["ticker"], "reasons": e.reasons})
            continue
        outcome = {"ticker": r["ticker"], "first_trade_date": trade.isoformat(),
                   "final_offer_price": float(r["offer_price"]),
                   "first_day_return": float(r["day1_close"]) / float(r["offer_price"]) - 1.0}
        pairs.append(pair_prediction_outcome(pred, outcome))
    metrics = compute_metrics(pairs, meta, cfg)
    report = {"generated_at_utc": utc_now(), "model_id": model_id, "mode": "replay (not live, logs untouched)",
              "source": str(holdout_csv), "metrics": metrics, "refused": refused, "pairs": pairs,
              "domain_counts": pd.Series([p["domain_level"] for p in pairs]).value_counts().to_dict(),
              "recommended_status": metrics.get("recommended_status")}
    _write_reports(report, "replay_holdout_report")
    return report


def _write_reports(report: dict, stem: str) -> None:
    paths = get_paths()
    (paths.reports_dir / f"{stem}.json").write_text(json.dumps(report, indent=2, default=str))
    (paths.reports_dir / f"{stem}.md").write_text(format_monitor(report))


def format_monitor(r: dict) -> str:
    m = r.get("metrics", {})
    lines = [f"# Monitoring report ({r['mode']})", "",
             f"Model `{r['model_id']}`, generated {r['generated_at_utc']}.", ""]
    if "integrity" in r:
        for k, v in r["integrity"].items():
            lines.append(f"- {k} log: {'intact' if v['ok'] else 'BROKEN at entry ' + str(v['first_broken'])}, "
                         f"{v['entries']} entries")
    lines.append(f"- scored deals: {m.get('n_scored', 0)}")
    for key, label, fmt in (("r2_os_vs_training_mean", "R2 vs training mean", "{:+.3f}"),
                            ("spearman_rho", "Spearman rho", "{:+.2f}"),
                            ("spearman_one_sided_p", "one-sided p", "{:.4f}"),
                            ("mae_model", "MAE model", "{:.3f}"), ("mae_benchmark", "MAE benchmark", "{:.3f}"),
                            ("interval_coverage_window", "90% interval coverage (window)", "{:.0%}"),
                            ("ood_share_window", "out-of-domain share (window)", "{:.0%}"),
                            ("caution_or_worse_share_window", "caution or worse (window)", "{:.0%}")):
        if m.get(key) is not None:
            lines.append(f"- {label}: {fmt.format(m[key])}")
    if m.get("psi_window"):
        lines.append("- PSI by feature, window vs training (permutation p): " +
                     ", ".join(f"{k} {v:.2f} (p {m['psi_p_value'][k]:.3f})" for k, v in m["psi_window"].items()))
    lines += ["", "**Triggers:** " + ("; ".join(m.get("triggers", [])) or "none"),
              "", "**Watch:** " + ("; ".join(m.get("watch", [])) or "none")]
    if m.get("note"):
        lines += ["", m["note"]]
    lines += ["", f"Recommended status: {r.get('recommended_status') or 'no change'}"]
    if "status_after" in r:
        lines.append(f"Status: {r['status_before']} -> {r['status_after']}")
    return "\n".join(lines) + "\n"
