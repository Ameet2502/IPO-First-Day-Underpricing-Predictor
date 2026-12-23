"""Score one deal at the pricing call.

Output for the desk:
  * expected first-day return at the base-case price, the GP's own standard
    deviation, and a 90% conformal interval;
  * a pricing curve over candidate offer prices;
  * the three most similar training deals and how they actually traded;
  * out-of-domain warnings, model id, spec hash and status.

THE PRICING-CURVE ASSUMPTION. Price revision is the strongest feature, but
across past deals a higher revision signals stronger demand, so it comes with
bigger pops. Feeding a higher candidate price straight into the model would
predict a BIGGER pop at a higher price, which is backwards for a pricing
decision. So the curve holds demand fixed: the model predicts the first-day
close at the base-case price, C = p0 x (1 + r0), and at any candidate price p
the expected return is C / p - 1 (the interval scales the same way). The
assumption, printed on every output, is that the first-day close depends on
demand, not on where in the range the deal is priced.
"""
from __future__ import annotations

import warnings
from datetime import datetime, time, timezone

import numpy as np
import pandas as pd

from .config import get_paths, load_config
from .domain import DomainChecker
from .ledger import Ledger, utc_now
from .registry import CAN_PREDICT, RegistryError, champion_id, load_model, status_of
from .schema import Deal, features_at_price, validate_deal

CURVE_ASSUMPTION = ("Pricing curve holds demand fixed: it assumes the first-day close does not depend "
                    "on where in the range the deal is priced. It is not a causal estimate.")


class PredictionRefused(RuntimeError):
    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = reasons


def default_prices(deal: Deal, cfg: dict) -> list[float]:
    pc = cfg["pricing_curve"]
    grid = np.linspace(deal.filing_range_low * pc["low_multiple_of_range_low"],
                       deal.filing_range_high * pc["high_multiple_of_range_high"], int(pc["n_points"]))
    prices = {round(float(p) * 4) / 4 for p in grid}  # quarter-dollar steps
    prices.add(round(deal.base_offer_price, 2))
    return sorted(p for p in prices if p > 0)


def open_cutoff_utc(deal: Deal, cfg: dict) -> datetime:
    hh, mm = (int(v) for v in cfg["logging"]["market_open_utc"].split(":"))
    return datetime.combine(deal.first_trade_date, time(hh, mm), tzinfo=timezone.utc)


def _comparables(pipe, meta: dict, x0: pd.DataFrame, k: int = 3) -> list[dict]:
    """Nearest training deals in the GP's own metric (standardised inputs
    divided by the learned ARD length-scales): the deals the model treats as
    most like this one."""
    feats = meta["features"]
    Xt = pd.DataFrame(meta["training"]["X"])[feats]
    scale = pipe[:-1]
    ls = np.array([meta["ard_length_scales"][f] for f in feats])
    zt = scale.transform(Xt) / ls
    z0 = scale.transform(x0[feats]) / ls
    d = np.sqrt(((zt - z0) ** 2).sum(axis=1))
    order = np.argsort(d)[:k]
    out = []
    for i in order:
        out.append({"ticker": meta["training"]["tickers"][i],
                    "actual_first_day_return": round(meta["training"]["y"][i], 4),
                    "price_revision": round(float(Xt.iloc[i]["price_revision_pct"]), 4),
                    "vc_backed": int(Xt.iloc[i]["vc_backed"]),
                    "gp_distance": round(float(d[i]), 3)})
    return out


def break_probability(meta: dict, expected_close: float, base_price: float, offer_price: float) -> tuple[float, int]:
    """Share of the model's own past misses (leave-one-out errors) that would
    put the first-day close below `offer_price`. An empirical frequency on 28
    deals, not a calibrated probability."""
    err = np.array(meta["training"]["y"]) - np.array(meta["validation"]["loocv_pred"])
    hits = int(np.sum(expected_close + base_price * err < offer_price))
    return hits / len(err), hits


def response_peak(pipe, meta: dict, x0: pd.DataFrame) -> float:
    """Price revision at which the model's forecast tops out for this deal.
    Beyond it the GP predicts a SMALLER pop for stronger demand."""
    feats = meta["features"]
    grid = np.round(np.arange(-0.10, 0.4001, 0.005), 4)
    Z = pd.concat([x0[feats]] * len(grid), ignore_index=True)
    Z["price_revision_pct"] = grid
    return float(grid[int(np.argmax(pipe.predict(Z)))])


def predict_deal(raw: dict, log: bool = True, now: str | None = None, cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    v = validate_deal(raw, cfg)
    if not v.ok:
        raise PredictionRefused(v.errors)
    deal = v.deal

    model_id = champion_id()
    status = status_of(model_id)
    if status not in CAN_PREDICT:
        raise PredictionRefused([f"model {model_id} is {status}: predictions are blocked until sign-off"])
    try:
        pipe, meta, env_warn = load_model(model_id)
    except RegistryError as e:
        raise PredictionRefused([str(e)]) from e

    feats = meta["features"]
    X_train = pd.DataFrame(meta["training"]["X"])[feats]
    tickers = meta["training"]["tickers"]
    x0 = features_at_price(deal, deal.base_offer_price)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mean, std = pipe[-1].predict(pipe[:-1].transform(x0[feats]), return_std=True)
    r0, s0 = float(mean[0]), float(std[0])
    hw = float(meta["conformal"]["half_width"])
    p0 = deal.base_offer_price
    close0 = p0 * (1 + r0)
    close_lo = max(p0 * (1 + r0 - hw), 0.0)
    close_hi = p0 * (1 + r0 + hw)

    prices = deal.candidate_prices or default_prices(deal, cfg)
    curve = []
    for p in prices:
        curve.append({
            "offer_price": round(p, 4),
            "price_revision": round(p / deal.range_mid - 1, 4),
            "gross_proceeds_usd": round(p * deal.shares_offered, 0),
            "expected_return": round(close0 / p - 1, 4),
            "interval_90": [round(close_lo / p - 1, 4), round(close_hi / p - 1, 4)],
            "break_share": round(break_probability(meta, close0, p0, p)[0], 4),
            "expected_money_left_on_table_usd": round((close0 - p) * deal.shares_offered, 0),
        })

    domain = DomainChecker.from_dict(meta["domain"]).check(x0[feats], X_train, tickers)
    warn = list(v.warnings) + env_warn
    for f in domain["range_flags"]:
        warn.append(f"{f['level']}: {f['note']} (value {f['value']:.3f}, training "
                    f"{f['train_min']:.3f} to {f['train_max']:.3f})")
    if domain["nn_level"] != "IN_DOMAIN":
        warn.append(f"{domain['nn_level']}: nearest training deal ({domain['nearest_training_deal']}) is "
                    f"{domain['nn_distance']} away; training deals are usually within "
                    f"{domain['nn_caution_threshold']}")
    rev = float(x0.iloc[0]["price_revision_pct"])
    sr = meta["simple_rule"]
    simple = sr["intercept"] + sr["slope"] * rev
    peak = response_peak(pipe, meta, x0)
    if rev > peak:
        warn.append(f"SHAPE: price revision {rev:+.1%} is past the model's peak ({peak:+.1%}); beyond it the "
                    "model forecasts a smaller pop for stronger demand, which has little data behind it")
    if abs(simple - r0) > cfg["cross_check"]["max_gap"]:
        warn.append(f"CROSS-CHECK: the one-line rule on price revision says {simple:+.0%}, the model says {r0:+.0%}")
    ignored = [f for f in feats if meta["ard_length_scales"][f] > 900]
    if status == "SHADOW":
        warn.append("SHADOW mode: logged and scored only; give it no weight at the pricing call")

    logged_at = now or utc_now()
    before_open = datetime.fromisoformat(logged_at) < open_cutoff_utc(deal, cfg)

    result = {
        "ticker": deal.ticker,
        "deal": deal.as_record(),
        "model": {"model_id": model_id, "status": status, "spec_sha256": meta["spec_sha256"],
                  "artefact_sha256": meta["artefact_sha256"]},
        "features_at_base_price": {k: round(float(x0.iloc[0][k]), 6) for k in feats},
        "base_case": {
            "offer_price": p0,
            "expected_return": round(r0, 4),
            "gp_std": round(s0, 4),
            "interval_90": [round(close_lo / p0 - 1, 4), round(close_hi / p0 - 1, 4)],
            "expected_first_day_close": round(close0, 4),
            "close_interval_90": [round(close_lo, 4), round(close_hi, 4)],
            "break_share": round(break_probability(meta, close0, p0, p0)[0], 4),
            "benchmark_return_training_mean": round(meta["training"]["benchmark_mean_return"], 4),
        },
        "cross_check": {"simple_rule_return": round(simple, 4), "response_peak_revision": round(peak, 4),
                        "inputs_the_model_ignores": ignored},
        "pricing_curve": curve,
        "pricing_curve_assumption": CURVE_ASSUMPTION,
        "comparables": _comparables(pipe, meta, x0, k=3),
        "domain": domain,
        "warnings": warn,
        "computed_at_utc": logged_at,
        "logged_before_open": before_open,
    }
    if not before_open:
        result["warnings"].append("logged after the first-trade cutoff: kept for the record, "
                                  "excluded from official scoring")
    if log:
        entry = Ledger(get_paths().prediction_log).append("prediction", result, now=logged_at)
        result["log"] = {"seq": entry["seq"], "hash": entry["hash"]}
    return result


def format_prediction(r: dict) -> str:
    b, d = r["base_case"], r["domain"]
    lines = [
        f"=== {r['ticker']}  |  model {r['model']['model_id']}  [{r['model']['status']}] ===",
        f"Base case ${b['offer_price']:.2f}: expected first-day return {b['expected_return']:+.1%}  "
        f"(90% interval {b['interval_90'][0]:+.1%} to {b['interval_90'][1]:+.1%}; GP sd {b['gp_std']:.1%})",
        f"  expected first-day close ${b['expected_first_day_close']:.2f} "
        f"(${b['close_interval_90'][0]:.2f} to ${b['close_interval_90'][1]:.2f}); "
        f"model-free benchmark {b['benchmark_return_training_mean']:+.1%}",
        f"Domain: {d['level']}  (nearest training deal {d['nearest_training_deal']}, distance {d['nn_distance']})",
        f"Below-offer close: {b['break_share']:.0%} of the model's past misses were large enough",
        f"One-line rule on price revision alone: {r['cross_check']['simple_rule_return']:+.1%}",
        "Inputs with no effect on this forecast: " + ", ".join(r["cross_check"]["inputs_the_model_ignores"]),
        "",
        "Pricing curve (demand held fixed):",
        "   price   revision   expected   90% interval        money left on table",
    ]
    for c in r["pricing_curve"]:
        lines.append(f"  ${c['offer_price']:>7.2f}  {c['price_revision']:+8.1%}  {c['expected_return']:+9.1%}   "
                     f"{c['interval_90'][0]:+7.1%} to {c['interval_90'][1]:+7.1%}   "
                     f"${c['expected_money_left_on_table_usd'] / 1e6:,.0f}M")
    lines.append("")
    lines.append("Most similar training deals (GP metric): " + ", ".join(
        f"{c['ticker']} {c['actual_first_day_return']:+.0%}" for c in r["comparables"]))
    if r["warnings"]:
        lines.append("Warnings:")
        lines += [f"  - {w}" for w in r["warnings"]]
    if "log" in r:
        lines.append(f"Logged: entry {r['log']['seq']}, hash {r['log']['hash'][:16]}...")
    lines.append(r["pricing_curve_assumption"])
    return "\n".join(lines)
