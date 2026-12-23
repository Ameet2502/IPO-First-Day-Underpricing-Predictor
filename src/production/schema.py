"""Input contract for one deal at the pricing call.

A bank model must fail loudly on bad input. Nothing here fills a missing
value or guesses a type: a deal either passes every check or is refused with
a list of reasons. Features are then computed with the SAME function the
training set used (deal_features.compute_deal_features), so the model never
sees a number built a different way from the numbers it was trained on.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from .. import model as m
from ..deal_features import compute_deal_features
from .config import load_config

REQUIRED = [
    "ticker", "pricing_date", "first_trade_date", "exchange", "deal_type",
    "base_offer_price", "filing_range_low", "filing_range_high",
    "shares_offered", "shares_outstanding_post", "is_tech", "vc_backed", "vix_level",
]
_TICKER = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")


@dataclass
class Deal:
    ticker: str
    pricing_date: date
    first_trade_date: date
    exchange: str
    deal_type: str
    base_offer_price: float
    filing_range_low: float
    filing_range_high: float
    shares_offered: float
    shares_outstanding_post: float
    is_tech: int
    vc_backed: int
    vix_level: float
    lead_underwriters: str = ""
    candidate_prices: list[float] = field(default_factory=list)
    issuer_name: str = ""

    @property
    def range_mid(self) -> float:
        return (self.filing_range_low + self.filing_range_high) / 2.0

    def as_record(self) -> dict:
        d = dict(self.__dict__)
        d["pricing_date"] = self.pricing_date.isoformat()
        d["first_trade_date"] = self.first_trade_date.isoformat()
        return d


@dataclass
class Validation:
    deal: Deal | None
    errors: list[str]
    warnings: list[str]

    @property
    def ok(self) -> bool:
        return not self.errors and self.deal is not None


def _num(raw: dict, key: str, errors: list[str]) -> float | None:
    v = raw.get(key)
    if isinstance(v, bool) or v is None or v == "":
        errors.append(f"{key}: required number is missing")
        return None
    try:
        x = float(v)
    except (TypeError, ValueError, OverflowError):
        errors.append(f"{key}: {str(v)[:40]!r} is not a usable number")
        return None
    if not math.isfinite(x):
        errors.append(f"{key}: must be a finite number")
        return None
    return x


def _flag(raw: dict, key: str, errors: list[str]) -> int | None:
    v = raw.get(key)
    if v in (0, 1, True, False) and not isinstance(v, float):
        return int(v)
    if isinstance(v, str) and v.strip() in ("0", "1"):
        return int(v.strip())
    errors.append(f"{key}: must be 0 or 1, got {v!r}")
    return None


def _date(raw: dict, key: str, errors: list[str]) -> date | None:
    v = raw.get(key)
    try:
        return date.fromisoformat(str(v))
    except (TypeError, ValueError):
        errors.append(f"{key}: must be a date YYYY-MM-DD, got {v!r}")
        return None


def validate_deal(raw: dict, cfg: dict | None = None) -> Validation:
    cfg = cfg or load_config()
    errors: list[str] = []
    warnings: list[str] = []

    if not isinstance(raw, dict):
        return Validation(None, ["the deal must be a set of named fields"], [])
    missing = [k for k in REQUIRED if k not in raw]
    if missing:
        return Validation(None, [f"missing fields: {missing}"], [])

    ticker = str(raw["ticker"]).strip().upper()
    if not _TICKER.match(ticker):
        errors.append(f"ticker: '{raw['ticker']}' is not a valid ticker")
    exchange = str(raw["exchange"]).strip().upper()
    deal_type = str(raw["deal_type"]).strip().upper()

    price = _num(raw, "base_offer_price", errors)
    lo = _num(raw, "filing_range_low", errors)
    hi = _num(raw, "filing_range_high", errors)
    shares = _num(raw, "shares_offered", errors)
    shares_post = _num(raw, "shares_outstanding_post", errors)
    vix = _num(raw, "vix_level", errors)
    is_tech = _flag(raw, "is_tech", errors)
    vc = _flag(raw, "vc_backed", errors)
    d_price = _date(raw, "pricing_date", errors)
    d_trade = _date(raw, "first_trade_date", errors)

    cands_raw = raw.get("candidate_prices") or []
    cands: list[float] = []
    if not isinstance(cands_raw, list):
        errors.append("candidate_prices: must be a list of numbers")
    else:
        for c in cands_raw:
            x = _num({"candidate_prices": c}, "candidate_prices", errors)
            if x is not None:
                cands.append(x)

    if errors:
        return Validation(None, errors, warnings)

    sc, b = cfg["scope"], cfg["input_bounds"]
    # Scope: what the model was built for. Outside it, refuse.
    if deal_type in sc["excluded_deal_types"]:
        errors.append(f"out of scope: deal_type {deal_type} is excluded")
    if deal_type != "OPERATING_COMPANY" and deal_type not in sc["excluded_deal_types"]:
        errors.append(f"out of scope: unknown deal_type {deal_type} (expected OPERATING_COMPANY)")
    if exchange not in sc["allowed_exchanges"]:
        errors.append(f"out of scope: exchange {exchange} is not a US exchange the model covers")
    if price < sc["min_offer_price_usd"]:
        errors.append(f"out of scope: offer price ${price:.2f} is below ${sc['min_offer_price_usd']:.0f}")
    if price * shares < sc["min_gross_proceeds_usd"]:
        errors.append(f"out of scope: gross proceeds ${price * shares / 1e6:.0f}M are below "
                      f"${sc['min_gross_proceeds_usd'] / 1e6:.0f}M")

    # Plausibility: values outside these are typos, not deals.
    if not b["offer_price_usd"][0] <= price <= b["offer_price_usd"][1]:
        errors.append(f"base_offer_price {price} outside plausible bounds {b['offer_price_usd']}")
    if not b["shares_offered"][0] <= shares <= b["shares_offered"][1]:
        errors.append(f"shares_offered {shares:.0f} outside plausible bounds {b['shares_offered']}")
    if not b["vix_level"][0] <= vix <= b["vix_level"][1]:
        errors.append(f"vix_level {vix} outside plausible bounds {b['vix_level']}")
    if lo <= 0 or hi <= 0 or lo > hi:
        errors.append(f"filing range must satisfy 0 < low <= high, got {lo} to {hi}")
    if not b["shares_offered"][0] <= shares_post <= b["max_shares_outstanding"]:
        errors.append(f"shares_outstanding_post {shares_post:.3g} is outside plausible bounds")
    if shares_post < shares:
        errors.append("shares_outstanding_post is smaller than shares_offered")
    if d_trade < d_price:
        errors.append("first_trade_date is before pricing_date")
    if any(not b["offer_price_usd"][0] <= c <= b["offer_price_usd"][1] for c in cands):
        errors.append(f"candidate_prices must all be within {b['offer_price_usd']}")
    if len(cands) > 50:
        errors.append("candidate_prices: at most 50 prices")

    if not errors:
        mid = (lo + hi) / 2.0
        rev = price / mid - 1.0
        if abs(rev) > b["max_abs_price_revision"]:
            errors.append(f"price revision {rev:+.0%} is beyond +/-{b['max_abs_price_revision']:.0%}: check the range")
        elif price < lo or price > hi:
            warnings.append(f"base price ${price:.2f} is outside the filing range ${lo:.2f} to ${hi:.2f} "
                            f"(revision {rev:+.1%})")
        if (d_trade - d_price).days > 3:
            warnings.append(f"first trade is {(d_trade - d_price).days} days after pricing")

    if errors:
        return Validation(None, errors, warnings)

    deal = Deal(
        ticker=ticker, pricing_date=d_price, first_trade_date=d_trade, exchange=exchange,
        deal_type=deal_type, base_offer_price=price, filing_range_low=lo, filing_range_high=hi,
        shares_offered=shares, shares_outstanding_post=shares_post, is_tech=is_tech, vc_backed=vc,
        vix_level=vix, lead_underwriters=str(raw.get("lead_underwriters", "") or ""),
        candidate_prices=sorted(set(cands)), issuer_name=str(raw.get("issuer_name", "") or ""),
    )
    return Validation(deal, [], warnings)


def features_at_price(deal: Deal, offer_price: float) -> pd.DataFrame:
    """The six model features for this deal priced at `offer_price`, built by
    the same function that built the training set."""
    row = pd.Series({
        "offer_price": offer_price,
        "shares_offered": deal.shares_offered,
        "shares_outstanding_post": deal.shares_outstanding_post,
        "lead_underwriters": deal.lead_underwriters,
        "vc_backed": bool(deal.vc_backed),
        "filing_range_low": deal.filing_range_low,
        "filing_range_high": deal.filing_range_high,
    })
    f = compute_deal_features(row)
    values = {
        "log_gross_proceeds": f["log_gross_proceeds"],
        "is_tech": deal.is_tech,
        "vc_backed": deal.vc_backed,
        "share_overhang": f["share_overhang"],
        "vix_level": deal.vix_level,
        "price_revision_pct": f["price_revision_pct"],
    }
    return pd.DataFrame([[values[c] for c in m.BASELINE_FEATURES]], columns=list(m.BASELINE_FEATURES))
