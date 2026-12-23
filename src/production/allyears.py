"""Version 2: an all-years forecast.

The v1 Gaussian Process learned from 28 deals and failed most of its stress
test (reports/production/STRESS_TEST.md). Version 2 trades cleverness for
evidence. It is the plain average of two forecasts:

  history rule   market level x multiplier for where the deal priced
                 (below / within / above its range). The multipliers come
                 from Ritter's tables for 1980-2019, 8,614 US IPOs.
                 None of this project's deals is used to set them.
  revision line  a straight line of first-day return on price revision,
                 fitted on this project's 48 deals, held flat outside the
                 revisions seen in those deals.

market level = average of (last full year's mean first-day return, mean of
all IPOs since 1980), both known before the deal prices. That form was picked
on 1985-2018 data.

So the forecast always rises with demand, scales with how hot the IPO market
is, and cannot be swung by one deal.
"""
from __future__ import annotations

import json


import numpy as np
import pandas as pd
from scipy import stats

from .. import holdout as hold
from .. import model as m
from .config import REPO_ROOT
from .ledger import canonical, sha256, utc_now
from .registry import conformal_half_width

HIST = REPO_ROOT / "data" / "history"
SPEC = REPO_ROOT / "configs" / "frozen_spec_v2_allyears.json"
POS = ("below", "within", "above")
ERAS_USED = ("1980-1989", "1990-1998", "1999-2000", "2001-2019")
ALPHA = 0.10

CRITERIA = {
    "deals": "US IPOs of operating companies with base proceeds of at least $100M and first trade after "
             "2025-08-14, taken from the chosen source list in full. No SPACs, funds, REITs, unit offers, "
             "uplistings or direct listings. A deal is dropped only when its range or first close cannot be "
             "found, never because of its return.",
    "minimum_deals": 20,
    "benchmark": "the market level for the deal's year, i.e. the same forecast for every deal that year",
    "primary": "R2 against the benchmark above zero",
    "secondary": "Spearman correlation above zero with one-sided p below 0.05",
    "pass_rule": "primary AND secondary",
}


def market_level(year: int, years: pd.DataFrame | None = None) -> float:
    a = years if years is not None else pd.read_csv(HIST / "ipo_year_averages.csv")
    past = a[a["year"] < year]
    long_run = float((past["n"] * past["mean_return_pct"]).sum() / past["n"].sum())
    return (float(past.sort_values("year")["mean_return_pct"].iloc[-1]) + long_run) / 200.0


def multipliers() -> dict:
    a = pd.read_csv(HIST / "ipo_year_averages.csv")
    e = pd.read_csv(HIST / "first_day_return_by_range_position.csv").set_index("era").loc[list(ERAS_USED)]
    w, r = [], []
    for era, row in e.iterrows():
        s, t = map(int, era.split("-"))
        q = a[a["year"].between(s, t)]
        w.append(q["n"].sum())
        r.append(row[list(POS)].to_numpy(float) / ((q["n"] * q["mean_return_pct"]).sum() / q["n"].sum()))
    return {p: float(v) for p, v in zip(POS, np.average(r, axis=0, weights=w))}


def position(price: float, lo: float, hi: float) -> str:
    return "above" if price > hi + 1e-9 else "below" if price < lo - 1e-9 else "within"


def our_deals() -> pd.DataFrame:
    """The 28 training and 20 holdout deals with their ranges."""
    raw = pd.read_csv(REPO_ROOT / "data" / "raw" / "deal_characteristics.csv").set_index("ticker")
    dates = pd.read_csv(REPO_ROOT / "data" / "raw" / "ipo_list.csv").set_index("ticker")["ipo_date"]
    tr = m.load_dataset()
    a = pd.DataFrame({"ticker": tr["ticker"], "date": [dates[t] for t in tr["ticker"]], "price": tr["offer_price"],
                      "lo": [raw.at[t, "filing_range_low"] for t in tr["ticker"]],
                      "hi": [raw.at[t, "filing_range_high"] for t in tr["ticker"]], "ret": tr["day1_return"], "set": "train"})
    h = pd.read_csv(REPO_ROOT / "data" / "holdout" / "holdout_primary_20.csv")
    b = pd.DataFrame({"ticker": h["ticker"], "date": h["ipo_date"], "price": h["offer_price"], "lo": h["filing_range_low"],
                      "hi": h["filing_range_high"], "ret": h["day1_close"] / h["offer_price"] - 1, "set": "holdout"})
    d = pd.concat([a, b], ignore_index=True)
    return add_inputs(d)


def add_inputs(d: pd.DataFrame) -> pd.DataFrame:
    d = d.copy()
    d["year"] = pd.to_datetime(d["date"]).dt.year
    d["rev"] = d["price"] / ((d["lo"] + d["hi"]) / 2) - 1
    d["pos"] = [position(*t) for t in zip(d["price"], d["lo"], d["hi"])]
    yrs = pd.read_csv(HIST / "ipo_year_averages.csv")
    d["market"] = [market_level(y, yrs) for y in d["year"]]
    return d


def predict(spec: dict, rev, pos, market):
    ln, mult = spec["line"], spec["multipliers"]
    rev = np.clip(np.asarray(rev, float), *ln["revision_limits"])
    rule = np.asarray(market, float) * np.array([mult[p] for p in np.atleast_1d(pos)])
    return (rule + ln["intercept"] + ln["slope"] * rev) / 2


def _fit_line(d: pd.DataFrame) -> dict:
    s, i = np.polyfit(d["rev"], d["ret"], 1)
    return {"slope": float(s), "intercept": float(i), "revision_limits": [float(d["rev"].min()), float(d["rev"].max())]}


def out_of_fold(d: pd.DataFrame, mult: dict) -> np.ndarray:
    out = []
    for i in d.index:
        spec = {"line": _fit_line(d.drop(index=i)), "multipliers": mult}
        out.append(float(predict(spec, d.at[i, "rev"], d.at[i, "pos"], d.at[i, "market"])[0]))
    return np.array(out)


def freeze(force: bool = False) -> dict:
    if SPEC.exists() and not force:
        raise SystemExit(f"{SPEC.name} already exists; a new version needs a new spec file")
    d, mult = our_deals(), multipliers()
    err = d["ret"].to_numpy() - out_of_fold(d, mult)
    spec = {
        "version": 2, "name": "all-years forecast", "frozen_at_utc": utc_now(),
        "formula": "(market level x position multiplier + intercept + slope x price revision) / 2",
        "multipliers": mult, "multiplier_eras": list(ERAS_USED), "line": _fit_line(d),
        "fitted_on": {"n": int(len(d)), "tickers": d["ticker"].tolist(),
                      "sha256": sha256(canonical([[t, round(r, 8), round(v, 8)] for t, r, v in
                                                  zip(d["ticker"], d["ret"], d["rev"])]))},
        "interval": {"alpha": ALPHA, "half_width": conformal_half_width(np.abs(err), ALPHA),
                     "errors": [round(float(e), 6) for e in err]},
        "success_criteria": CRITERIA,
    }
    spec["spec_sha256"] = sha256(canonical(spec))
    SPEC.write_text(json.dumps(spec, indent=2) + "\n")
    return spec


def load_spec() -> dict:
    spec = json.loads(SPEC.read_text())
    if sha256(canonical({k: v for k, v in spec.items() if k != "spec_sha256"})) != spec["spec_sha256"]:
        raise RuntimeError("the v2 spec was edited after it was frozen")
    return spec


def metrics(y, p, bench, seed: int = 20261223) -> dict:
    y, p, bench = (np.asarray(v, float) for v in (y, p, bench))
    r2 = lambda i: float(1 - np.sum((y[i] - p[i]) ** 2) / np.sum((y[i] - bench[i]) ** 2))  # noqa: E731
    rng = np.random.default_rng(seed)
    boot = [r2(rng.integers(0, len(y), len(y))) for _ in range(2000)]
    s = stats.spearmanr(y, p, alternative="greater")
    return {"n": int(len(y)), "r2": r2(np.arange(len(y))), "r2_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
            "spearman": float(s.statistic), "p_one_sided": float(s.pvalue),
            "mae": float(np.mean(np.abs(y - p))), "mae_benchmark": float(np.mean(np.abs(y - bench)))}


def score_fresh(csv) -> dict:
    """Score the frozen v2 on new deals. The file gives price versus midpoint
    and range position directly, as the sources publish them."""
    spec, d = load_spec(), pd.read_csv(csv)
    d = d[d["close"].notna() & d["price"].notna()].reset_index(drop=True)
    d["ret"] = d["close"] / d["price"] - 1
    yrs = pd.read_csv(HIST / "ipo_year_averages.csv")
    d["rev"], d["pos"] = d["vs_midpoint"], d["position"]
    d["market"] = [market_level(y, yrs) for y in pd.to_datetime(d["date"]).dt.year]
    seen = set(spec["fitted_on"]["tickers"]) & set(d["ticker"])
    if seen:
        raise SystemExit(f"these deals were used to fit v2: {sorted(seen)}")
    p = predict(spec, d["rev"], d["pos"], d["market"])
    r = metrics(d["ret"], p, d["market"])
    hw = spec["interval"]["half_width"]
    ok1, ok2 = r["r2"] > 0, r["spearman"] > 0 and r["p_one_sided"] < 0.05
    enough = len(d) >= CRITERIA["minimum_deals"]
    r.update({
        "scored_at_utc": utc_now(), "spec_sha256": spec["spec_sha256"],
        "verdict": "TOO FEW DEALS" if not enough else "PASS" if ok1 and ok2 else "FAIL",
        "interval_coverage": float(np.mean(np.abs(d["ret"] - p) <= hw)),
        "mean_return_by_position": {k: [int(len(g)), round(float(g["ret"].mean()), 4)] for k, g in d.groupby("pos")},
        "bias": float(np.mean(d["ret"] - p)),
        "per_deal": [{"ticker": t, "date": dt, "position": q, "revision": round(float(v), 4), "predicted": round(float(a), 4),
                      "actual": round(float(b), 4)} for t, dt, q, v, a, b in
                     zip(d["ticker"], d["date"], d["pos"], d["rev"], p, d["ret"])]})
    return r


def history_check() -> dict:
    """Does the position effect hold in every era, and does the rule forecast
    each era it was not told about? (Multipliers re-estimated without it.)"""
    e = pd.read_csv(HIST / "first_day_return_by_range_position.csv").set_index("era")
    a = pd.read_csv(HIST / "ipo_year_averages.csv")
    mu, n = {}, {}
    for era in e.index:
        s, t = map(int, era.split("-"))
        q = a[a["year"].between(s, t)]
        mu[era], n[era] = float((q["n"] * q["mean_return_pct"]).sum() / q["n"].sum()), int(q["n"].sum())
    rows = []
    for era in e.index:
        oth = [x for x in e.index if x != era]
        k = np.average([e.loc[x, list(POS)].to_numpy(float) / mu[x] for x in oth], axis=0, weights=[n[x] for x in oth])
        rows.append({"era": era, "deals": n[era], "actual": [float(v) for v in e.loc[era, list(POS)]],
                     "forecast": [round(float(v) * mu[era], 1) for v in k]})
    return {"eras": rows, "above_beats_within_beats_below": bool(all(r["actual"][2] > r["actual"][1] > r["actual"][0] for r in rows)),
            "note": "Era forecasts use that era's own average, so they test the split by position, not the timing of hot markets."}


