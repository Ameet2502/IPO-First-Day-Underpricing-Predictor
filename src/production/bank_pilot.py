"""Does a bank's own order book make the forecast better? Run by the bank, on its own computer.

    python -m src.production pilot --deals my_deals.csv

The file needs ticker, date, price, lo, hi, close, plus one or more numeric
columns the desk knew BEFORE trading: how many times covered, the share of
long-only orders, and so on. Nothing is sent anywhere.

Each deal is forecast twice using only earlier deals: once by the public model,
once with a small correction learned from the book columns. The correction is
worth using only if it wins by more than chance. The settings below were fixed
before any bank data was seen.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .allyears import HIST, load_spec, market_level, position
from .online import BURN_IN, all_deals, current_state, forecast, spread

BASE = ["ticker", "date", "price", "lo", "hi", "close"]
LEARN_FROM = 30       # bank deals needed before the first corrected forecast
NEEDED = 40           # corrected forecasts needed for a verdict
PENALTY = 10.0        # ridge penalty on standardised columns
CAP = 3.0             # columns and scaled misses are capped here, so one Figma cannot set the weights


def read(path) -> tuple[pd.DataFrame, list[str]]:
    d = pd.read_csv(path)
    if missing := [c for c in BASE if c not in d]:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    book = [c for c in d.columns if c not in BASE and c != "company"]
    if not book:
        raise ValueError("add at least one order-book column, such as times_covered")
    num = d[["price", "lo", "hi", "close", *book]].apply(pd.to_numeric, errors="coerce")
    bad = ~np.isfinite(num).all(axis=1) | (num[["price", "lo", "hi", "close"]] <= 0).any(axis=1) | (num["lo"] > num["hi"])
    if bad.any():
        raise ValueError(f"fix or remove these rows, a number is missing or impossible: {', '.join(d.loc[bad, 'ticker'].astype(str).head(10))}")
    if d["ticker"].duplicated().any():
        raise ValueError(f"listed twice: {', '.join(d.loc[d['ticker'].duplicated(), 'ticker'].astype(str).head(10))}")
    d[num.columns] = num
    d["date"] = pd.to_datetime(d["date"], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
    return d.sort_values(["date", "ticker"]).reset_index(drop=True), book


def public_forecasts(d: pd.DataFrame) -> np.ndarray:
    """The public model as it would have stood that morning."""
    pub, yrs, states, out = all_deals(), pd.read_csv(HIST / "ipo_year_averages.csv"), {}, []
    load_spec()
    for r in d.itertuples():
        n = int((pub["date"] < r.date).sum())
        if n < BURN_IN:
            raise ValueError(f"{r.ticker} ({r.date}) is too early: the public model has under {BURN_IN} deals before that day")
        if n not in states:
            states[n] = current_state(pub.iloc[:n])
        out.append(forecast(states[n], r.price / ((r.lo + r.hi) / 2) - 1, position(r.price, r.lo, r.hi), market_level(int(r.date[:4]), yrs))["forecast"])
    return np.array(out)


def correction(x: np.ndarray, miss: np.ndarray, new: np.ndarray) -> np.ndarray:
    mu, sd = x.mean(0), x.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    z, q = np.clip((x - mu) / sd, -CAP, CAP), np.clip((new - mu) / sd, -CAP, CAP)
    t = np.clip(miss, -CAP, CAP)
    w = np.linalg.solve(z.T @ z + PENALTY * np.eye(z.shape[1]), z.T @ (t - t.mean()))
    return t.mean() + q @ w


def walk(d: pd.DataFrame, book: list[str]) -> tuple:
    """Every forecast uses only deals that traded on earlier days."""
    y, p, x, day = (d["close"] / d["price"] - 1).to_numpy(), public_forecasts(d), d[book].to_numpy(float), d["date"].to_numpy()
    miss, with_book, no_book = (y - p) / spread(p), np.full(len(d), np.nan), np.full(len(d), np.nan)
    for i in range(len(d)):
        k = day < day[i]
        if k.sum() >= LEARN_FROM:
            with_book[i] = p[i] + spread(p[i]) * correction(x[k], miss[k], x[i:i + 1])[0]
            no_book[i] = p[i] + spread(p[i]) * np.clip(miss[k], -CAP, CAP).mean()      # same bias fix, so only the book is on trial
    return y, p, with_book, no_book


def run(path, seed: int = 20261224) -> dict:
    d, book = read(path)
    y, p, with_book, no_book = walk(d, book)
    s = ~np.isnan(with_book)
    n = int(s.sum())
    out = {"file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "deals": int(len(d)), "book_columns": book, "scored": n,
           "settings": {"learn_from": LEARN_FROM, "needed": NEEDED, "penalty": PENALTY, "cap": CAP}}
    if n < NEEDED:
        return {**out, "verdict": "TOO FEW DEALS", "note": f"needs {NEEDED} deals to score after the first {LEARN_FROM}"}
    a, b = (y[s] - no_book[s]) ** 2, (y[s] - with_book[s]) ** 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (4000, n))
    lo, hi = np.percentile(1 - b[idx].sum(1) / a[idx].sum(1), [2.5, 97.5])
    miss_pts = lambda f: round(float(np.mean(np.abs(y[s] - f[s]))) * 100, 1)  # noqa: E731
    return {**out, "verdict": "THE BOOK HELPS" if lo > 0 else "NOT PROVEN", "error_removed_by_the_book": round(float(1 - b.sum() / a.sum()), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)], "average_miss_points": {"public model": miss_pts(p), "with the book": miss_pts(with_book)},
            "next": "Have someone who did not build this check it, then lock the correction and test it once on new deals before relying on it."}
