"""Two locked tests on deals that had not happened yet on 25 December 2026.

  US      the gated network against version 3.2, on the same first 40 deals as
          forward_test.py. The network replaces 3.2 only if it wins beyond chance.
  India   the subscription model on the first 40 main-board listings.

Nothing is scored until 40 are in. Every deal that qualifies must be added.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import india, network
from .allyears import HIST, market_level
from .config import REPO_ROOT
from .forward_test import load_frozen as load_v32
from .online import FRESH, all_deals, forecast

LOCK = REPO_ROOT / "configs" / "frozen_test_second_models.json"


def file_sha(p) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _sha(s: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in s.items() if k != "sha256"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_lock() -> dict:
    s = json.loads(LOCK.read_text())
    if _sha(s) != s["sha256"]:
        raise RuntimeError("the frozen second test was edited after it was written")
    if file_sha(network.WEIGHTS) != s["network_sha256"] or file_sha(india.BASE) != s["india_base_sha256"]:
        raise RuntimeError("the network or the India base changed after the test was locked")
    return s


def _share(a: np.ndarray, b: np.ndarray, seed: int = 20261225) -> dict:
    """Share of b's squared error that a removes, with a 95% bootstrap interval."""
    i = np.random.default_rng(seed).integers(0, len(a), (4000, len(a)))
    lo, hi = np.percentile(1 - a[i].sum(1) / b[i].sum(1), [2.5, 97.5])
    return {"error_removed": float(1 - a.sum() / b.sum()), "ci95": [float(lo), float(hi)]}


def network_forecasts(d: pd.DataFrame) -> np.ndarray:
    w, past, out = network.load(), all_deals(), []
    for r in d.itertuples():
        opt = lambda k: None if pd.isna(getattr(r, k, np.nan)) else float(getattr(r, k))  # noqa: E731
        x = network.inputs(r.price, r.lo, r.hi, opt("shares"), opt("vc"), network.heat(past, r.date), w["fill"])
        out.append(network.predict(w, x)["forecast"])
    return np.array(out)


def run_us(csv=FRESH) -> dict:
    s, d = load_lock(), pd.read_csv(csv)
    d = d[d["date"] >= s["first_day"]].dropna(subset=["price", "close"]).sort_values(["date", "ticker"]).head(s["deals_needed"])
    if len(d) < s["deals_needed"]:
        return {"verdict": "WAITING", "n": int(len(d)), "needed": s["deals_needed"]}
    yrs, v3 = pd.read_csv(HIST / "ipo_year_averages.csv"), load_v32()["state"]
    y = (d["close"] / d["price"] - 1).to_numpy()
    old = np.array([forecast(v3, a, b, market_level(int(t[:4]), yrs))["forecast"] for a, b, t in zip(d["vs_midpoint"], d["position"], d["date"])])
    new = network_forecasts(d)
    r = _share((y - new) ** 2, (y - old) ** 2)
    return {"verdict": "USE THE NETWORK" if r["ci95"][0] > 0 else "KEEP 3.2", "n": len(d), "needed": s["deals_needed"], **r,
            "average_miss": {"network": float(np.mean(np.abs(y - new))), "3.2": float(np.mean(np.abs(y - old)))}}


def run_india() -> dict:
    s = load_lock()
    _, rows = india.state()
    d = pd.DataFrame([r for r in rows if r["date"] >= s["first_day"]][:s["deals_needed"]])
    if len(d) < s["deals_needed"]:
        return {"verdict": "WAITING", "n": int(len(d)), "needed": s["deals_needed"]}
    y, f = d["actual"].to_numpy(), d["subscription"].to_numpy()
    r, rank = _share((y - f) ** 2, (y - s["india_benchmark"]) ** 2), spearmanr(y, f, alternative="greater")
    out = {"verdict": "PASS" if r["error_removed"] > 0 and rank.pvalue < 0.05 else "FAIL", "n": len(d), "needed": s["deals_needed"], **r,
           "rank": float(rank.statistic), "average_miss": float(np.mean(np.abs(y - f)))}
    g = d.dropna(subset=["grey"])
    return out | ({"grey_market_average_miss": float((g["actual"] - g["grey"]).abs().mean()), "grey_n": len(g)} if len(g) else {})


def freeze(written_at: str, first_day: str = "2026-12-28") -> None:
    if LOCK.exists():
        raise SystemExit("already frozen")
    s, _ = india.state()
    b = {"written_at_utc": written_at, "first_day": first_day, "deals_needed": 40, "network_sha256": file_sha(network.WEIGHTS), "india_base_sha256": file_sha(india.BASE),
         "india_benchmark": round(india.heat(s["months"], india.month(first_day))[1], 6),
         "india_settings": {"half_life_years": india.HALF_LIFE, "penalty": india.PENALTY, "gain_cap": india.CAP, "inputs": list(india.NAMES)},
         "us_rule": "The network replaces 3.2 only if it removes squared error against 3.2 with a 95% interval all above zero, on the first 40 deals of forward_test.py",
         "india_rule": "PASS if the subscription model removes squared error against the average gain of the last year, and its rank correlation is above zero with one-sided p below 0.05, on the first 40 NSE or BSE main-board listings from first_day, every one added. It keeps learning as listings arrive; each forecast uses only earlier ones",
         "scored": "once, when the 40th is in"}
    LOCK.write_text(json.dumps({**b, "sha256": _sha(b)}, indent=1) + "\n")
