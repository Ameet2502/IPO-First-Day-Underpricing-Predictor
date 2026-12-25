"""Version 3: a forecast that re-weights itself after every deal.

Why not reinforcement learning: RL needs actions that change what happens
next and very many tries. A forecast does not move the first-day close, and
the US prices roughly 100 IPOs a year. What fits is online learning with
expert advice: several simple forecasters, and weights that move toward
whoever has been right.

Forecasters, each refitted using only deals that traded EARLIER:
  market    recent and long-run average first-day return, same for all deals
  history   market x below/within/above multiplier from Ritter 1980-2019
  line      straight line of return on price revision
  curve     Gaussian Process on price revision (it can bend)

The live forecast is their plain average. Learned weights run beside it in
shadow: exponentially weighted averaging with a fixed-share step (Herbster and
Warmuth, 1998), so a forecaster that fell behind can recover. They have not
clearly beaten the plain average, so they are not used. Neither setting was tuned.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .allyears import HIST, load_spec, market_level, metrics, our_deals
from .config import REPO_ROOT
from .registry import conformal_half_width

EXPERTS = ("market", "history", "line", "curve")
RATE = 2.0          # weight on squared error (returns as fractions, error capped at 1.0)
SHARE = 0.02        # share of weight spread back evenly after each deal
BURN_IN = 12        # deals needed before the first scored forecast
RANGE_FLOOR = 0.20  # misses grow with the forecast; about the long-run average first-day return, not tuned
RANGE_BURN_IN = 20  # scored forecasts needed before the first range
FRESH = REPO_ROOT / "data" / "fresh" / "ipos_2026_jun_nov.csv"      # new deals are added here
GAP = REPO_ROOT / "data" / "fresh" / "ipos_2025_aug_2026_jun.csv"      # v3 was tested on these first (gap_test.py)


def all_deals() -> pd.DataFrame:
    a = our_deals()[["ticker", "date", "ret", "rev", "pos", "market", "set"]]
    yrs = pd.read_csv(HIST / "ipo_year_averages.csv")
    f = pd.concat([pd.read_csv(p).dropna(subset=["price", "close"]).assign(set=n) for p, n in ((GAP, "gap"), (FRESH, "fresh"))], ignore_index=True)
    b = pd.DataFrame({"ticker": f["ticker"], "date": f["date"], "ret": f["close"] / f["price"] - 1, "rev": f["vs_midpoint"],
                      "pos": f["position"], "market": [market_level(int(d[:4]), yrs) for d in f["date"]], "set": f["set"]})
    return pd.concat([a, b], ignore_index=True).sort_values(["date", "ticker"]).reset_index(drop=True)


def fit_curve(rev, ret):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(0.1, (0.03, 1.0), nu=2.5) + WhiteKernel(0.3, (1e-3, 1e1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GaussianProcessRegressor(k, normalize_y=True, n_restarts_optimizer=2, random_state=42).fit(
            np.asarray(rev, float)[:, None], np.asarray(ret, float))


def expert_forecasts(past: pd.DataFrame, d, mult: dict) -> np.ndarray:
    s, i = np.polyfit(past["rev"], past["ret"], 1)
    line = i + s * np.clip(d["rev"], past["rev"].min(), past["rev"].max())
    curve = float(fit_curve(past["rev"], past["ret"]).predict([[d["rev"]]])[0])
    return np.array([d["market"], d["market"] * mult[d["pos"]], line, curve])


def update(w: np.ndarray, f: np.ndarray, actual: float) -> np.ndarray:
    loss = np.minimum((f - actual) ** 2, 1.0)
    w = w * np.exp(-RATE * loss)
    w = w / w.sum()
    return (1 - SHARE) * w + SHARE / len(w)


def spread(f):
    """How wide to draw the range, up to one shared multiplier. A deal forecast to
    jump 60% has far bigger misses than one forecast to stay flat."""
    return np.maximum(f, 0) + RANGE_FLOOR


def range_multiplier(actual, forecasts, alpha: float = 0.10) -> float:
    f = np.asarray(forecasts, float)
    return conformal_half_width(np.abs(np.asarray(actual, float) - f) / spread(f), alpha)


def range_check(forecasts: list[dict]) -> dict:
    """Would each day's 90% range have held, using only misses from earlier days?
    `old` is the v3.1 range, one fixed width for every deal."""
    b = pd.DataFrame(forecasts)
    y, f, day = b["actual"].to_numpy(), b["equal"].to_numpy(), b["date"].to_numpy()
    rows = []
    for i in range(len(b)):
        k = day < day[i]
        if k.sum() < RANGE_BURN_IN:
            continue
        for name, h in (("new", range_multiplier(y[k], f[k]) * spread(f[i])), ("old", conformal_half_width(np.abs(y[k] - f[k]), 0.10))):
            lo, hi = max(f[i] - h, -1.0), f[i] + h
            rows.append({"i": i, "which": name, "group": "under 12%" if f[i] < 0.12 else "12% to 30%" if f[i] < 0.30 else "over 30%",
                         "held": bool(lo <= y[i] <= hi), "width": hi - lo,
                         "score": hi - lo + 20 * max(lo - y[i], 0) + 20 * max(y[i] - hi, 0)})      # interval score at 90%; lower is better
    r = pd.DataFrame(rows)
    brief = lambda q: {"n": int(len(q)), "held": int(q["held"].sum()), "width": float(q["width"].mean()), "score": float(q["score"].mean())}  # noqa: E731
    a, c = (r[r["which"] == n].set_index("i")["score"] for n in ("new", "old"))
    gap, rng = (a - c).to_numpy(), np.random.default_rng(20261224)
    boot = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(4000)]
    return {n: {**brief(q), "held_by_deal": q["held"].tolist(), "groups": {g: brief(q[q["group"] == g]) for g in ("under 12%", "12% to 30%", "over 30%")}}
            for n, q in r.groupby("which")} | {"score_change_ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])]}


def backtest() -> dict:
    d, mult = all_deals(), load_spec()["multipliers"]
    w, rows, weights = np.full(4, 0.25), [], []
    for day, g in d.groupby("date", sort=True):
        past = d[d["date"] < day]
        if len(past) < BURN_IN:
            continue
        fs = [expert_forecasts(past, r, mult) for _, r in g.iterrows()]
        for (_, r), f in zip(g.iterrows(), fs):          # same-day deals share one set of weights
            rows.append({"ticker": r["ticker"], "date": day, "set": r["set"], "actual": r["ret"], "market_level": r["market"],
                         **dict(zip(EXPERTS, f)), "equal": float(f.mean()), "learned": float(w @ f)})
        for (_, r), f in zip(g.iterrows(), fs):
            w = update(w, f, r["ret"])
        weights.append({"date": day, **{k: round(float(v), 4) for k, v in zip(EXPERTS, w)}})
    b = pd.DataFrame(rows)
    score = {}
    for name, q in (("all", b), ("fresh_2026", b[b["set"] == "fresh"])):
        score[name] = {k: metrics(q["actual"], q[k], q["market_level"]) for k in (*EXPERTS[1:], "equal", "learned")}
    err = (b["actual"] - b["learned"]).to_numpy()
    return {"n_deals": int(len(d)), "n_scored": int(len(b)), "settings": {"rate": RATE, "share": SHARE, "burn_in": BURN_IN},
            "score": score, "weights_now": dict(zip(EXPERTS, [float(v) for v in w])), "weights_path": weights,
            "errors": [round(float(e), 5) for e in err], "forecasts": rows}


# ------------------------------------------------------------------ live use

def current_state(d: pd.DataFrame | None = None) -> dict:
    """Everything needed to forecast a new deal, refitted on every deal so far."""
    d = all_deals() if d is None else d
    s, i = np.polyfit(d["rev"], d["ret"], 1)
    gp = fit_curve(d["rev"], d["ret"])
    k = gp.kernel_
    return {"n": int(len(d)), "last_deal": str(d["date"].max()), "multipliers": load_spec()["multipliers"],
            "line": {"slope": float(s), "intercept": float(i), "lo": float(d["rev"].min()), "hi": float(d["rev"].max())},
            "curve": {"c": float(k.k1.k1.constant_value), "ls": float(k.k1.k2.length_scale), "x": gp.X_train_[:, 0].tolist(),
                      "alpha": np.ravel(gp.alpha_).tolist(), "mean": float(np.ravel(gp._y_train_mean)[0]),
                      "std": float(np.ravel(gp._y_train_std)[0])}}


def forecast(state: dict, rev: float, pos: str, market: float) -> dict:
    ln, cv = state["line"], state["curve"]
    r = np.sqrt(5) * np.abs(np.array(cv["x"]) - rev) / cv["ls"]
    curve = float(np.sum(cv["c"] * (1 + r + r * r / 3) * np.exp(-r) * np.array(cv["alpha"])) * cv["std"] + cv["mean"])
    f = {"market": market, "history": market * state["multipliers"][pos],
         "line": ln["intercept"] + ln["slope"] * float(np.clip(rev, ln["lo"], ln["hi"])), "curve": curve}
    return {**f, "forecast": float(np.mean(list(f.values())))}


def add_deal(ticker: str, company: str, date: str, price: float, lo: float, hi: float, close: float,
             path=FRESH, close_b: float | None = None, shares: float | None = None, vc: int | None = None) -> dict:
    """Record a finished deal. The next forecast, and the page, learn from it."""
    from datetime import date as Date
    Date.fromisoformat(date)
    nums = dict(price=price, lo=lo, hi=hi, close=close)
    if not all(isinstance(v, (int, float)) and np.isfinite(v) and v > 0 for v in nums.values()) or lo > hi:
        raise ValueError(f"prices must be positive and the range low no higher than the high: {nums}")
    if close_b is not None and not (np.isfinite(close_b) and abs(close_b / close - 1) <= 0.01):
        raise ValueError(f"the two sources disagree on the close: {close} and {close_b}. Check which is the first trading day")
    if Date.fromisoformat(date) > Date.today():
        raise ValueError(f"{date} is in the future")
    if shares is not None and not (np.isfinite(shares) and 1e8 <= price * shares <= 1e12):
        raise ValueError("shares offered should be a full count, such as 15000000, and the deal should raise $100M or more")
    if ticker.upper() in set(all_deals()["ticker"]) | set(pd.read_csv(path)["ticker"]):
        raise ValueError(f"{ticker} is already recorded")
    from .allyears import position
    row = {"ticker": ticker.upper(), "company": company, "date": date, "price": price, "vs_midpoint": round(price / ((lo + hi) / 2) - 1, 4),
           "position": position(price, lo, hi), "close": close, "position_source_words": f"range ${lo:g} to ${hi:g}",
           "lo": lo, "hi": hi, "shares": shares, "vc": vc}
    pd.concat([pd.read_csv(path), pd.DataFrame([row])]).to_csv(path, index=False)
    return row


def stress() -> dict:
    """The v1 stress questions, asked of v3. After the fact, on known deals."""
    d, mult = all_deals(), load_spec()["multipliers"]
    old, new = d[d["set"] != "fresh"], d[d["set"] == "fresh"]

    def r2_on(train, test):
        st = current_state(train)
        p = np.array([forecast(st, r["rev"], r["pos"], r["market"])["forecast"] for _, r in test.iterrows()])
        y, b = test["ret"].to_numpy(), test["market"].to_numpy()
        return float(1 - np.sum((y - p) ** 2) / np.sum((y - b) ** 2))

    one = {t: r2_on(old[old["ticker"] != t], new) for t in old["ticker"]}
    without = {t: r2_on(old, new[new["ticker"] != t]) for t in new["ticker"]}
    yrs = {}
    d = d.assign(era=d["date"].str[:4].replace({"2019": "2019-20", "2020": "2019-20", "2022": "2022-23", "2023": "2022-23"}))
    for y, g in d.groupby("era"):
        yrs[y] = {"n": int(len(g)), "r2": r2_on(d[d["era"] != y], g)}
    st = current_state()
    grid = np.round(np.arange(0.0, 0.401, 0.01), 2)
    up = [forecast(st, float(r), "above" if r > 0.08 else "within", 0.20)["forecast"] for r in grid]
    return {"base_r2": r2_on(old, new), "worst_training_deal_removed": min(one.items(), key=lambda t: t[1]),
            "best_and_worst_test_deal_removed": [min(without.items(), key=lambda t: t[1]), max(without.items(), key=lambda t: t[1])],
            "hold_out_each_period": yrs, "largest_fall_as_demand_rises": float(np.max(np.maximum.accumulate(up) - up)),
            "forecast_in_cold_and_hot_market": [forecast(st, 0.1, "above", m)["forecast"] for m in (0.05, 0.40)]}


def nine_questions(refits: int = 200, seed: int = 0) -> list[dict]:
    """The nine v1 stress tests (stress.py) with the same pass rules, asked of v3."""
    from sklearn.metrics import roc_auc_score
    rng, st, s = np.random.default_rng(seed), current_state(), stress()
    d, mult = all_deals(), load_spec()["multipliers"]
    old, new = d[d["set"] != "fresh"], d[d["set"] == "fresh"]
    b = pd.DataFrame(backtest()["forecasts"])
    y, bench = b["actual"].to_numpy(), b["market_level"].to_numpy()

    def r2(p, q=slice(None)):
        return float(1 - np.sum((y[q] - p[q]) ** 2) / np.sum((y[q] - bench[q]) ** 2))

    def on_2026(train):
        t = current_state(train)
        p = np.array([forecast(t, r["rev"], r["pos"], r["market"])["forecast"] for _, r in new.iterrows()])
        yn, bn = new["ret"].to_numpy(), new["market"].to_numpy()
        return float(1 - np.sum((yn - p) ** 2) / np.sum((yn - bn) ** 2))

    eq, line = b["equal"].to_numpy(), b["line"].to_numpy()
    gap = [r2(eq, i) - r2(line, i) for i in rng.integers(0, len(y), (4000, len(y)))]
    lo, hi = np.percentile(gap, [2.5, 97.5])
    boot = np.array([on_2026(old.iloc[rng.integers(0, len(old), len(old))]) for _ in range(refits)])
    noisy = np.array([on_2026(old.assign(ret=old["ret"] + rng.normal(0, 0.02, len(old)))) for _ in range(refits)])
    keep = (b["ticker"] != "FIG").to_numpy()
    prob, base = [], []
    for i in range(20, len(y)):
        z = (y[:i] - eq[:i]) / spread(eq[:i])
        prob.append(np.mean(eq[i] + z * spread(eq[i]) < 0))
        base.append(np.mean(y[:i] < 0))
    broke = (y[20:] < 0).astype(float)
    bs, bb = float(np.mean((np.array(prob) - broke) ** 2)), float(np.mean((np.array(base) - broke) ** 2))
    cold, hot = s["forecast_in_cold_and_hot_market"]
    fall, one, worst = s["largest_fall_as_demand_rises"], s["worst_training_deal_removed"], min(v["r2"] for v in s["hold_out_each_period"].values())
    return [
        {"name": "Market shock", "passed": False, "result": f"still no VIX input, but a hot IPO market moves it from {cold:+.0%} to {hot:+.0%}"},
        {"name": "Response to demand", "passed": bool(fall <= 0), "result": f"slips by at most {fall * 100:.0f} points as demand rises, instead of 62"},
        {"name": "Against a one-line rule", "passed": bool(lo > 0), "result": f"R2 {r2(eq):+.2f} vs {r2(line):+.2f} for the line; 95% interval of the gap {lo:+.2f} to {hi:+.2f}"},
        {"name": "Remove one training deal", "passed": bool(one[1] > 0), "result": f"2026 R2 stays above zero for all {len(old)}; worst {one[1]:+.2f}"},
        {"name": "Refit on resampled deals", "passed": bool(np.mean(boot > 0) >= 0.9), "result": f"2026 R2 above zero in {np.mean(boot > 0):.0%} of {refits} refits; median {np.median(boot):+.2f}"},
        {"name": "Errors in closing prices", "passed": bool(np.percentile(noisy, 5) > 0), "result": f"2-point errors: 2026 R2 {np.percentile(noisy, 5):+.2f} in the worst 5% of runs"},
        {"name": "Unseen market regime", "passed": bool(worst > 0), "result": f"each period held out in turn; worst R2 {worst:+.2f}"},
        {"name": "Without the biggest outlier", "passed": bool(r2(eq, keep) > 0), "result": f"R2 {r2(eq, keep):+.2f} without Figma, {r2(eq):+.2f} with it"},
        {"name": "Below-offer closes", "passed": bool(bs < bb), "result": f"Brier {bs:.3f} vs {bb:.3f}; AUC {roc_auc_score(broke, prob):.2f} on {int(broke.sum())} breaks"}]
