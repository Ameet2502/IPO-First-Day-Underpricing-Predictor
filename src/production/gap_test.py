"""Score v3 on the deals it had never seen: August 2025 to June 2026.

The model state and the pass rule were frozen and committed in
configs/frozen_test_v3_gap.json before any of these deals was collected.
Writes reports/production/gap_test_v3.json.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .allyears import HIST, load_spec, market_level, metrics, our_deals
from .config import REPO_ROOT, get_paths
from .online import current_state, forecast

FROZEN = REPO_ROOT / "configs" / "frozen_test_v3_gap.json"
GAP = REPO_ROOT / "data" / "fresh" / "ipos_2025_aug_2026_jun.csv"
# Price against the middle of the LAST range, and position, for deals whose range moved before pricing.
LAST_RANGE = {"FIGR": (20, 22), "GEMI": (24, 26), "NTSK": (17, 19), "AGBK": (12, 13), "GMRS": (15, 15), "CBRS": (150, 160), "FRVO": (25, 26)}


def load_frozen() -> dict:
    s = json.loads(FROZEN.read_text())
    body = json.dumps({k: v for k, v in s.items() if k != "sha256"}, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256(body.encode()).hexdigest() != s["sha256"]:
        raise RuntimeError("the frozen gap test was edited after it was written")
    return s


def run() -> dict:
    s, d = load_frozen(), pd.read_csv(GAP)
    yrs = pd.read_csv(HIST / "ipo_year_averages.csv")
    y, mk = (d["close"] / d["price"] - 1).to_numpy(), np.array([market_level(int(t[:4]), yrs) for t in d["date"]])
    old = our_deals()

    def preds(state, rev, pos, key="forecast"):
        return np.array([forecast(state, r, q, m)[key] for r, q, m in zip(rev, pos, mk)])

    rev, pos = d["vs_midpoint"].to_numpy(), d["position"].to_numpy()
    p = preds(s["state"], rev, pos)
    main = metrics(y, p, mk)
    early = current_state(old.assign(date=old["date"]).sort_values(["date", "ticker"]).reset_index(drop=True))
    rev2, pos2 = rev.copy(), pos.copy()
    for t, (lo, hi) in LAST_RANGE.items():
        i = d.index[d["ticker"] == t][0]
        v = d.at[i, "price"]
        rev2[i], pos2[i] = v / ((lo + hi) / 2) - 1, "above" if v > hi else "below" if v < lo else "within"
    r2 = lambda k: float(1 - np.sum((y[k] - p[k]) ** 2) / np.sum((y[k] - mk[k]) ** 2))  # noqa: E731
    without = {t: r2(d["ticker"].to_numpy() != t) for t in d["ticker"]}
    ok = main["r2"] > 0 and main["spearman"] > 0 and main["p_one_sided"] < 0.05
    keep = ("n", "r2", "r2_ci95", "spearman", "p_one_sided", "mae", "mae_benchmark")
    brief = lambda q: {k: metrics(y, q, mk)[k] for k in keep}  # noqa: E731
    out = {"frozen_sha256": s["sha256"], "verdict": "TOO FEW DEALS" if len(d) < s["minimum_deals"] else "PASS" if ok else "FAIL", **main,
           "bias": float(np.mean(y - p)), "coverage": float(np.mean(np.abs(y - p) <= s["half"])), "mean_actual": float(y.mean()), "mean_market_level": float(mk.mean()),
           "by_position": {k: {"n": int(len(g)), "actual": float(g.mean()), "forecast": float(p[g.index].mean())} for k, g in pd.Series(y).groupby(pos)},
           "also": {"v3 trained only on deals before 15 Aug 2025": brief(preds(early, rev, pos)), "straight line alone": brief(preds(s["state"], rev, pos, "line")),
                    "history rule alone": brief(preds(s["state"], rev, pos, "history")), "curve alone": brief(preds(s["state"], rev, pos, "curve")),
                    "using each deal's last range instead of its first": brief(preds(s["state"], rev2, pos2))},
           "most_influential": [min(without.items(), key=lambda t: t[1]), max(without.items(), key=lambda t: t[1])],
           "per_deal": [{"ticker": t, "date": c, "position": q, "revision": float(v), "predicted": round(float(a), 4), "actual": round(float(b), 4)}
                        for t, c, q, v, a, b in zip(d["ticker"], d["date"], pos, rev, p, y)]}
    load_spec()
    (get_paths().reports_dir / "gap_test_v3.json").write_text(json.dumps(out, indent=1) + "\n")
    return out


if __name__ == "__main__":
    print(json.dumps({k: v for k, v in run().items() if k != "per_deal"}, indent=1))
