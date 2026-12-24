"""The next clean test: version 3.2, locked on 24 December 2026, on IPOs that had not happened yet.

Every qualifying IPO must be added, not just the ones that went well. The
locked model never refits here, whatever the live one has learned since.

    python -m src.production forward-test
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .allyears import HIST, market_level, metrics
from .config import REPO_ROOT
from .online import FRESH, forecast

FROZEN = REPO_ROOT / "configs" / "frozen_test_v32_forward.json"


def _sha(s: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in s.items() if k != "sha256"}, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_frozen() -> dict:
    s = json.loads(FROZEN.read_text())
    if _sha(s) != s["sha256"]:
        raise RuntimeError("the frozen forward test was edited after it was written")
    return s


def run(csv=FRESH) -> dict:
    s, d = load_frozen(), pd.read_csv(csv)
    d = d[d["date"] >= s["first_day"]].dropna(subset=["price", "close"]).sort_values(["date", "ticker"]).head(s["deals_needed"])
    if len(d) < s["deals_needed"]:                 # no peeking: results stay hidden until the sample is full
        return {"verdict": "WAITING", "n": int(len(d)), "needed": s["deals_needed"], "first_day": s["first_day"]}
    yrs = pd.read_csv(HIST / "ipo_year_averages.csv")
    y, mk = (d["close"] / d["price"] - 1).to_numpy(), np.array([market_level(int(t[:4]), yrs) for t in d["date"]])
    p = np.array([forecast(s["state"], r, q, m)["forecast"] for r, q, m in zip(d["vs_midpoint"], d["position"], mk)])
    held = np.abs(y - p) <= s["range"]["k"] * (np.maximum(p, 0) + s["range"]["floor"])
    m = metrics(y, p, mk)
    ok = m["r2"] > 0 and m["spearman"] > 0 and m["p_one_sided"] < 0.05 and held.mean() >= s["range_must_hold"]
    return {"verdict": "PASS" if ok else "FAIL", "edge_beyond_chance": bool(m["r2_ci95"][0] > 0), "needed": s["deals_needed"],
            "first_day": s["first_day"], "last_day": str(d["date"].max()), "range_held": float(held.mean()), **m}


def freeze(artifact: dict, written_at: str, first_day: str) -> None:
    if FROZEN.exists():
        raise SystemExit("already frozen; a new test needs a new file")
    s = {"written_at_utc": written_at, "model": "v" + artifact["version"], "artifact_sha256": artifact["sha256"], "state": artifact["state"],
         "range": artifact["range"], "first_day": first_day, "deals_needed": 40, "range_must_hold": 0.80,
         "deals": "the first 40 US operating-company IPOs on or after first_day raising $100M or more at $5 or more, in order of trading date. "
                  "No SPACs, funds, REITs, direct listings or uplistings. Every one that qualifies, none left out",
         "pass_rule": "R2 above zero against the market average, rank correlation above zero with one-sided p below 0.05, and the 90% range "
                      "holding at least 80% of the time. An edge beyond chance is claimed only if the 95% interval of R2 is all above zero",
         "scored": "once, when the 40th deal is in. Until then only the count is shown"}
    FROZEN.write_text(json.dumps({**s, "sha256": _sha(s)}, indent=1) + "\n")
