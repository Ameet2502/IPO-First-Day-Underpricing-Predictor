"""The forecast, with nothing but the standard library.

Training (src/production/online.py) needs scikit-learn and pandas. Serving
does not: it loads artifacts/v3.json, checks its fingerprint, and does the
arithmetic. tests/test_service.py holds this file, the training code and the
web page to the same answers.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ARTIFACT = Path(__file__).resolve().parents[1] / "artifacts" / "v3.json"


def fingerprint(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load(path: Path = ARTIFACT) -> dict:
    a = json.loads(Path(path).read_text())
    if fingerprint({k: v for k, v in a.items() if k != "sha256"}) != a.get("sha256"):
        raise RuntimeError("artifacts/v3.json does not match its fingerprint; rebuild it with `python -m src.production export-web`")
    return a


def check(price, lo, hi, shares, market) -> list[str]:
    e = []
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in (price, lo, hi, shares, market)):
        return ["every field must be a finite number"]
    if lo <= 0 or lo > hi:
        e.append("the range low must be above zero and no higher than the range high")
    if not 5 <= price <= 1000:
        e.append("the model covers offer prices from $5 to $1,000")
    if not 0 < shares <= 5e9:
        e.append("shares offered looks like a typo")
    elif price * shares < 1e8:
        e.append("the model covers deals raising $100M or more")
    if not -0.2 <= market <= 1:
        e.append("market average pop should be between -0.20 and 1.00")
    if not e and abs(price / ((lo + hi) / 2) - 1) > 0.75:
        e.append("the price is more than 75% from the middle of the range; check the range")
    return e


def price_deal(a: dict, price: float, lo: float, hi: float, shares: float, market: float | None = None, candidates=()) -> dict:
    st, market = a["state"], a["market"]["level"] if market is None else market
    rev = price / ((lo + hi) / 2) - 1
    where = "above" if price > hi + 1e-9 else "below" if price < lo - 1e-9 else "within"
    c, ln, s = st["curve"], st["line"], 0.0
    for x, w in zip(c["x"], c["alpha"]):
        r = math.sqrt(5) * abs(x - rev) / c["ls"]
        s += c["c"] * (1 + r + r * r / 3) * math.exp(-r) * w
    parts = {"market": market, "history": market * st["multipliers"][where],
             "line": ln["intercept"] + ln["slope"] * min(max(rev, ln["lo"]), ln["hi"]), "curve": s * c["std"] + c["mean"]}
    f = sum(parts.values()) / 4
    close, wide = price * (1 + f), max(f, 0) + a["range"]["floor"]      # the range grows with the forecast
    half = a["range"]["k"] * wide

    def at(p):
        return {"price": p, "expected_return": close / p - 1, "low": max(price * (1 + f - half), 0) / p - 1, "high": price * (1 + f + half) / p - 1,
                "raise_usd": p * shares, "left_on_table_usd": (close - p) * shares,
                "chance_below_offer": sum(close + price * wide * e < p for e in a["errors"]) / len(a["errors"])}
    warn = []
    if not ln["lo"] <= rev <= ln["hi"]:
        warn.append("No past deal here priced this far from its range. Treat the forecast as a guess.")
    elif rev > 0.2:
        warn.append("Very few past deals priced this far above midpoint, and their first days varied enormously.")
    if a["health"]["status"] != "ok":
        warn.append("Monitoring status: " + a["health"]["status"] + ". " + " ".join(a["health"]["reasons"]))
    return {"position": where, "price_vs_midpoint": rev, "methods": parts, "expected_first_close": close, **at(price),
            "ladder": [at(p) for p in candidates], "warnings": warn}
