"""India main-board IPOs: the opening gain on listing day.

Two forecasts:
  subscription   a ridge line on how many times each investor group applied,
                 the deal size and recent listings. It relearns after every
                 listing, and old listings fade (they count half after 3 years).
  grey market    the unofficial premium quoted the day before listing, as it is.
                 Nothing tried added to it (tests in reports/production/MODEL_CARD_INDIA.md).

The 604 listings it first learned from are not in this repository, because their
source states no licence. data/india/base.json holds only sums over all of them,
which is all a ridge line needs. New listings are kept in full in data/india/listings.csv.
"""
from __future__ import annotations

import json
import re
from datetime import date as Date

import numpy as np
import pandas as pd

from .config import REPO_ROOT

DIR = REPO_ROOT / "data" / "india"
BASE, NEW = DIR / "base.json", DIR / "listings.csv"
NAMES = ("h3", "h12", "size", "qib", "nii", "retail", "hot")
HALF_LIFE, PENALTY, CAP, KEEP = 3.0, 10.0, 1.5, 150
FLOOR = {"subscription": 0.20, "grey": 0.10}      # ranges widen with the forecast; fixed before testing
COLUMNS = ["company", "date", "issue_price", "listing_price", "size_cr", "qib", "nii", "retail", "gmp"]


def month(d: str) -> int:
    return int(d[:4]) * 12 + int(d[5:7]) - 1


def heat(months: dict, m: int) -> tuple[float, float]:
    """Average gain of listings so far this month plus the 3 (or 12) months before."""
    out = []
    for back in (3, 12):
        n, s = np.sum([months.get(str(k), (0, 0.0)) for k in range(m - back, m + 1)], axis=0)
        out.append(s / n if n >= 3 else None)
    h12 = 0.10 if out[1] is None else out[1]
    return float(h12 if out[0] is None else out[0]), float(h12)


def inputs(h: tuple, size_cr, qib, nii, retail) -> np.ndarray:
    return np.array([*h, np.log(size_cr), np.log1p(qib), np.log1p(nii), np.log1p(retail), float(qib >= 50)])


def solve(m: dict) -> dict:
    """Ridge from running sums: weight, sums, squares."""
    n, sx, sy, xx, xy = m["n"], np.array(m["sx"]), m["sy"], np.array(m["xx"]), np.array(m["xy"])
    mx, my = sx / n, sy / n
    c = xx - n * np.outer(mx, mx)
    sd = np.sqrt(np.maximum(np.diag(c) / n, 1e-12))
    b = np.linalg.solve(c / np.outer(sd, sd) + PENALTY * np.eye(len(mx)), (xy - n * mx * my) / sd)
    return {"base": float(my), "mean": mx.tolist(), "slope": (b / sd).tolist()}


def learn(m: dict, x: np.ndarray, y: float, day: str) -> dict:
    f = 0.5 ** ((Date.fromisoformat(day) - Date.fromisoformat(m["day"])).days / 365 / HALF_LIFE)
    y = min(y, CAP)
    return {"day": day, "n": m["n"] * f + 1, "sx": (np.array(m["sx"]) * f + x).tolist(), "sy": m["sy"] * f + y,
            "xx": (np.array(m["xx"]) * f + np.outer(x, x)).tolist(), "xy": (np.array(m["xy"]) * f + x * y).tolist()}


def predict(line: dict, x: np.ndarray) -> float:
    return float(line["base"] + (x - np.array(line["mean"])) @ np.array(line["slope"]))


def width(misses: list[float]) -> float:
    z = np.sort(misses)
    return float(z[min(int(np.ceil((len(z) + 1) * 0.9)) - 1, len(z) - 1)])


def step(s: dict, r, morning: dict | None = None) -> tuple[dict, dict]:
    """Forecast one listing from what was known that morning, then learn from it."""
    morning = morning or s
    y = r["listing_price"] / r["issue_price"] - 1
    x = inputs(heat(morning["months"], month(r["date"])), r["size_cr"], r["qib"], r["nii"], r["retail"])
    f = predict(solve(morning["moments"]), x)
    g = None if pd.isna(r.get("gmp")) else float(r["gmp"]) / r["issue_price"]
    z = {"subscription": abs(y - f) / (max(f, 0) + FLOOR["subscription"]), "grey": None if g is None else abs(y - g) / (max(g, 0) + FLOOR["grey"])}
    n, t = s["months"].get(str(month(r["date"])), (0, 0.0))
    new = {"months": {**s["months"], str(month(r["date"])): [n + 1, t + y]}, "moments": learn(s["moments"], x, y, r["date"]),
           "misses": {k: (s["misses"][k] + ([] if z[k] is None else [z[k]]))[-KEEP:] for k in z}, "listings": s["listings"] + 1, "last": r["date"]}
    return new, {"company": r["company"], "date": r["date"], "actual": y, "subscription": f, "grey": g}


def state() -> tuple[dict, list[dict]]:
    """The base plus every listing added since, in order of date. Listings on one day do not see each other's forecasts."""
    s, rows = json.loads(BASE.read_text()), []
    d = pd.read_csv(NEW).sort_values(["date", "company"], kind="stable")
    for _, g in d.groupby("date", sort=True):
        start = s
        for _, r in g.iterrows():
            s, row = step(s, r, start)
            rows.append(row)
    return s, rows


def forecast(s: dict, day: str, issue_price, size_cr, qib, nii, retail, gmp=None) -> dict:
    x, line = inputs(heat(s["months"], month(day)), size_cr, qib, nii, retail), solve(s["moments"])
    out = {"subscription": predict(line, x)}
    if gmp is not None:
        out["grey"] = gmp / issue_price
    return {k: {"gain": f, "low": max(f - h, -1.0), "high": f + h} for k, f in out.items()
            for h in [width(s["misses"][k]) * (max(f, 0) + FLOOR[k])]}


def plain(name: str) -> str:
    """A company name without case, punctuation, brackets or "Ltd", so one listing cannot be added under two spellings."""
    words = re.sub(r"[^a-z0-9 ]", "", re.sub(r"\(.*?\)", " ", name.lower()).replace("&", " and ").replace(".", "")).split()
    return " ".join(w for w in words if w not in ("ltd", "limited", "india", "the"))


def add_listing(company, date, issue_price, listing_price, size_cr, qib, nii, retail, gmp=None, path=NEW) -> dict:
    nums = dict(issue_price=issue_price, listing_price=listing_price, size_cr=size_cr)
    if not all(np.isfinite(v) and v > 0 for v in nums.values()) or not all(np.isfinite(v) and 0 <= v < 5000 for v in (qib, nii, retail)):
        raise ValueError("prices and size must be above zero, and subscription between 0 and 5,000 times")
    if not -0.95 < listing_price / issue_price - 1 < 4:
        raise ValueError("that listing gain is not believable; check both prices")
    if gmp is not None and not (np.isfinite(gmp) and -1 < gmp / issue_price < 4):
        raise ValueError("the grey-market premium should be in rupees per share, next to the issue price")
    if Date.fromisoformat(date) > Date.today():
        raise ValueError(f"{date} is in the future")
    if date <= json.loads(BASE.read_text())["last"]:
        raise ValueError(f"the model already covers listings up to {json.loads(BASE.read_text())['last']}")
    d = pd.read_csv(path)
    if not plain(company) or re.search(r"[<>=\n\r]", company):
        raise ValueError("that company name does not look right")
    if plain(company) in set(d["company"].map(plain)) or ((d["date"] == date) & (d["issue_price"] == issue_price) & (d["size_cr"] == size_cr)).any():
        raise ValueError(f"{company} is already recorded")
    row = dict(zip(COLUMNS, (company.strip(), date, issue_price, listing_price, size_cr, qib, nii, retail, gmp)))
    pd.concat([d, pd.DataFrame([row])]).to_csv(path, index=False)
    return row


def add_listings(text: str, path=NEW) -> list[dict]:
    """Several listings at once, separated by ";", fields in the order of COLUMNS. One bad row and nothing is saved."""
    before = path.read_text()
    try:
        done = []
        for part in filter(None, (p.strip() for p in text.split(";"))):
            f = [v.strip() for v in part.split(",")]
            if len(f) not in (8, 9):
                raise ValueError(f"expected 8 or 9 values, got {len(f)}: {part[:80]}")
            done.append(add_listing(f[0], f[1], *map(float, f[2:8]), float(f[8]) if len(f) == 9 and f[8] else None, path=path))
        if not done:
            raise ValueError("no listings given")
        return done
    except Exception:
        path.write_text(before)
        raise


def build_base(csv) -> str:
    """Developer only: recreate base.json from the source file (see MODEL_CARD_INDIA.md)."""
    d = pd.read_csv(csv).sort_values(["listing_date", "company"], kind="stable")
    d = pd.DataFrame({"company": d["company"], "date": d["listing_date"].str[:10], "issue_price": d["issue_price"],
                      "listing_price": d["issue_price"] * (1 + d["listing_gain_pct"] / 100), "size_cr": d["issue_size_cr"],
                      "qib": d["qib_x"].fillna(d["total_x"]), "nii": d["nii_x"], "retail": d["retail_x"], "gmp": d["gmp_rs"].where(d["gmp_date"] < d["listing_date"])})
    k = len(NAMES)
    s = {"months": {}, "moments": {"day": d["date"].iloc[0], "n": 0.0, "sx": [0.0] * k, "sy": 0.0, "xx": [[0.0] * k] * k, "xy": [0.0] * k},
         "misses": {"subscription": [], "grey": []}, "listings": 0, "last": ""}
    rows = []
    for _, g in d.groupby("date", sort=True):         # listings on one day do not see each other
        start = s
        for r in g.to_dict("records"):
            if start["listings"] >= 40:
                s, row = step(s, r, start)
                rows.append(row)
            else:
                x, y = inputs(heat(start["months"], month(r["date"])), r["size_cr"], r["qib"], r["nii"], r["retail"]), r["listing_price"] / r["issue_price"] - 1
                n, t = s["months"].get(str(month(r["date"])), (0, 0.0))
                s = {**s, "months": {**s["months"], str(month(r["date"])): [n + 1, t + y]}, "moments": learn(s["moments"], x, y, r["date"]),
                     "listings": s["listings"] + 1, "last": r["date"]}
    s["months"] = {a: [int(n), round(t, 6)] for a, (n, t) in s["months"].items() if int(a) >= month(s["last"]) - 12}
    BASE.write_text(json.dumps(s) + "\n")
    return f"base.json: {s['listings']} listings to {s['last']}"
