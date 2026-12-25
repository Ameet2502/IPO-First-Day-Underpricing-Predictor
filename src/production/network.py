"""The second opinion on US deals: a small gated network.

Four straight-line experts and a gate. The gate looks at the deal and at how hot
the market is, and decides how much each expert counts. Five copies with different
random starts are averaged. Trained outside this repository on 1,700 US IPOs of
$100M or more, 2000 to 2026 (reports/production/MODEL_CARD_NETWORK.md). Only its
weights are here. It is frozen and runs beside version 3 until new deals settle
which is better (network_test.py).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .config import REPO_ROOT

WEIGHTS = REPO_ROOT / "artifacts" / "us_network.json"
NAMES = ("rev", "above", "below", "up", "dn", "width", "size", "price", "vc", "m30", "m90", "m365", "h90")


def heat(d: pd.DataFrame, day: str) -> dict:
    """First-day returns and share priced above range, over deals that traded before `day`."""
    t, x = pd.to_datetime(d["date"]).to_numpy("datetime64[D]").astype(int), int(np.datetime64(day, "D").astype(int))
    y, a, out = d["ret"].to_numpy(float), (d["pos"] == "above").to_numpy(float), {}
    prev = None
    for w, need in ((365, 5), (90, 3), (30, 3)):
        k = (t < x) & (t >= x - w)
        prev = out[f"m{w}"] = float(y[k].mean()) if k.sum() >= need else prev
    k = (t < x) & (t >= x - 90)
    k = k if k.sum() >= 3 else (t < x) & (t >= x - 365)
    out["h90"] = float(a[k].mean()) if k.any() else None
    return out


def inputs(price, lo, hi, shares, vc, h: dict, fill: dict) -> np.ndarray:
    mid = (lo + hi) / 2
    c = lambda v, a, b: None if v is None else min(max(v, a), b)  # noqa: E731
    v = {"rev": c(price / mid - 1, -.4, .4), "above": float(price > hi + 1e-9), "below": float(price < lo - 1e-9), "up": c(price / hi - 1, 0, .4),
         "dn": c(1 - price / lo, 0, .4), "width": c((hi - lo) / mid, 0, .3), "size": None if shares is None else float(np.log(price * shares)),
         "price": float(np.log(price)), "vc": None if vc is None else float(vc), **{k: c(h.get(k), -.1, .8) for k in ("m30", "m90", "m365")}, "h90": h.get("h90")}
    return np.array([fill[k] if v[k] is None else v[k] for k in NAMES], float)


def predict(w: dict, x: np.ndarray) -> dict:
    z = np.append(np.clip((x - np.array(w["mean"])) / np.array(w["sd"]), -4, 4), 1.0)
    out, gates = [], []
    for e, g in w["nets"]:
        v, s = z @ np.array(e), z @ np.array(g)
        s = np.exp(s - s.max())
        s /= s.sum()
        out.append(float(v @ s))
        gates.append(np.sort(s)[::-1])
    f = float(np.mean(out))
    h = w["range"]["k"] * (max(f, 0) + w["range"]["floor"])
    return {"forecast": f, "low": max(f - h, -1.0), "high": f + h}


def load() -> dict:
    return json.loads(WEIGHTS.read_text())
