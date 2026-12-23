"""Is the live forecast still fit to use? Run weekly and on every rebuild.

  ok           nothing to report
  watch        use with care; a person should look
  stand_down   do not use until a person has reviewed it

The limits are ordinary control limits, chosen for this file and not tuned.
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from .registry import conformal_half_width

WINDOW = 20             # deals
STALE_DAYS = 60         # since the last deal the model learned from
MIN_COVERAGE = 0.70     # 90% range; 14 or fewer of 20 has under a 1% chance if the range is right
BIAS_T = 2.5            # mean error divided by its standard error


def health(forecasts: list[dict], last_deal: str, today: str | None = None) -> dict:
    f = pd.DataFrame(forecasts)
    err = (f["actual"] - f["equal"]).to_numpy()
    e, n = err[-WINDOW:], len(err)
    miss, bench = float(np.mean(np.abs(e))), float(np.mean(np.abs((f["actual"] - f["market_level"]).to_numpy()[-WINDOW:])))
    hits = [abs(err[i]) <= conformal_half_width(np.abs(err[:i]), 0.10) for i in range(max(n - WINDOW, 20), n)]
    cover, t = float(np.mean(hits)), float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))))
    age = (date.fromisoformat(today or date.today().isoformat()) - date.fromisoformat(last_deal)).days
    bad, warn = [], []
    if miss > bench:
        bad.append(f"Over the last {len(e)} deals it missed by more than guessing the market average ({miss * 100:.0f} vs {bench * 100:.0f} points).")
    if cover < MIN_COVERAGE:
        bad.append(f"Its likely range held only {sum(hits)} of the last {len(hits)} times.")
    if abs(t) > BIAS_T:
        warn.append(f"Recent forecasts run {'low' if t > 0 else 'high'} by {abs(e.mean()) * 100:.0f} points on average.")
    if age > STALE_DAYS:
        warn.append(f"It last learned from a deal {age} days ago. Add newer deals.")
    return {"status": "stand_down" if bad else "watch" if warn else "ok", "reasons": bad + warn, "window": len(e), "miss": round(miss, 4),
            "benchmark_miss": round(bench, 4), "coverage": round(cover, 3), "bias": round(float(e.mean()), 4), "bias_t": round(t, 2),
            "last_deal": last_deal, "age_days": age}
