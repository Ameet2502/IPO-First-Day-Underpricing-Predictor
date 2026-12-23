"""Build the two files that go live: web/model.js for the page and
artifacts/v3.json for the API. Tests hold both to the training code."""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pandas as pd

from service.core import fingerprint

from .allyears import HIST, history_check, market_level
from .config import REPO_ROOT, get_paths
from .health import health
from .online import EXPERTS, FRESH, GAP, all_deals, backtest, current_state, nine_questions, stress
from .registry import conformal_half_width

HOLDOUT_NAMES = {
    "CHA": "Chagee", "AII": "American Integrity Insurance", "ETOR": "eToro", "HNGE": "Hinge Health", "MNTN": "MNTN",
    "CRCL": "Circle", "OMDA": "Omada Health", "ASIC": "Ategrity Specialty", "VOYG": "Voyager Technologies", "CHYM": "Chime",
    "CAI": "Caris Life Sciences", "SLDE": "Slide Insurance", "CARL": "Carlsmed", "NIQ": "NIQ", "MH": "McGraw Hill",
    "ARX": "Accelerant", "FIG": "Figma", "FLY": "Firefly Aerospace", "WYFI": "WhiteFiber", "MIAX": "Miami International"}
OUT = REPO_ROOT / "web" / "model.js"
ARTIFACT = REPO_ROOT / "artifacts" / "v3.json"
VERSION = "3.1"


def build() -> dict:
    d, bt = all_deals(), backtest()
    f = pd.DataFrame(bt["forecasts"])
    err = (f["actual"] - f["equal"]).to_numpy()
    names = dict(pd.read_csv(REPO_ROOT / "data" / "raw" / "ipo_list.csv")[["ticker", "company"]].values)
    names.update(dict(pd.read_csv(REPO_ROOT / "data" / "fresh" / "ipos_2026_jun_nov.csv")[["ticker", "company"]].values))
    names.update(dict(pd.read_csv(GAP)[["ticker", "company"]].values))
    names.update(HOLDOUT_NAMES)
    then = f.set_index("ticker")["equal"].to_dict()
    y = pd.read_csv(HIST / "ipo_year_averages.csv")
    yr = int(d["date"].max()[:4])
    hits = [abs(err[i]) <= conformal_half_width(np.abs(err[:i]), 0.10) for i in range(20, len(err))]
    v1 = json.loads((get_paths().reports_dir / "stress_test.json").read_text())
    return {
        "version": VERSION, "last_deal": str(d["date"].max()), "health": health(bt["forecasts"], str(d["date"].max())),
        "state": current_state(d), "half": conformal_half_width(np.abs(err), 0.10), "errors": np.round(err, 5).tolist(),
        "coverage": {"hit": int(sum(hits)), "of": len(hits)},
        "market": {"next_year": yr + 1, "level": market_level(yr + 1), "last_year_mean": float(y.set_index("year").at[yr, "mean_return_pct"]) / 100},
        "score": {k: {e: {q: v[e][q] for q in ("n", "r2", "r2_ci95", "spearman", "mae", "mae_benchmark")} for e in ("equal", "learned")}
                  for k, v in bt["score"].items()},
        "weights": bt["weights_now"], "experts": list(EXPERTS), "eras": history_check()["eras"], "stress": stress(),
        "v1": {"passed": v1["n_passed"], "of": v1["n_tests"]},
        "nine": [{"name": a["name"], "question": a["question"], "v1": a["passed"], "v1_result": a["result"], "v3": b["passed"], "v3_result": b["result"]}
                 for a, b in zip(v1["tests"], nine_questions())],
        "gap": {k: v for k, v in json.loads((get_paths().reports_dir / "gap_test_v3.json").read_text()).items() if k in (
            "n", "verdict", "r2", "r2_ci95", "spearman", "mae", "mae_benchmark", "coverage")},
        "levels": {str(k): round(market_level(k), 5) for k in range(1981, yr + 2)},
        "years": y[["year", "n", "mean_return_pct"]].values.tolist(),
        "deals": [{"t": r.ticker, "n": re.sub(r"[, ]+(Inc|Corp|AG|Ltd|plc|Holdings|Group)\.?$", "", re.sub(r"[, ]+(Inc|Corp|AG|Ltd|plc|N\.V)\.?$", "", str(names.get(r.ticker, r.ticker)))), "d": r.date, "rev": round(r.rev, 4), "pos": r.pos,
                   "y": round(r.ret, 4), "then": None if r.ticker not in then else round(then[r.ticker], 4)} for r in d.itertuples()],
        "venues": json.loads((REPO_ROOT / "data" / "venues.json").read_text()),
    }


def tidy(x):
    """Round to 10 decimals, so the same data gives the same file and fingerprint on every machine."""
    if isinstance(x, dict):
        return {k: tidy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [tidy(v) for v in x]
    return round(float(x), 10) if isinstance(x, float) else x


def export() -> str:
    OUT.parent.mkdir(exist_ok=True)
    page = tidy(build())
    data = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in (
        FRESH, GAP, HIST / "ipo_year_averages.csv", REPO_ROOT / "configs" / "frozen_spec_v2_allyears.json"))).hexdigest()
    a = {k: page[k] for k in ("version", "state", "half", "errors", "market", "last_deal", "health")}
    a["health"] = {k: v for k, v in a["health"].items() if k != "age_days"}      # keeps the fingerprint still from day to day
    a |= {"status": "SHADOW", "deals": len(page["deals"]), "data_sha256": data, "score": {k: v["equal"] for k, v in page["score"].items()},
          "limits": "US operating-company IPOs raising $100M or more, priced $5 to $1,000. Does not see the order book, the VIX or news. "
                    "Passed a frozen test on 67 IPOs it had never seen (August 2025 to May 2026), by a small margin."}
    ARTIFACT.parent.mkdir(exist_ok=True)
    ARTIFACT.write_text(json.dumps({**a, "sha256": fingerprint(a)}, indent=1) + "\n")
    page["sha256"] = fingerprint(a)
    (get_paths().reports_dir / "stress_test_v3.json").write_text(json.dumps(
        {"note": "v3 on the nine v1 questions, same pass rules, on deals already seen", "n_passed": sum(t["v3"] for t in page["nine"]),
         "tests": [{"name": t["name"], "question": t["question"], "passed": t["v3"], "result": t["v3_result"]} for t in page["nine"]]}, indent=1) + "\n")
    OUT.write_text("// Generated by `python -m src.production export-web`. Do not edit.\n"
                   "globalThis.IPO_MODEL = " + json.dumps(page) + ";\n")
    return f"wrote web/model.js and artifacts/v3.json ({page['health']['status']})"
