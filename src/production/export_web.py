"""Build the two files that go live: web/model.js for the page and
artifacts/v3.json for the API. Tests hold both to the training code."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import date

import numpy as np
import pandas as pd

from service.core import fingerprint

from .allyears import HIST, history_check, market_level
from .config import REPO_ROOT, get_paths
from . import india, network, second_test
from .forward_test import run as forward_test
from .health import health
from .online import EXPERTS, FRESH, GAP, RANGE_FLOOR, all_deals, backtest, current_state, nine_questions, range_check, range_multiplier, spread, stress

HOLDOUT_NAMES = {
    "CHA": "Chagee", "AII": "American Integrity Insurance", "ETOR": "eToro", "HNGE": "Hinge Health", "MNTN": "MNTN",
    "CRCL": "Circle", "OMDA": "Omada Health", "ASIC": "Ategrity Specialty", "VOYG": "Voyager Technologies", "CHYM": "Chime",
    "CAI": "Caris Life Sciences", "SLDE": "Slide Insurance", "CARL": "Carlsmed", "NIQ": "NIQ", "MH": "McGraw Hill",
    "ARX": "Accelerant", "FIG": "Figma", "FLY": "Firefly Aerospace", "WYFI": "WhiteFiber", "MIAX": "Miami International"}
OUT = REPO_ROOT / "web" / "model.js"
INDIA_OUT = REPO_ROOT / "web" / "india-model.js"
ARTIFACT = REPO_ROOT / "artifacts" / "v3.json"
VERSION = "3.2"


def build() -> dict:
    d, bt = all_deals(), backtest()
    f = pd.DataFrame(bt["forecasts"])
    z = ((f["actual"] - f["equal"]) / spread(f["equal"])).to_numpy()
    held = {k: {a: b for a, b in v.items() if a != "held_by_deal"} if isinstance(v, dict) else v for k, v in range_check(bt["forecasts"]).items()}
    names = dict(pd.read_csv(REPO_ROOT / "data" / "raw" / "ipo_list.csv")[["ticker", "company"]].values)
    names.update(dict(pd.read_csv(REPO_ROOT / "data" / "fresh" / "ipos_2026_jun_nov.csv")[["ticker", "company"]].values))
    names.update(dict(pd.read_csv(GAP)[["ticker", "company"]].values))
    names.update(HOLDOUT_NAMES)
    then = f.set_index("ticker")["equal"].to_dict()
    y = pd.read_csv(HIST / "ipo_year_averages.csv")
    yr = int(d["date"].max()[:4])
    v1 = json.loads((get_paths().reports_dir / "stress_test.json").read_text())
    return {
        "version": VERSION, "last_deal": str(d["date"].max()), "health": health(bt["forecasts"], str(d["date"].max())),
        "state": current_state(d), "range": {"k": range_multiplier(f["actual"], f["equal"]), "floor": RANGE_FLOOR}, "errors": np.round(z, 5).tolist(),
        "range_check": held, "forward": forward_test(), "network": {**network.load(), "heat": network.heat(d, date.today().isoformat())}, "second": second_test.run_us(),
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


def fresh_score(rows: list[dict]) -> dict | None:
    """How the listings added since the model was built turned out, against the average of the year before them."""
    if not rows:
        return None
    base = json.loads(india.BASE.read_text())
    avg = india.heat(base["months"], india.month(rows[0]["date"]))[1]
    miss = lambda pairs: float(np.mean([abs(a - b) for a, b in pairs])) if pairs else None  # noqa: E731
    grey = [(r["actual"], r["grey"]) for r in rows if r["grey"] is not None]
    return {"n": len(rows), "first": rows[0]["date"], "last": rows[-1]["date"], "subscription": miss([(r["actual"], r["subscription"]) for r in rows]),
            "grey": miss(grey), "grey_n": len(grey), "average": miss([(r["actual"], avg) for r in rows])}


def india_page() -> dict:
    s, rows = india.state()
    return {"line": india.solve(s["moments"]), "names": list(india.NAMES), "months": s["months"], "floor": india.FLOOR,
            "width": {k: india.width(v) for k, v in s["misses"].items()}, "listings": s["listings"], "last": s["last"], "added": rows, "fresh": fresh_score(rows), "test": second_test.run_india(),
            "record": json.loads((REPO_ROOT / "data" / "india" / "record.json").read_text())}


def export() -> str:
    OUT.parent.mkdir(exist_ok=True)
    page = tidy(build())
    data = hashlib.sha256(b"".join(p.read_bytes().replace(b"\r\n", b"\n") for p in (
        FRESH, GAP, HIST / "ipo_year_averages.csv", REPO_ROOT / "configs" / "frozen_spec_v2_allyears.json"))).hexdigest()
    a = {k: page[k] for k in ("version", "state", "range", "errors", "market", "last_deal", "health")}
    a["health"] = {k: v for k, v in a["health"].items() if k != "age_days"}      # keeps the fingerprint still from day to day
    a |= {"status": "SHADOW", "deals": len(page["deals"]), "data_sha256": data, "score": {k: v["equal"] for k, v in page["score"].items()},
          "limits": "US operating-company IPOs raising $100M or more, priced $5 to $1,000. Does not see the order book, the VIX or news. "
                    "Passed a frozen test on 67 IPOs it had never seen (August 2025 to May 2026), by a small margin."}
    ARTIFACT.parent.mkdir(exist_ok=True)
    ARTIFACT.write_text(json.dumps({**a, "sha256": fingerprint(a)}, indent=1) + "\n")
    page["sha256"] = fingerprint(a)
    (get_paths().reports_dir / "range_check_v3.json").write_text(json.dumps(page["range_check"], indent=1) + "\n")
    (get_paths().reports_dir / "stress_test_v3.json").write_text(json.dumps(
        {"note": "v3 on the nine v1 questions, same pass rules, on deals already seen", "n_passed": sum(t["v3"] for t in page["nine"]),
         "tests": [{"name": t["name"], "question": t["question"], "passed": t["v3"], "result": t["v3_result"]} for t in page["nine"]]}, indent=1) + "\n")
    OUT.write_text("// Generated by `python -m src.production export-web`. Do not edit.\n"
                   "globalThis.IPO_MODEL = " + json.dumps(page) + ";\n")
    INDIA_OUT.write_text("// Generated by `python -m src.production export-web`. Do not edit.\n"
                         "globalThis.INDIA_MODEL = " + json.dumps(tidy(india_page())) + ";\n")
    return f"wrote web/model.js, web/india-model.js and artifacts/v3.json ({page['health']['status']})"
