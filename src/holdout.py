"""
Frozen-spec holdout test: the cleanest answer to "did you pick the model after
seeing the data?".

The 6-feature GP was chosen on the 28 deals in the training set (tested at 6,
14 and ~32 features; kept the one that worked). Any score computed on those
same 28 deals is therefore somewhat flattering, and a permutation test on them
does not account for the choice. The fix is a test on deals the model never
saw, with the rules written down BEFORE looking at them:

    python -m src.holdout freeze                       # write configs/frozen_spec_v1.json
    python -m src.holdout verify                       # spec still matches the code and data?
    python -m src.holdout score --holdout my_deals.csv # train on the 28, score new IPOs

What "frozen" means in code:
  * the spec records the feature list, the exact kernel and settings, the
    training deals (tickers + a hash of their features and returns), the
    inclusion rule for holdout deals, and the success criteria;
  * the spec carries its own SHA-256, so editing the file by hand is detected;
  * `score` refuses to run if the code's model or the training data no longer
    match the spec;
  * once a holdout report exists, `freeze` refuses to overwrite the spec
    (use --force only to deliberately start a new, separately labelled test).

No model is fitted on holdout deals, no feature or setting is changed after
scoring, and the benchmark is the training-set mean (what an investor holding
only the 28 deals' history would have predicted).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import model as m
from .deal_features import compute_deal_features

ROOT = Path(__file__).resolve().parents[1]
SPEC_PATH = ROOT / "configs" / "frozen_spec_v1.json"
REPORT_PATH = m.REPORTS / "holdout_report.json"
HOLDOUT_DIR = ROOT / "data" / "holdout"

GPR_RESTARTS = 5            # same as the headline model in model.py
MIN_HOLDOUT_DEALS = 15
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261120

HOLDOUT_INCLUSION_RULE = (
    "Every US-listed IPO whose first trading date is after the last training deal "
    "(2025-03-28), with gross proceeds of at least $100 million, in order of first "
    "trading date. Exclude SPACs, closed-end funds and trusts, direct listings and "
    "uplistings. A deal may be left out only if its deal terms cannot be sourced from "
    "the 424B4 and S-1/A, and the reason is logged in data/holdout/exclusions.csv; the "
    "reason may not refer to the deal's first-day return."
)

RAW_COLUMNS = [
    "ticker", "ipo_date", "is_tech", "offer_price", "shares_offered", "shares_outstanding_post",
    "lead_underwriters", "vc_backed", "filing_range_low", "filing_range_high",
    "vix_level", "day1_close",
]


# --------------------------------------------------------------------------
# Describing and fingerprinting what is being frozen
# --------------------------------------------------------------------------

def _canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha(obj) -> str:
    return hashlib.sha256(_canonical(obj).encode()).hexdigest()


def current_model_description() -> dict:
    """What the code would fit right now, read from the real factory so the
    spec cannot drift from the implementation."""
    pipe = m.gpr_ard_factory(m.BASELINE_FEATURES, n_restarts=GPR_RESTARTS)()
    gpr = pipe.named_steps["gpr"]
    return {
        "model": "GaussianProcessRegressor, Matern(nu=2.5, ARD) + White noise, StandardScaler on X",
        "features": list(m.BASELINE_FEATURES),
        "kernel": str(gpr.kernel),
        "n_restarts_optimizer": int(gpr.n_restarts_optimizer),
        "normalize_y": bool(gpr.normalize_y),
        "random_state": int(gpr.random_state),
        "target": "day1_return = (day1_close - offer_price) / offer_price",
    }


def training_fingerprint(df: pd.DataFrame) -> dict:
    cols = ["ticker", "day1_return"] + list(m.BASELINE_FEATURES)
    t = df[cols].copy()
    t = t.sort_values("ticker").reset_index(drop=True)
    for c in cols[1:]:
        t[c] = pd.to_numeric(t[c], errors="coerce").round(8)
    return {"n": int(len(t)), "tickers": t["ticker"].tolist(),
            "data_sha256": _sha(t.to_dict(orient="list"))}


def default_success_criteria() -> dict:
    return {
        "minimum_holdout_deals": MIN_HOLDOUT_DEALS,
        "primary": "R2_OS > 0 against the training-set mean benchmark",
        "secondary": "Spearman rho between predicted and actual return > 0, one-sided p < 0.05",
        "pass_rule": "primary AND secondary on at least the minimum number of deals",
        "reporting": "Report the result whatever it is. No re-tuning after scoring.",
    }


def build_spec(train_df: pd.DataFrame) -> dict:
    spec = {
        "version": 1,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **current_model_description(),
        "training_data": training_fingerprint(train_df),
        "holdout_inclusion_rule": HOLDOUT_INCLUSION_RULE,
        "benchmark": "mean first-day return of the training deals",
        "success_criteria": default_success_criteria(),
    }
    spec["spec_sha256"] = _sha(spec)
    return spec


def spec_hash_ok(spec: dict) -> bool:
    body = {k: v for k, v in spec.items() if k != "spec_sha256"}
    return spec.get("spec_sha256") == _sha(body)


def verify_spec(spec: dict, train_df: pd.DataFrame) -> list[str]:
    """Empty list means the spec, the code and the training data all agree."""
    problems = []
    if not spec_hash_ok(spec):
        problems.append("spec file was edited after it was frozen (hash mismatch)")
    now = current_model_description()
    for key in ("features", "kernel", "n_restarts_optimizer", "normalize_y", "random_state", "target"):
        if spec.get(key) != now[key]:
            problems.append(f"code no longer matches the frozen spec on '{key}': "
                            f"spec={spec.get(key)!r} code={now[key]!r}")
    fp = training_fingerprint(train_df)
    if spec.get("training_data") != fp:
        problems.append("training data changed since the freeze (different deals, returns or features)")
    return problems


# --------------------------------------------------------------------------
# Building holdout features with the same code the training set used
# --------------------------------------------------------------------------

def build_holdout_frame(raw: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"holdout file is missing columns: {missing}")
    rows = []
    for _, r in raw.iterrows():
        feats = compute_deal_features(r)
        rows.append({
            "ticker": r["ticker"],
            "ipo_date": r["ipo_date"],
            "is_tech": int(r["is_tech"]),
            "vix_level": float(r["vix_level"]),
            "day1_return": float(r["day1_close"]) / float(r["offer_price"]) - 1.0,
            "log_gross_proceeds": feats["log_gross_proceeds"],
            "vc_backed": int(bool(r["vc_backed"])),
            "share_overhang": feats["share_overhang"],
            "price_revision_pct": feats["price_revision_pct"],
        })
    out = pd.DataFrame(rows)
    bad = out[list(m.BASELINE_FEATURES)].isna().any(axis=1)
    if bad.any():
        raise ValueError("holdout deals with missing feature values (fix the inputs, do not impute): "
                         f"{out.loc[bad, 'ticker'].tolist()}")
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def _r2_os(y, pred, bench) -> float:
    sse_b = float(np.sum((y - bench) ** 2))
    return float("nan") if sse_b <= 0 else float(1.0 - np.sum((y - pred) ** 2) / sse_b)


def score_holdout(train_df: pd.DataFrame, holdout: pd.DataFrame, spec: dict) -> dict:
    feats = list(spec["features"])
    X_tr = m._clean_X(train_df, feats)
    y_tr = train_df["day1_return"].astype(float)
    medians = X_tr.median(numeric_only=True)
    X_ho = holdout[feats].apply(pd.to_numeric, errors="coerce").fillna(medians)

    est = m.gpr_ard_factory(feats, n_restarts=int(spec["n_restarts_optimizer"]))()
    est.fit(X_tr, y_tr)
    pred = np.asarray(est.predict(X_ho), float)
    y = holdout["day1_return"].to_numpy(float)
    bench = np.full(len(y), float(y_tr.mean()))

    n = len(y)
    r2 = _r2_os(y, pred, bench)
    rho, p_one = (float("nan"), float("nan"))
    if n >= 3 and np.ptp(pred) > 0 and np.ptp(y) > 0:
        res = stats.spearmanr(y, pred, alternative="greater")
        rho, p_one = float(res.statistic), float(res.pvalue)

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        i = rng.integers(0, n, n)
        v = _r2_os(y[i], pred[i], bench[i])
        if np.isfinite(v):
            boots.append(v)
    ci = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else [float("nan")] * 2

    crit = spec["success_criteria"]
    enough = n >= int(crit["minimum_holdout_deals"])
    primary = bool(np.isfinite(r2) and r2 > 0)
    secondary = bool(np.isfinite(p_one) and rho > 0 and p_one < 0.05)
    verdict = ("INSUFFICIENT_DEALS" if not enough else "PASS" if primary and secondary else "FAIL")

    per_deal = [{"ticker": t, "actual": float(a), "predicted": float(p)}
                for t, a, p in zip(holdout["ticker"], y, pred)]
    return {
        "scored_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "spec_sha256": spec["spec_sha256"],
        "n_holdout_deals": int(n),
        "n_training_deals": int(len(train_df)),
        "benchmark_training_mean": float(y_tr.mean()),
        "r2_os_vs_training_mean": r2,
        "r2_os_bootstrap_ci95": ci,
        "spearman_rho": rho,
        "spearman_one_sided_p": p_one,
        "mae_model": float(np.mean(np.abs(y - pred))),
        "mae_benchmark": float(np.mean(np.abs(y - bench))),
        "primary_passed": primary,
        "secondary_passed": secondary,
        "verdict": verdict,
        "per_deal": per_deal,
        "note": ("Interpret with the sample size in mind. A PASS on a few dozen deals is "
                 "evidence, not proof; a FAIL is a real result and should be reported."),
    }


def format_holdout_report(r: dict) -> str:
    lo, hi = r["r2_os_bootstrap_ci95"]
    return "\n".join([
        "=== FROZEN-SPEC HOLDOUT TEST ===",
        f"  trained on {r['n_training_deals']} deals, scored on {r['n_holdout_deals']} new IPOs",
        f"  R2_OS vs training mean: {r['r2_os_vs_training_mean']:+.3f}   bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}]",
        f"  Spearman rho {r['spearman_rho']:+.2f}  (one-sided p = {r['spearman_one_sided_p']:.3f})",
        f"  MAE model {r['mae_model']:.3f} vs benchmark {r['mae_benchmark']:.3f}",
        f"  VERDICT: {r['verdict']}   (primary {'ok' if r['primary_passed'] else 'no'}, "
        f"secondary {'ok' if r['secondary_passed'] else 'no'})",
        f"  {r['note']}",
    ])


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------

def _load_train() -> pd.DataFrame:
    return m.load_dataset()


def cmd_freeze(force: bool = False, path: Path = SPEC_PATH) -> dict:
    if REPORT_PATH.exists() and not force:
        raise SystemExit("A holdout report already exists, so the spec is locked. Use --force only to "
                         "start a new, separately labelled test (and say so in the write-up).")
    spec = build_spec(_load_train())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(spec, indent=2))
    print(f"Froze spec -> {path}\n  features: {spec['features']}\n  "
          f"training deals: {spec['training_data']['n']}\n  spec_sha256: {spec['spec_sha256'][:16]}...")
    return spec


def cmd_verify(path: Path = SPEC_PATH) -> list[str]:
    spec = json.loads(Path(path).read_text())
    problems = verify_spec(spec, _load_train())
    print("Spec matches the code and the training data." if not problems else
          "PROBLEMS:\n  - " + "\n  - ".join(problems))
    return problems


def cmd_score(holdout_csv: Path, path: Path = SPEC_PATH, out: Path = REPORT_PATH) -> dict:
    spec = json.loads(Path(path).read_text())
    train = _load_train()
    problems = verify_spec(spec, train)
    if problems:
        raise SystemExit("Refusing to score: the frozen spec no longer matches.\n  - " + "\n  - ".join(problems))
    holdout = build_holdout_frame(pd.read_csv(holdout_csv))
    if set(holdout["ticker"]) & set(train["ticker"]):
        raise SystemExit("Holdout contains deals that are in the training set: "
                         f"{sorted(set(holdout['ticker']) & set(train['ticker']))}")
    result = score_holdout(train, holdout, spec)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    print(format_holdout_report(result))
    print(f"Saved: {out}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--force", action="store_true")
    sub.add_parser("verify")
    s = sub.add_parser("score")
    s.add_argument("--holdout", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.cmd == "freeze":
        cmd_freeze(args.force)
    elif args.cmd == "verify":
        sys.exit(1 if cmd_verify() else 0)
    else:
        cmd_score(args.holdout)


if __name__ == "__main__":
    main()
