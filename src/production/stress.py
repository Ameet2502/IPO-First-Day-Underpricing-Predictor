"""Stress test: try to break the frozen champion, and record what gives.

Nothing here changes the model. Failures are findings: they go into the
validation report and limit what the tool may be used for. The pass rules
were written after a first exploratory look at the model, so read this as a
diagnosis, not as a pre-registered test.

Everything that uses the 20 holdout deals is AFTER THE FACT. The frozen test
was scored once in November 2026; these runs explain that score, they do not
replace it.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from .. import holdout as hold
from .. import model as m
from .config import REPO_ROOT, SPEC_PATH, get_paths
from .ledger import utc_now

SEED = 20261223
REV, VC = "price_revision_pct", "vc_backed"


def _r2(y, p, bench):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - bench) ** 2))


def run_stress(n_boot: int = 100, n_noise: int = 30) -> dict:
    F = list(m.BASELINE_FEATURES)
    spec = json.loads(SPEC_PATH.read_text())
    tr = m.load_dataset()
    problems = hold.verify_spec(spec, tr)
    if problems:
        raise RuntimeError("frozen spec does not match: " + "; ".join(problems))
    X, y = tr[F].astype(float), tr["day1_return"].astype(float)
    ho = hold.build_holdout_frame(pd.read_csv(REPO_ROOT / "data" / "holdout" / "holdout_primary_20.csv"))
    XH, yh = ho[F].astype(float), ho["day1_return"].to_numpy(float)
    mean = float(y.mean())
    fac = m.gpr_ard_factory(F, n_restarts=int(spec["n_restarts_optimizer"]))
    rng = np.random.default_rng(SEED)
    tests: list[dict] = []

    def add(name, question, rule, ok, result, meaning, **data):
        tests.append({"name": name, "question": question, "pass_rule": rule, "passed": bool(ok),
                      "result": result, "meaning": meaning, "data": data})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp = fac().fit(X, y)
        ph = gp.predict(XH)
        base_r2 = _r2(yh, ph, mean)

        # 1. Market shock
        moves = {}
        for f, vals in {"vix_level": (10, 40, 80), "log_gross_proceeds": (18.4, 23.5), "share_overhang": (1, 60),
                        "is_tech": (0, 1)}.items():
            worst = 0.0
            for v in vals:
                Z = XH.copy()
                Z[f] = v
                worst = max(worst, float(np.abs(gp.predict(Z) - ph).max()))
            moves[f] = worst
        add("Market shock", "Does the forecast react if the VIX goes to 80?", "forecast moves by at least 1 point",
            moves["vix_level"] >= 0.01, f"largest move {moves['vix_level'] * 100:.2f} points",
            "The model cannot see market stress. In a sell-off its forecast is simply wrong to rely on.", moves=moves)

        # 2. Shape of the response to demand
        grid = np.round(np.arange(-0.25, 0.4001, 0.01), 2)
        curves = {}
        for vc in (0, 1):
            Z = pd.DataFrame([X.median()] * len(grid))[F]
            Z[REV], Z[VC], Z["is_tech"] = grid, vc, 0
            curves[vc] = gp.predict(Z)
        up = curves[1][(grid >= 0)]
        peak = float(grid[int(np.argmax(curves[1]))])
        add("Response to demand", "Does stronger demand always mean a bigger forecast?",
            "forecast never falls as price revision rises from 0% to +40%", bool(np.all(np.diff(up) >= -0.005)),
            f"forecast peaks at {peak:+.0%} revision ({curves[1].max():+.0%}), then falls to "
            f"{curves[1][-1]:+.0%} at +40%",
            "Only two training deals were priced more than 20% above their range, so the curve slides back to "
            "the average. Do not trust it for deals priced far above range.",
            grid=[float(v) for v in grid], vc=[float(v) for v in curves[1]], non_vc=[float(v) for v in curves[0]])

        # 3. Against the simplest rule
        line = np.polyfit(X[REV], y, 1)
        pl = np.polyval(line, XH[REV])
        i = rng.integers(0, 20, (5000, 20))
        e_gp, e_ln, e_b = (yh - ph) ** 2, (yh - pl) ** 2, (yh - mean) ** 2
        gap = (e_ln[i].sum(1) - e_gp[i].sum(1)) / e_b[i].sum(1)
        ci = [float(v) for v in np.percentile(gap, [2.5, 97.5])]
        loo_line = []
        for k in range(len(y)):
            keep = np.arange(len(y)) != k
            loo_line.append(np.polyval(np.polyfit(X[REV][keep], y[keep], 1), X[REV].iloc[k]))
        loo_gp, _ = m.loocv_predict_gpr(X, y, fac)
        d = {"gp": {"loo": _r2(y, loo_gp, mean), "holdout": base_r2, "mae": float(np.mean(np.abs(yh - ph))),
                    "rho": float(stats.spearmanr(yh, ph)[0])},
             "line": {"loo": _r2(y, np.array(loo_line), mean), "holdout": _r2(yh, pl, mean),
                      "mae": float(np.mean(np.abs(yh - pl))), "rho": float(stats.spearmanr(yh, pl)[0]),
                      "slope": float(line[0]), "intercept": float(line[1])}, "gap_ci95": ci}
        add("Against a one-line rule", "Does the GP beat a straight line on price revision alone?",
            "95% interval of the holdout R2 advantage is above zero", ci[0] > 0,
            f"holdout R2 {base_r2:+.2f} for the GP, {d['line']['holdout']:+.2f} for the line; average miss "
            f"{d['gp']['mae'] * 100:.0f} vs {d['line']['mae'] * 100:.0f} points",
            "Split decision: the line wins on R2 and ranking, the GP on typical miss and in training. With 20 "
            "deals neither is proven better, so the simple rule runs beside the model.", **d)

        # 4. Remove one training deal
        one = []
        for k in range(len(y)):
            keep = np.arange(len(y)) != k
            g = fac().fit(X[keep], y[keep])
            one.append((str(tr["ticker"].iloc[k]), _r2(yh, g.predict(XH), float(y[keep].mean()))))
        one.sort(key=lambda t: t[1])
        bad = [t for t, v in one if v <= 0]
        add("Remove one training deal", "Does the holdout result survive losing any single deal?",
            "holdout R2 stays above zero for all 28 removals", not bad,
            f"{len(bad)} of 28 removals push it to zero or below ({', '.join(bad) or 'none'}); worst {one[0][1]:+.2f}",
            "The fitted settings are unstable with 28 deals. More data matters more than a better model.",
            by_deal=dict(one))

        # 5. Refit on resampled deals
        on, rs = np.zeros(len(F)), []
        f2 = m.gpr_ard_factory(F, n_restarts=2)
        for _ in range(n_boot):
            j = rng.integers(0, len(y), len(y))
            g = f2().fit(X.iloc[j], y.iloc[j])
            on += np.asarray(g[-1].kernel_.k1.k2.length_scale) < 100
            rs.append(_r2(yh, g.predict(XH), float(y.iloc[j].mean())))
        share = {f: float(v / n_boot) for f, v in zip(F, on)}
        pos = float(np.mean(np.array(rs) > 0))
        add("Refit on resampled deals", "Would a slightly different sample give the same model?",
            "holdout R2 above zero in at least 90% of refits", pos >= 0.9,
            f"above zero in {pos:.0%} of {n_boot} refits; median {np.median(rs):+.2f}",
            "Price revision is picked every time. Which other inputs switch on is mostly chance.",
            feature_used_share=share, r2_percentiles={str(q): float(np.percentile(rs, q)) for q in (5, 50, 95)})

        # 6. Errors in the closing prices
        noise = {}
        for sd in (0.02, 0.05, 0.10):
            v = [_r2(yh, f2().fit(X, y + rng.normal(0, sd, len(y))).predict(XH), mean) for _ in range(n_noise)]
            noise[str(sd)] = {"median": float(np.median(v)), "p5": float(np.percentile(v, 5))}
        add("Errors in closing prices", "Does it survive small errors in the training returns?",
            "5th percentile of holdout R2 above zero with 2-point errors", noise["0.02"]["p5"] > 0,
            f"2-point errors: R2 {noise['0.02']['p5']:+.2f} in the worst 5% of runs; 5-point errors: {noise['0.05']['p5']:+.2f}",
            "Rounding-size errors are harmless. Wrong-day prices are not, which is why closes need two sources.",
            noise=noise)

        # 7. A market it has never seen
        reg = tr["regime"].to_numpy()
        pr = m.leave_one_regime_out_predict(X, y, reg, fac)
        lo = _r2(y, pr, mean)
        add("Unseen market regime", "Does it work in a market regime it was not trained on?",
            "R2 above zero when each regime is held out", lo > 0, f"R2 {lo:+.2f}",
            "It does not transfer across regimes. Retrain, or stand down, when the market changes character.", r2=lo)

        # 8. Biggest miss
        fig = (ho["ticker"] != "FIG").to_numpy()
        add("Without the biggest outlier", "Is the holdout pass down to one deal?",
            "holdout R2 stays above zero without Figma", _r2(yh[fig], ph[fig], mean) > 0,
            f"R2 {_r2(yh[fig], ph[fig], mean):+.2f} without Figma, {base_r2:+.2f} with it",
            "The pass does not depend on Figma; that deal hurts the score.", r2=_r2(yh[fig], ph[fig], mean))

        # 9. Below-offer closes
        err = (y - loo_gp).to_numpy()
        pb = np.array([np.mean(q + err < 0) for q in ph])
        brk = yh < 0
        pairs = [(a > b) + 0.5 * (a == b) for a in pb[brk] for b in pb[~brk]]
        auc, brier = float(np.mean(pairs)), float(np.mean((pb - brk) ** 2))
        b0 = float(np.mean((float((y < 0).mean()) - brk) ** 2))
        add("Below-offer closes", "Does its break risk beat quoting the average break rate?",
            "lower Brier score than the training break rate", brier < b0,
            f"Brier {brier:.3f} vs {b0:.3f}; AUC {auc:.2f} on {int(brk.sum())} breaks",
            "Useful as a rough guide, but it rests on three broken deals.", auc=auc, brier=brier, base=b0)

    return {"generated_at_utc": utc_now(), "spec_sha256": spec["spec_sha256"], "holdout_r2": base_r2,
            "n_passed": sum(t["passed"] for t in tests), "n_tests": len(tests), "tests": tests,
            "note": "Pass rules were set after a first look at the model. Tests that use the 20 holdout deals are after the fact and do not replace the frozen test."}


def format_stress(r: dict) -> str:
    out = ["# Stress test", "", f"Generated {r['generated_at_utc']}. {r['n_passed']} of {r['n_tests']} tests passed. "
           + r["note"], "", "| Test | Pass rule | Result | Verdict |", "| --- | --- | --- | --- |"]
    out += [f"| {t['name']} | {t['pass_rule']} | {t['result']} | {'pass' if t['passed'] else '**FAIL**'} |" for t in r["tests"]]
    out += ["", "## What each result means", ""] + [f"- **{t['name']}.** {t['meaning']}" for t in r["tests"]]
    return "\n".join(out) + "\n"


def write_stress(**kw) -> dict:
    r = run_stress(**kw)
    d = get_paths().reports_dir
    (d / "stress_test.json").write_text(json.dumps(r, indent=2))
    (d / "STRESS_TEST.md").write_text(format_stress(r))
    return r
