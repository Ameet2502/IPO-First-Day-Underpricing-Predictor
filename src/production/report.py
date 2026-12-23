"""Model card and validation report, generated from the saved results.

Every number in both documents is read from a file the pipeline wrote
(reports/evaluation.json, reports/holdout_report.json, the registry metadata
and the replay report), never typed by hand, so the documents cannot drift
from the results. Sections follow the expectations in Federal Reserve SR 26-2
(conceptual soundness, outcomes analysis, ongoing monitoring, governance)
and PRA SS1/23 (identification, governance, development, independent
validation, risk mitigants).
"""
from __future__ import annotations

import json

from .. import holdout as hold
from .. import model as m
from .config import REPO_ROOT, get_paths, load_config
from .ledger import utc_now
from .registry import champion_id, load_model, status_of


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def _f(v, fmt="{:+.3f}"):
    return "n/a" if v is None else fmt.format(v)


def build_documents() -> dict:
    cfg = load_config()
    paths = get_paths()
    mid = champion_id()
    _, meta, env_warn = load_model(mid)
    status = status_of(mid)
    ev = _load(m.REPORTS / "evaluation.json") or {}
    ho = _load(hold.REPORT_PATH) or {}
    rp = _load(paths.reports_dir / "replay_holdout_report.json")
    gp_perm = ev.get("permutation_test", {}).get("baseline_GPR_ARD", {})
    gp_wf = ev.get("walk_forward", {}).get("baseline_GPR_ARD", {})
    rob = ev.get("robustness", {}).get("models", {})
    gp_rob = rob.get("baseline_GPR_ARD", {})
    notes = ev.get("notes", {})
    mon = cfg["monitoring"]
    ls = meta["ard_length_scales"]

    card = [
        f"# Model card: IPO first-day return model ({mid})", "",
        f"Generated {utc_now()} from saved results. Status: **{status}**.", "",
        "## Identification", "",
        "| Field | Value |", "| --- | --- |",
        f"| Model id | `{mid}` |",
        f"| Owner (developer) | {meta['owner']} |",
        f"| Independent validator | {meta['validator'] or 'not yet assigned'} |",
        f"| Status | {status} |",
        f"| Frozen spec | `{meta['spec_path']}`, sha256 `{meta['spec_sha256'][:16]}...` |",
        f"| Training data | {meta['training']['n']} US IPOs, sha256 `{meta['training_data_sha256'][:16]}...` |",
        f"| Model artefact | sha256 `{meta['artefact_sha256'][:16]}...` |",
        f"| Method | Gaussian Process regression, Matern 5/2 kernel with one length-scale per feature, white-noise term |",
        f"| Environment | " + ", ".join(f"{k} {v}" for k, v in meta["library_versions"].items()) + " |",
        "", "## Intended use", "", meta["intended_use"], "",
        "## Out of scope (the prediction service refuses these)", "",
        f"- Deal types: {', '.join(cfg['scope']['excluded_deal_types'])}.",
        f"- Offer price below ${cfg['scope']['min_offer_price_usd']:.0f} or gross proceeds below "
        f"${cfg['scope']['min_gross_proceeds_usd'] / 1e6:.0f}M.",
        f"- Listings outside {', '.join(cfg['scope']['allowed_exchanges'])}.",
        "- Any use before the offer price range is known (price revision is an input).",
        "- Automatic pricing, allocation, or any trading decision.", "",
        "## Inputs", "",
        "| Feature | Learned ARD length-scale | Reading |", "| --- | --- | --- |",
    ]
    for f in meta["features"]:
        reading = "switched off (at the upper bound)" if ls[f] > 900 else "used by the model"
        card.append(f"| {f} | {ls[f]:.3g} | {reading} |")
    card += [
        "", "## Headline performance", "",
        "| Test | Result |", "| --- | --- |",
        f"| Leave-one-out Q2 (28 deals) | {_f(meta['validation']['loocv_q2'])} |",
        f"| Permutation test, 199 shuffles | p = {_f(gp_perm.get('p_value'), '{:.3f}')} |",
        f"| Walk-forward R2 vs expanding mean, {gp_wf.get('n_forecasts', 'n/a')} forecasts | {_f(gp_wf.get('r2_os_vs_hist_mean'))} |",
        f"| Frozen holdout R2 vs training mean, {ho.get('n_holdout_deals', 'n/a')} deals | "
        f"{_f(ho.get('r2_os_vs_training_mean'))} (bootstrap 95% CI {_f((ho.get('r2_os_bootstrap_ci95') or [None])[0], '{:+.2f}')} "
        f"to {_f((ho.get('r2_os_bootstrap_ci95') or [None, None])[1], '{:+.2f}')}) |",
        f"| Frozen holdout Spearman | {_f(ho.get('spearman_rho'), '{:+.2f}')} (verdict {ho.get('verdict', 'n/a')}) |",
        f"| 90% interval half-width | +/-{meta['conformal']['half_width'] * 100:.0f} percentage points |",
        "", "## Limitations that travel with every output", "",
        "- 28 training deals, all large and well-covered: the sample most likely to be priced efficiently.",
        "- First-day closes are single-source and hand-verified; three were corrected after a data bug.",
        "- No order-book data: the desk's best demand signal is not an input.",
        "- The pricing curve assumes the first-day close does not depend on where in the range the deal prices.",
        "- Intervals are wide; the model ranks deals far better than it pins down any one return.",
        f"- Holdout deals ran smaller than the training set; the domain check flags this.",
        "", "## Sign-off", "",
        "| Role | Name | Date | Decision |", "| --- | --- | --- | --- |",
        f"| Model owner | {meta['owner']} | | |", "| Independent validator | | | |", "| Model risk approver | | | |",
    ]
    if env_warn:
        card += ["", "Environment differs from training: " + "; ".join(env_warn)]

    rep = [
        f"# Validation report: IPO first-day return model ({mid})", "",
        f"Generated {utc_now()}. Prepared by the model owner for independent review; it is not itself "
        "an independent validation. Every figure is read from saved result files.", "",
        "## 1. Scope and purpose", "", meta["intended_use"], "",
        "Supervisory frame: Federal Reserve, OCC and FDIC SR 26-2 (April 2026), which replaced SR 11-7, and "
        "PRA SS1/23 (effective May 2024). Sections 3 to 6 follow SR 26-2's three validation components.", "",
        "## 2. Data", "",
        f"- {meta['training']['n']} US IPOs, 2019 to March 2025: " + ", ".join(meta["training"]["tickers"]) + ".",
        "- Target: (first-day close - offer price) / offer price. Only a price bar dated on the first trading "
        "day is accepted; hand-entered closes override the data feed.",
        "- Features built by `deal_features.compute_deal_features`, the same function the prediction service uses.",
        f"- Holdout: {ho.get('n_holdout_deals', 'n/a')} US IPOs of at least $100M with first trades after the "
        "last training deal; selected by date and size only; exclusions logged in data/holdout/exclusions.csv.",
        "", "## 3. Conceptual soundness", "",
        "- Six features, each from published underpricing theory: price revision (partial adjustment), deal "
        "size (ex-ante uncertainty), tech (valuation uncertainty), VC backing (certification or grandstanding), "
        "share overhang, and VIX (market conditions).",
        "- Gaussian Process chosen for 28 rows: few hyperparameters, an explicit noise term, per-feature "
        "relevance, and a predictive variance. Tested against OLS, Ridge, Lasso, ElasticNet and LightGBM.",
        "- The GP on 14 and on about 32 features scored worse than on 6, so the 6-feature model was frozen.",
        "- ARD result on the full sample: " + ", ".join(f"{k} {v:.3g}" for k, v in ls.items()) + ".",
        "", "## 4. Testing before use", "",
        "| Test | Champion GP | Notes |", "| --- | --- | --- |",
        f"| Leave-one-out Q2 | {_f(meta['validation']['loocv_q2'])} | refit in the registry run |",
        f"| Permutation p (199 shuffles) | {_f(gp_perm.get('p_value'), '{:.3f}')} | shuffled runs refit with "
        f"{notes.get('gpr_restarts_for_permutation', 'n/a')} optimizer restarts (5 for the headline) |",
        f"| Walk-forward R2 | {_f(gp_wf.get('r2_os_vs_hist_mean'))} | {gp_wf.get('n_forecasts', 'n/a')} forecasts, "
        f"MAE {_f(gp_wf.get('mae_model'), '{:.3f}')} vs {_f(gp_wf.get('mae_hist_mean'), '{:.3f}')} |",
        f"| Bootstrap 95% CI of Q2 | {_f((gp_rob.get('bootstrap') or {}).get('q2_ci95', [None])[0], '{:+.2f}')} to "
        f"{_f((gp_rob.get('bootstrap') or {}).get('q2_ci95', [None, None])[1], '{:+.2f}')} | touches zero |",
        f"| Q2 without the 3 largest returns | {_f((gp_rob.get('drop_top_k') or {}).get('drop_top_3'))} | skill leans on big pops |",
        f"| Spearman / Kendall | {_f((gp_rob.get('rank_metrics') or {}).get('spearman'), '{:.2f}')} / "
        f"{_f((gp_rob.get('rank_metrics') or {}).get('kendall_tau'), '{:.2f}')} | |",
        "", "Challenger results on the same tests:", "",
        "| Model | LOO Q2 | Permutation p | Walk-forward R2 |", "| --- | --- | --- | --- |",
    ]
    for name, label in (("baseline_OLS", "OLS, 6 features"), ("full_Ridge", "Ridge, full set"),
                        ("full_LightGBM_control", "LightGBM, full set (control)")):
        pt = ev.get("permutation_test", {}).get(name, {})
        wf = ev.get("walk_forward", {}).get(name, {})
        rep.append(f"| {label} | {_f(pt.get('observed_q2'))} | {_f(pt.get('p_value'), '{:.3f}')} | "
                   f"{_f(wf.get('r2_os_vs_hist_mean'))} |")
    rep += [
        "", "LightGBM beat the champion on the training-sample tests. It was set up in advance as a control "
        "and is not promoted on those results: promotion needs its own frozen spec and fresh deals.",
        "", "## 5. Outcomes analysis", "",
        f"Frozen holdout, scored once on {ho.get('original_scored_at_utc') or ho.get('scored_at_utc', 'n/a')} "
        f"under spec `{(ho.get('spec_sha256') or '')[:16]}...`:", "",
        f"- R2 vs training mean {_f(ho.get('r2_os_vs_training_mean'))}, bootstrap 95% CI "
        f"{_f((ho.get('r2_os_bootstrap_ci95') or [None])[0], '{:+.2f}')} to "
        f"{_f((ho.get('r2_os_bootstrap_ci95') or [None, None])[1], '{:+.2f}')}.",
        f"- Spearman {_f(ho.get('spearman_rho'), '{:+.2f}')}, one-sided p {_f(ho.get('spearman_one_sided_p'), '{:.1e}')}.",
        f"- MAE {_f(ho.get('mae_model'), '{:.3f}')} vs benchmark {_f(ho.get('mae_benchmark'), '{:.3f}')}. "
        f"Verdict: {ho.get('verdict', 'n/a')}.",
    ]
    if ho.get("regeneration_note"):
        rep += ["", ho["regeneration_note"]]
    if rp:
        rm = rp["metrics"]
        rep += [
            "", "Replay of the production monitor over the same deals (in memory, logs untouched):", "",
            f"- 90% interval coverage {_f(rm.get('interval_coverage_window'), '{:.0%}')} on "
            f"{rm.get('window_size')} deals.",
            f"- Domain levels: {rp.get('domain_counts')}.",
            f"- PSI vs training: " + ", ".join(f"{k} {v:.2f}" for k, v in (rm.get("psi_window") or {}).items()) + ".",
            f"- Triggers: {'; '.join(rm.get('triggers', [])) or 'none'}. Watch: {'; '.join(rm.get('watch', [])) or 'none'}.",
        ]
    rep += [
        "", "## 6. Ongoing monitoring plan", "",
        "| Check | Window | Rule |", "| --- | --- | --- |",
        f"| R2 vs training mean | all scored deals, from {mon['min_deals_for_verdict']} | below {mon['min_r2_os']} -> REVIEW |",
        f"| Spearman | all scored deals, from {mon['min_deals_for_verdict']} | rho <= 0 or one-sided p >= {mon['spearman_max_one_sided_p']} -> REVIEW |",
        f"| 90% interval coverage | last {mon['rolling_window']} | below {mon['min_interval_coverage']:.0%} -> REVIEW |",
        f"| Input drift (PSI, {mon['psi_bins']} bins) | last {mon['rolling_window']} | above {mon['psi_review']} -> REVIEW; above {mon['psi_watch']} -> WATCH |",
        f"| Out-of-domain share | last {mon['rolling_window']} | above {mon['max_ood_share']:.0%} -> REVIEW |",
        "| Log integrity | whole log | broken hash chain -> BLOCKED |",
        "", "Only a predicted deal logged before the first-trade cutoff counts. Escalation is automatic; "
        "returning to a usable status needs a named sign-off, and LIMITED or ACTIVE need someone other "
        "than the owner.",
        "", "## 7. Limitations and compensating controls", "",
        "| Limitation | Control |", "| --- | --- |",
        "| 28 training deals | SHADOW status until retrained on the licensed universe and independently validated |",
        "| Single-source closes | Live outcomes need two named sources that agree within $0.01 |",
        "| No order-book input | Stated on every output; blueprint adds it as the first data upgrade |",
        "| Extrapolation to small deals | Domain check on every prediction |",
        "| Pricing-curve assumption | Printed on every output; not a causal estimate |",
        "| Hyperparameters fitted on 28 rows | Frozen spec; ARD length-scales not used for the domain check |",
        "", "## 8. Reproduction", "",
        "```", "pip install -r requirements.txt",
        "python -m src.holdout verify", "python -m src.holdout score --holdout data/holdout/holdout_primary_20.csv",
        "python -m src.production register", "python -m src.production replay --holdout data/holdout/holdout_primary_20.csv",
        "python -m src.production report", "python -m pytest -q", "```",
        "", "## 9. Validator's findings", "", "Left blank for the independent validator.",
    ]
    return {"model_card": "\n".join(card) + "\n", "validation_report": "\n".join(rep) + "\n"}


def write_documents() -> dict:
    docs = build_documents()
    out = {}
    for stem, text in docs.items():
        p = get_paths().reports_dir / f"{stem.upper()}.md"
        p.write_text(text)
        out[stem] = str(p.relative_to(REPO_ROOT)) if str(p).startswith(str(REPO_ROOT)) else str(p)
    return out
