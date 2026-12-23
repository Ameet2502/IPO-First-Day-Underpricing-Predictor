# Holdout result (frozen spec v1, scored 2026-11-20)

Trained on 28 deals, scored once on 20 new US IPOs (first trading dates 2025-04-17 to 2025-08-14,
gross proceeds >= $100M). Report: reports/holdout_report.json.

| metric | value |
| --- | --- |
| R2_OS vs training mean | +0.289 (bootstrap 95% CI +0.10 to +0.76) |
| Spearman rho | +0.79 (one-sided p < 0.001) |
| MAE model vs benchmark | 0.255 vs 0.360 |
| Verdict | PASS (both pre-registered criteria) |

## Sensitivity (run after scoring; none changes the verdict)
- Add HeartFlow with a news-sourced close: R2_OS +0.291
- Flip the 2 weakest vc_backed=1 flags (CHA, CAI) to 0: +0.290
- Flip the 3 vc_backed=0 judgment calls (SLDE, FLY, MIAX) to 1: +0.245
- Drop Figma (+250%): +0.629; drop Figma and Circle: +0.644
- Drop eToro (extra Yahoo bar before IPO date): +0.294

## Caveats that must travel with the number
- Day-1 closes are single-source (Yahoo, exact IPO-date bar, first-bar check). Nasdaq's API returned
  nothing, so there is no second source. News percentages agree for CARL, WYFI, MIAX, ETOR.
- 5 vc_backed flags are judgment calls (see vc_backed_evidence.csv). Some share counts came from
  summaries, not verbatim 424B4 text (AII, ETOR, MIAX, WYFI).
- 4 deals were excluded for missing filing terms and HTFL for no price-source bar (exclusions.csv).
  The list was compiled after seeing page returns (selected by date and size only) and may miss deals.
- Holdout deals are smaller than the training set (6 of 20 below the training minimum of ~$320M),
  so the model extrapolates on size.
- n = 20, one test, one market window (Apr-Aug 2025, a hot IPO market: holdout mean +43% vs training +36%).
