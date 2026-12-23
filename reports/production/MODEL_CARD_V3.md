# Model card: version 3

**Status: SHADOW.** It may be shown beside a banker's own view. It has not been
independently validated and must not set a price. Only someone other than its
developer can change that.

| | |
| --- | --- |
| Predicts | first-day return of a US operating-company IPO, at the pricing call |
| Scope | base deal of $100M or more, offer price $5 to $1,000. No SPACs, funds, REITs, direct listings or uplistings |
| Method | plain average of four forecasts: recent market average; that average times a multiplier for pricing below, within or above the range (8,614 IPOs, 1980 to 2019); a straight line on price revision; a Gaussian Process on price revision |
| Learns from | 89 deals, the last on 2026-11-19. The line and curve are refitted whenever a deal is added |
| Range shown | plus or minus 38 points, set so that 90% of past misses fall inside |
| Fingerprint | `0eba38280f303188a97f3538501058f7f666e8103dd030abfeedc716a77fe676` when this card was written; the API and the page footer show the live one |

## Evidence

- Walk-forward, 77 deals, each forecast made only from earlier deals: R2 +0.31 (95% interval +0.18 to +0.49), rank correlation 0.69, average miss 20 points vs 26.
- The 41 deals of June to November 2026 alone: R2 +0.24 (95% interval -0.32 to +0.57), rank correlation 0.59, average miss 17 points vs 22.
- Stress tests: passes 5 of 9.

- **Fail**: Does the forecast react if the VIX goes to 80? still no VIX input, but a hot IPO market moves it from +28% to +57%.
- **Fail**: Does stronger demand always mean a bigger forecast? slips by at most 6 points as demand rises, instead of 62.
- **Fail**: Does the GP beat a straight line on price revision alone? R2 +0.31 vs +0.30 for the line; 95% interval of the gap -0.12 to +0.42.
- Pass: Does the holdout result survive losing any single deal? 2026 R2 stays above zero for all 48; worst +0.20.
- **Fail**: Would a slightly different sample give the same model? 2026 R2 above zero in 72% of 200 refits; median +0.13.
- Pass: Does it survive small errors in the training returns? 2-point errors: 2026 R2 +0.26 in the worst 5% of runs.
- Pass: Does it work in a market regime it was not trained on? each period held out in turn; worst R2 +0.25.
- Pass: Is the holdout pass down to one deal? R2 +0.36 without Figma, +0.31 with it.
- Pass: Does its break risk beat quoting the average break rate? Brier 0.155 vs 0.201; AUC 0.79 on 15 breaks.

## Known weaknesses

1. It was chosen after seeing the 2026 results, so none of the figures above is
   a clean test. The clean test is the deals of 2027.
2. It is not proven better than a one-line rule on price revision.
3. It does not see the order book, the VIX, sector news or the company.
4. It understates manias: only two of the four methods scale with the market.
5. No data between August 2025 and May 2026.

## Controls

| Control | Where |
| --- | --- |
| An edited or damaged model file is refused | SHA-256 fingerprint, checked every time the API starts. It stops accidents, not someone who recomputes it |
| Page, API and training code agree | `tests/test_web.py`, `tests/test_service.py` |
| No forecast can see a later deal | `test_backtest_cannot_see_the_future` |
| New deals need two sources that agree within 1% | `add-deal`, and the GitHub form |
| Stands down if the last 20 forecasts do worse than the market average, or the range holds under 70% of the time | `src/production/health.py`, weekly |
| A failed test stops a release | `.github/workflows/pages.yml` |

## Before a bank could use it

Independent validation by someone other than the developer, a licensed deal
data feed in place of free sources, written rights to use that data, sign-on
through the bank's own identity system, retention of the audit log in storage
the model team cannot edit, and a clean 2027 test. None of these can be done
from this repository.
