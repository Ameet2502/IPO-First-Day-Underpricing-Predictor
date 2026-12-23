# Model card: version 3

**Status: SHADOW.** It may be shown beside a banker's own view. It has not been
independently validated and must not set a price. Only someone other than its
developer can change that.

| | |
| --- | --- |
| Predicts | first-day return of a US operating-company IPO, at the pricing call |
| Scope | base deal of $100M or more, offer price $5 to $1,000. No SPACs, funds, REITs, direct listings or uplistings |
| Method | plain average of four forecasts: recent market average; that average times a multiplier for pricing below, within or above the range (8,614 IPOs, 1980 to 2019); a straight line on price revision; a Gaussian Process on price revision |
| Learns from | 156 deals, the last on 2026-11-19. The line and curve are refitted whenever a deal is added |
| Range shown | plus or minus 40 points, set so that 90% of past misses fall inside |
| Fingerprint | `f1f84060a030aee510e84bde547ad5b7223c240f02b705b4fd266e66cbc93a3b` when this card was written; the API and the page footer show the live one |

## Evidence

**The clean test.** The model and the pass rule were locked in
`configs/frozen_test_v3_gap.json`. Only then were the 67 IPOs of August 2025 to
May 2026 collected, and scored once. Verdict: **PASS**. R2 +0.16 (95% interval -0.11 to +0.34), rank correlation 0.50, average miss 19.8 points vs 20.4. The 90%
range held 60 of 67 times. Forecasts ran 7 points too high on average.

Read it with these in mind:

- The interval includes zero, and the average miss is barely better than
  guessing. The model ranks deals better than it sizes them.
- The locked model had learned from deals of June to November 2026, which came
  after the test deals. Trained only on deals before 15 August 2025, it scores
  R2 +0.06 (95% interval -0.38 to +0.31), rank correlation 0.49, average miss 20.6 points vs 20.4.
- The deals were public before the test. "Never used" is not "could not have
  been known".

The 67 deals then joined the training data. Since then:

- Walk-forward, 144 deals, each forecast made only from earlier deals: R2 +0.25 (95% interval +0.14 to +0.35), rank correlation 0.59, average miss 20.2 points vs 23.5.
- The 41 deals of June to November 2026 alone: R2 +0.27 (95% interval -0.17 to +0.54), rank correlation 0.58, average miss 17.4 points vs 22.4.
- Stress tests: passes 6 of 9.

- **Fail**: Does the forecast react if the VIX goes to 80? still no VIX input, but a hot IPO market moves it from +23% to +53%.
- **Fail**: Does stronger demand always mean a bigger forecast? slips by at most 2 points as demand rises, instead of 62.
- **Fail**: Does it beat a straight line on price revision alone? R2 +0.25 vs +0.21 for the line; 95% interval of the gap -0.09 to +0.32.
- Pass: Does the holdout result survive losing any single deal? 2026 R2 stays above zero for all 115; worst +0.23.
- Pass: Would a slightly different sample give the same model? 2026 R2 above zero in 98% of 200 refits; median +0.20.
- Pass: Does it survive small errors in the training returns? 2-point errors: 2026 R2 +0.25 in the worst 5% of runs.
- Pass: Does it work in a market regime it was not trained on? each period held out in turn; worst R2 +0.21.
- Pass: Is the holdout pass down to one deal? R2 +0.26 without Figma, +0.25 with it.
- Pass: Does its break risk beat quoting the average break rate? Brier 0.149 vs 0.187; AUC 0.77 on 30 breaks.

## Known weaknesses

1. The edge is small, and it is not proven better than a one-line rule on price
   revision.
2. It does not see the order book, the VIX, sector news or the company.
3. It understates manias: only two of the four methods scale with the market.
4. Price against the range comes from Renaissance Capital, which measures from
   the first range filed. The 48 deals before August 2025 use the last range
   before pricing. Scoring the seven test deals whose range moved the other way
   changes R2 from +0.16 to +0.17.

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
the model team cannot edit, and more than one test period. None of these can be done
from this repository.
