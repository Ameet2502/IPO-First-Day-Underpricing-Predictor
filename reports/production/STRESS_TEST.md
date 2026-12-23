# Stress test

Generated 2026-12-23T14:29:54+00:00. 3 of 9 tests passed. Pass rules were set after a first look at the model. Tests that use the 20 holdout deals are after the fact and do not replace the frozen test.

| Test | Pass rule | Result | Verdict |
| --- | --- | --- | --- |
| Market shock | forecast moves by at least 1 point | largest move 0.01 points | **FAIL** |
| Response to demand | forecast never falls as price revision rises from 0% to +40% | forecast peaks at +16% revision (+96%), then falls to +34% at +40% | **FAIL** |
| Against a one-line rule | 95% interval of the holdout R2 advantage is above zero | holdout R2 +0.29 for the GP, +0.34 for the line; average miss 26 vs 31 points | **FAIL** |
| Remove one training deal | holdout R2 stays above zero for all 28 removals | 3 of 28 removals push it to zero or below (UBER, CRBG, AFRM); worst -0.09 | **FAIL** |
| Refit on resampled deals | holdout R2 above zero in at least 90% of refits | above zero in 62% of 100 refits; median +0.04 | **FAIL** |
| Errors in closing prices | 5th percentile of holdout R2 above zero with 2-point errors | 2-point errors: R2 +0.27 in the worst 5% of runs; 5-point errors: -0.10 | pass |
| Unseen market regime | R2 above zero when each regime is held out | R2 -0.10 | **FAIL** |
| Without the biggest outlier | holdout R2 stays above zero without Figma | R2 +0.63 without Figma, +0.29 with it | pass |
| Below-offer closes | lower Brier score than the training break rate | Brier 0.102 vs 0.132; AUC 0.86 on 3 breaks | pass |

## What each result means

- **Market shock.** The model cannot see market stress. In a sell-off its forecast is simply wrong to rely on.
- **Response to demand.** Only two training deals were priced more than 20% above their range, so the curve slides back to the average. Do not trust it for deals priced far above range.
- **Against a one-line rule.** Split decision: the line wins on R2 and ranking, the GP on typical miss and in training. With 20 deals neither is proven better, so the simple rule runs beside the model.
- **Remove one training deal.** The fitted settings are unstable with 28 deals. More data matters more than a better model.
- **Refit on resampled deals.** Price revision is picked every time. Which other inputs switch on is mostly chance.
- **Errors in closing prices.** Rounding-size errors are harmless. Wrong-day prices are not, which is why closes need two sources.
- **Unseen market regime.** It does not transfer across regimes. Retrain, or stand down, when the market changes character.
- **Without the biggest outlier.** The pass does not depend on Figma; that deal hurts the score.
- **Below-offer closes.** Useful as a rough guide, but it rests on three broken deals.
