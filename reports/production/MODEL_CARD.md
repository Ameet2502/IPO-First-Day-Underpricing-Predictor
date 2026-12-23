# Model card: IPO first-day return model (gp6-v1-864fa0db-20261223T134817Z)

Generated 2026-12-23T13:48:40+00:00 from saved results. Status: **SHADOW**.

## Identification

| Field | Value |
| --- | --- |
| Model id | `gp6-v1-864fa0db-20261223T134817Z` |
| Owner (developer) | Ameet Kumar Badhei |
| Independent validator | not yet assigned |
| Status | SHADOW |
| Frozen spec | `configs/frozen_spec_v1.json`, sha256 `864fa0dbf3b001a5...` |
| Training data | 28 US IPOs, sha256 `0c2d0346013119e7...` |
| Model artefact | sha256 `432865298881a0fb...` |
| Method | Gaussian Process regression, Matern 5/2 kernel with one length-scale per feature, white-noise term |
| Environment | python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0 |

## Intended use

Estimate the first-day return of a US operating-company IPO at the pricing call, as one input to the syndicate desk's pricing discussion. Decision support only: never an automatic price.

## Out of scope (the prediction service refuses these)

- Deal types: SPAC, CLOSED_END_FUND, REIT, UNIT_OFFER, DIRECT_LISTING, UPLISTING.
- Offer price below $5 or gross proceeds below $100M.
- Listings outside NASDAQ, NYSE, NYSE_AMERICAN.
- Any use before the offer price range is known (price revision is an input).
- Automatic pricing, allocation, or any trading decision.

## Inputs

| Feature | Learned ARD length-scale | Reading |
| --- | --- | --- |
| log_gross_proceeds | 1e+03 | switched off (at the upper bound) |
| is_tech | 1e+03 | switched off (at the upper bound) |
| vc_backed | 3.01 | used by the model |
| share_overhang | 1e+03 | switched off (at the upper bound) |
| vix_level | 1e+03 | switched off (at the upper bound) |
| price_revision_pct | 0.746 | used by the model |

## Headline performance

| Test | Result |
| --- | --- |
| Leave-one-out Q2 (28 deals) | +0.449 |
| Permutation test, 199 shuffles | p = 0.005 |
| Walk-forward R2 vs expanding mean, 16 forecasts | +0.231 |
| Frozen holdout R2 vs training mean, 20 deals | +0.289 (bootstrap 95% CI +0.10 to +0.76) |
| Frozen holdout Spearman | +0.79 (verdict PASS) |
| 90% interval half-width | +/-57 percentage points |

## Limitations that travel with every output

- 28 training deals, all large and well-covered: the sample most likely to be priced efficiently.
- First-day closes are single-source and hand-verified; three were corrected after a data bug.
- No order-book data: the desk's best demand signal is not an input.
- The pricing curve assumes the first-day close does not depend on where in the range the deal prices.
- Intervals are wide; the model ranks deals far better than it pins down any one return.
- Holdout deals ran smaller than the training set; the domain check flags this.

## Sign-off

| Role | Name | Date | Decision |
| --- | --- | --- | --- |
| Model owner | Ameet Kumar Badhei | | |
| Independent validator | | | |
| Model risk approver | | | |
