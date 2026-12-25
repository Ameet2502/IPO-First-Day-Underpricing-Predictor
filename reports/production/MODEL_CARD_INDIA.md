# Model card: India listing gain

**Status: SHADOW.** A student research model. Not independently validated.

| | |
| --- | --- |
| Predicts | opening gain on listing day, main-board IPOs on NSE and BSE |
| Subscription forecast | ridge line on seven inputs: average gain of the last 3 and 12 months of listings, issue size, QIB, NII and retail subscription, and whether QIB passed 50 times. Relearned after every listing; a listing counts half after 3 years |
| Grey-market forecast | the unofficial premium the day before listing, divided by the issue price, with nothing added |
| Learned from | 604 listings, 9 March 2012 to 8 October 2026, then every listing added since (`data/india/listings.csv`) |
| Data | compiled from Chittorgarh and InvestorGain in github.com/Aarti-panchal01/ipo-listing-predictor. No licence is stated, so only sums are kept here (`data/india/base.json`) |

## Evidence

Everything was chosen on listings up to 2023. January 2024 to October 2026 was then scored, each forecast using only earlier days.

| Forecast | Listings | Average miss | R2 | Rank correlation | 90% range held |
| --- | --- | --- | --- | --- | --- |
| Average of the last year | 290 | 20.4 points | 0 | | |
| Subscription | 290 | 17.3 | 0.32 (95% interval +0.08 to +0.45) | 0.73 | 90% |
| Grey-market price | 285 | 8.8 | 0.78 | 0.87 | 89% |

Read it with these in mind:

- The simple choice made in advance for subscription was a line refitted once a year. It scored R2 0.17. Relearning after every listing scored 0.32 to 0.33 and was picked after seeing that. The locked test below is what will settle it.
- Boosted trees, a gated neural network, a Gaussian process and an average of several were also tried. None did better than the line on 2024 to 2026 by more than chance.
- Nothing beat the plain grey-market premium by more than chance.
- One shared model for the US and India was no better for the US and worse for India, so they are separate.
- Checked against github.com/soul991/OPI: opening gains agree within 1 point on 89% of 507 listings, grey-market quotes within 5 points on 94% of 310.

**Newest listings.** The model was finished before the 38 main-board listings of 21 October to
24 December 2026 were collected. Forecast one day at a time: subscription missed by 8.9 points, the
grey-market price by 3.5 (37 listings), the year's average by 12.6. Both 90% ranges held every time.
It was a calm spell, so all misses are small, and with 38 listings the subscription gain could still
be chance (R2 0.44, 95% interval -0.40 to +0.74). Prices were checked across three public trackers
and subscription across two or more. No SME issues, REITs or InvITs.

## Weaknesses

1. Grey-market quotes are unregulated and can be manipulated. In the data 94% are from the day before listing, after applications have closed.
2. The subscription forecast overshoots on the hottest listings: when an early version forecast above 30%, the average was 53% and the outcome 36%.
3. Opening price only. SME issues are not covered.

## Next test, locked

`configs/frozen_test_second_models.json`: the first 40 main-board listings from 28 December 2026, every one added, scored once.
