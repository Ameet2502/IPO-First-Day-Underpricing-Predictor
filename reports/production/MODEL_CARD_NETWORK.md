# Model card: US second opinion (gated neural network)

**Status: ON TRIAL beside version 3.2.** Shown on the page as a second opinion. It sets nothing.

Four linear experts and a softmax gate that decides how much each counts for this deal and this market. Five copies, averaged. Weights in `artifacts/us_network.json`, 13 inputs, no hidden data.

| | |
| --- | --- |
| Learned from | 1,699 US operating-company IPOs of $100M or more, May 2000 to November 2026 |
| Data | github.com/sadiqmuhd/Prospectus-IPO-Predictor (IPOScoop, Nasdaq, Yahoo, first filing range from SEC EDGAR), plus the 108 newest deals in `data/fresh`. The first has no licence, so its rows are not here |
| Inputs | price against the range (5), size, price, venture backing, average pop of the last 30, 90 and 365 days, share of deals priced above range |

## Evidence

Benchmark: average first-day return of the previous 365 days.

| Period | Deals | Network: miss, R2 | One-line rule | Market average |
| --- | --- | --- | --- | --- |
| 2004 to 2018, where the design was chosen | 1,033 | 13.2 points, 0.43 | 14.8, 0.34 | 18.2 |
| 2019 to August 2025, never trained on when scored | 414 | 23.2 points, 0.30 (95% interval +0.24 to +0.38) | 24.8, 0.17 | 29.4 |
| Newest 108, August 2025 to November 2026 | 108 | 18.7 points | 18.3 | 22.6 |

- Against the one-line rule on 2019 to 2025 it removes 6% to 24% of the error. On the newest 108 it is level with the rule and with version 3.2 (19.2).
- The 2019 to 2025 deals were looked at several times while methods were compared, so those numbers are a little flattering.
- Also tried: reinforcement learning (a contextual bandit choosing a forecaster) was worse than a plain line; weights updated after every deal gave no clear gain; prospectus wording, sector, sector trend, foreign IPO markets and 1,677 foreign deals added nothing beyond chance.
- All good methods landed within about one point of each other. The limit is the information, not the method.
- The 90% range held 90% of the time walking forward from 2016.

## When it takes over

Only if it beats version 3.2 beyond chance on the first 40 qualifying IPOs from 28 December 2026 (`configs/frozen_test_second_models.json`, `python -m src.production second-test`).
