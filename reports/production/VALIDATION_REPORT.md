# Validation report: IPO first-day return model (gp6-v1-864fa0db-20261223T134817Z)

Generated 2026-12-23T13:48:40+00:00. Prepared by the model owner for independent review; it is not itself an independent validation. Every figure is read from saved result files.

## 1. Scope and purpose

Estimate the first-day return of a US operating-company IPO at the pricing call, as one input to the syndicate desk's pricing discussion. Decision support only: never an automatic price.

Supervisory frame: Federal Reserve, OCC and FDIC SR 26-2 (April 2026), which replaced SR 11-7, and PRA SS1/23 (effective May 2024). Sections 3 to 6 follow SR 26-2's three validation components.

## 2. Data

- 28 US IPOs, 2019 to March 2025: ABNB, DASH, SNOW, AFRM, BMBL, PATH, CPNG, HOOD, RIVN, MBLY, CRBG, TPG, ARM, CART, KVYO, BIRK, CAVA, RDDT, UBER, CHWY, PTON, DUOL, ONON, KVUE, AS, ALAB, VG, CRWV.
- Target: (first-day close - offer price) / offer price. Only a price bar dated on the first trading day is accepted; hand-entered closes override the data feed.
- Features built by `deal_features.compute_deal_features`, the same function the prediction service uses.
- Holdout: 20 US IPOs of at least $100M with first trades after the last training deal; selected by date and size only; exclusions logged in data/holdout/exclusions.csv.

## 3. Conceptual soundness

- Six features, each from published underpricing theory: price revision (partial adjustment), deal size (ex-ante uncertainty), tech (valuation uncertainty), VC backing (certification or grandstanding), share overhang, and VIX (market conditions).
- Gaussian Process chosen for 28 rows: few hyperparameters, an explicit noise term, per-feature relevance, and a predictive variance. Tested against OLS, Ridge, Lasso, ElasticNet and LightGBM.
- The GP on 14 and on about 32 features scored worse than on 6, so the 6-feature model was frozen.
- ARD result on the full sample: log_gross_proceeds 1e+03, is_tech 1e+03, vc_backed 3.01, share_overhang 1e+03, vix_level 1e+03, price_revision_pct 0.746.

## 4. Testing before use

| Test | Champion GP | Notes |
| --- | --- | --- |
| Leave-one-out Q2 | +0.449 | refit in the registry run |
| Permutation p (199 shuffles) | 0.005 | shuffled runs refit with 0 optimizer restarts (5 for the headline) |
| Walk-forward R2 | +0.231 | 16 forecasts, MAE 0.265 vs 0.300 |
| Bootstrap 95% CI of Q2 | -0.01 to +0.69 | touches zero |
| Q2 without the 3 largest returns | +0.110 | skill leans on big pops |
| Spearman / Kendall | 0.65 / 0.46 | |

Challenger results on the same tests:

| Model | LOO Q2 | Permutation p | Walk-forward R2 |
| --- | --- | --- | --- |
| OLS, 6 features | +0.161 | 0.005 | -0.354 |
| Ridge, full set | -0.197 | 0.095 | -0.632 |
| LightGBM, full set (control) | +0.470 | 0.005 | +0.411 |

LightGBM beat the champion on the training-sample tests. It was set up in advance as a control and is not promoted on those results: promotion needs its own frozen spec and fresh deals.

## 5. Outcomes analysis

Frozen holdout, scored once on 2026-11-20T12:29:28+00:00 under spec `864fa0dbf3b001a5...`:

- R2 vs training mean +0.289, bootstrap 95% CI +0.10 to +0.76.
- Spearman +0.79, one-sided p 1.6e-05.
- MAE 0.255 vs benchmark 0.360. Verdict: PASS.

The holdout was scored once on 2026-11-20 (see data/holdout/HOLDOUT_RESULT_v1.md). That working copy was lost; this file was regenerated on 2026-12-23 from the same frozen spec and the restored holdout files to confirm the result reproduces. Every metric matches the original to the reported precision.

Replay of the production monitor over the same deals (in memory, logs untouched):

- 90% interval coverage 90% on 20 deals.
- Domain levels: {'IN_DOMAIN': 13, 'CAUTION': 4, 'OUT_OF_DOMAIN': 3}.
- PSI vs training: log_gross_proceeds 4.46, is_tech 0.00, vc_backed 0.07, share_overhang 1.24, vix_level 0.52, price_revision_pct 0.41.
- Triggers: input drift on log_gross_proceeds: PSI 4.46 above 0.25 (permutation p 0.001); input drift on share_overhang: PSI 1.24 above 0.25 (permutation p 0.047). Watch: none.

## 6. Ongoing monitoring plan

| Check | Window | Rule |
| --- | --- | --- |
| R2 vs training mean | all scored deals, from 15 | below 0.0 -> REVIEW |
| Spearman | all scored deals, from 15 | rho <= 0 or one-sided p >= 0.05 -> REVIEW |
| 90% interval coverage | last 20 | below 80% -> REVIEW |
| Input drift (PSI, 4 bins) | last 20 | above 0.25 -> REVIEW; above 0.1 -> WATCH |
| Out-of-domain share | last 20 | above 30% -> REVIEW |
| Log integrity | whole log | broken hash chain -> BLOCKED |

Only a predicted deal logged before the first-trade cutoff counts. Escalation is automatic; returning to a usable status needs a named sign-off, and LIMITED or ACTIVE need someone other than the owner.

## 7. Limitations and compensating controls

| Limitation | Control |
| --- | --- |
| 28 training deals | SHADOW status until retrained on the licensed universe and independently validated |
| Single-source closes | Live outcomes need two named sources that agree within $0.01 |
| No order-book input | Stated on every output; blueprint adds it as the first data upgrade |
| Extrapolation to small deals | Domain check on every prediction |
| Pricing-curve assumption | Printed on every output; not a causal estimate |
| Hyperparameters fitted on 28 rows | Frozen spec; ARD length-scales not used for the domain check |

## 8. Reproduction

```
pip install -r requirements.txt
python -m src.holdout verify
python -m src.holdout score --holdout data/holdout/holdout_primary_20.csv
python -m src.production register
python -m src.production replay --holdout data/holdout/holdout_primary_20.csv
python -m src.production report
python -m pytest -q
```

## 9. Validator's findings

Left blank for the independent validator.
