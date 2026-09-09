# IPO First-Day Underpricing Predictor

Predicts the direction and magnitude of IPO first-day underpricing
(`(close_day1 - offer_price) / offer_price`) from S-1 registration
statement text (risk factors, MD&A) combined with roadshow-period market
conditions and deal characteristics. Benchmarked against the predictors
established in the Loughran & Ritter IPO underpricing literature.

## Headline finding (read this first)

At n=28, no linear or kernel model tested here reliably beats a
naive baseline out of sample. Leave-one-out cross-validated Q2 (out-of-
sample R2) for the full feature set is modest-to-negative depending on
the random draw and data quality (full_Ridge: roughly -0.43 to +0.12
across runs; full_Lasso and full_ElasticNet stay negative even on the
healthiest run seen so far); only a 6-feature GPR-ARD baseline, scoped
down specifically because higher-dimensional GPR degenerates at this
sample size, clears a small positive Q2 (~0.04). **That is the actual
result, not a bug to be explained away**: with 28 hand-verified IPOs
spanning three market regimes, this is what a methodologically careful
pipeline can honestly extract, and it is reported as such rather than
tuned or cherry-picked into a better-looking number. The value of this
project is the discipline around that finding — LOOCV instead of a
meaningless train/test split, conformal prediction intervals instead of
a bare point forecast, a pre-registered regularization-sensitivity check
that confirms no alpha rescues the negative-Q2 models, and a caught-and-
fixed data-integrity bug (a silently-zeroing sentiment dictionary) that
is exactly the kind of thing that produces a fake positive result if it
goes unnoticed. See "Design decisions" in `src/model.py` and the git
history below for the full trail of what was tried, what was rejected,
and why.

## IMPORTANT — network constraint in this build environment

This project was built inside a sandboxed environment whose network access
is restricted to package registries (pypi/npm). It **cannot** reach
SEC EDGAR, FRED, or Yahoo/Stooq live. Every module below is written to hit
the real, public APIs and will run unmodified on a normal machine/laptop
with internet access. To prove the pipeline is correct end-to-end without
that access, `data/seed/` contains a manually curated seed dataset with
values pulled from memory/public reporting at build time — **every seed
number is a placeholder to be refreshed by actually running the live
fetchers** (`src/edgar_fetch.py`, `src/market_features.py`) before you rely
on results for anything real. Seed values are flagged `NEEDS_VERIFICATION`
in `data/seed/README_SEED.md`.

Practically: run `pip install -r requirements.txt`, then
`python src/run_pipeline.py --mode live` on a machine with normal internet
to pull real S-1 text and real market data. `--mode seed` (the default,
used in this sandbox) runs the identical feature engineering and modeling
code against the seed CSVs so you can inspect the pipeline's behavior
immediately.

## Why this sample of 28 IPOs (defend-in-interview version)

Sample selection is the first thing anyone in PE/VC or a quant seat will
push on with n=28, so the design choice needs to be defensible on its own
terms rather than "these were just convenient names." It should also be
said plainly, not just implied: 28 is not a sample size that supports a
confident causal or predictive claim about IPO pricing, full stop. Every
number downstream of this sample should be read as "what a careful
methodology can extract from a small, hand-verified dataset," not as
"here is a signal a trading desk could size a position on."

1. **Regime diversity is the point, not sector purity.** Loughran & Ritter's
   own work treats underpricing as a market-wide, regime-dependent
   phenomenon (the "hot issue market" effect) — pooling one sector in one
   year would remove the very variation the literature says matters most.
   The sample spans three IPO regimes: the 2020-2021 "hot" market
   (median first-day pops well above historical norms, VIX low-to-moderate
   but risk appetite very high), the 2022 "cold" market (Fed hiking cycle,
   VIX elevated, IPO volume collapsed), and the 2023-2024 partial recovery
   (mixed outcomes, several high-profile IPOs that broke issue price).
2. **Sector diversity controls for the obvious confound.** All software
   IPOs would let "tech" and "hot market" be indistinguishable. The sample
   spans enterprise SaaS/cloud (Snowflake, UiPath, Klaviyo, Rubrik),
   consumer internet/marketplace (Airbnb, DoorDash, Coupang, Bumble,
   Reddit, Instacart), fintech (Affirm, Robinhood), semiconductors/hardware
   (Arm, Astera Labs, Mobileye), industrials/EV (Rivian), financial
   services (TPG, Corebridge), and consumer retail/restaurant (Cava,
   Birkenstock).
3. **Outcome diversity is deliberate.** The sample includes large positive
   pops (Airbnb +113%, Cava +99%), a first-day price *decline* (Birkenstock
   ~-12%, Robinhood ~-8%), and a lot of the "normal" 5-30% underpricing the
   literature is actually about. A sample of all moonshots would make the
   regression trivial and the classification task degenerate (all one
   class).
4. **Every filing is large-cap enough to have clean, complete public data**
   — CRSP/Yahoo first-day prices, full S-1 text on EDGAR, and underwriter
   syndicate detail are all unambiguous. This is a real selection bias, not
   a minor caveat: nearly every company in this sample is one an informed
   generalist could name from memory (Airbnb, Uber, Snowflake, Reddit...).
   That is exactly the subset of IPOs most likely to already be efficiently
   priced — heavy analyst coverage, deep institutional demand, tightly
   run book-building — which means any signal found here may say more
   about "underpricing among famous, well-covered deals" than about IPO
   underpricing in general. A model that works on this sample has not been
   shown to work on the hundreds of smaller, less-covered IPOs it has
   never seen, and this project does not claim otherwise.

This framing — "I chose regime + sector + outcome variance over sector
purity, and here's why, and here's the resulting survivorship/selection
bias, and here's what that bias specifically does to the conclusions I can
draw" — is the answer to give when asked to defend the sample in an
interview. Naming the bias is not enough on its own; naming what it
distorts is the part that actually holds up under follow-up questions.

## Why these features, theoretically (not just "these numbers looked significant")

A model that reports a coefficient without a reason to have expected it
beforehand is a data-mining exercise wearing a finance costume. The
features here map onto specific, named mechanisms in the IPO literature,
not onto "these were on the S-1 and were easy to extract":

- **Price revision** (Hanley 1993 "partial adjustment") — underwriters
  don't fully adjust the offer price to information revealed during the
  roadshow, so a preliminary-range-to-final-price revision predicts
  first-day return by construction, not coincidence.
- **Underwriter reputation** (Carter & Manaster 1990) — higher-tier banks
  are theorized to certify quality and price more accurately, which cuts
  underpricing; using their 9-point rank rather than a raw dummy follows
  the literature's own instrument.
- **Information asymmetry between issuer and underwriter** (Baron 1982)
  motivates underwriters systematically underpricing to reduce their own
  marketing effort and risk — the theoretical reason underpricing exists
  at all, independent of any text feature.
- **The winner's curse** (Rock 1986) — underpricing compensates
  uninformed investors for adverse selection against better-informed
  ones; deals with more informational uncertainty (proxied here by
  Loughran-McDonald uncertainty/litigious language and readability
  scores) should, in theory, be underpriced more to attract uninformed
  demand. This is the specific theoretical claim the risk-factor
  sentiment/tone features are testing — not "text sentiment predicts
  stock returns" in some generic sense.

Framed this way, `riskfactors_lm_net_tone` showing up as the largest Lasso
coefficient is a theoretically motivated hypothesis with weak, fragile
empirical support at this sample size (see the robustness caveat below) —
not a novel discovery. That is a meaningfully different, more defensible
claim, and it is the one this project actually makes.

## Read this before any of the numbers below

Four disclosures that belong in the same breath as any result from this
project, because a reviewer who finds them on their own instead of being
told costs more credibility than the result itself is worth:

1. **The headline text-sentiment finding is not robust to 5 companies.**
   `riskfactors_lm_net_tone`'s correlation with day1_return is nominally
   significant across all 28 companies (Pearson r=-0.424, p=0.024), but
   drops to r=-0.236, p=0.277 — no longer significant — once the 5
   companies the model's own predictions miss by the most (PTON, ABNB,
   ALAB, AFRM, BMBL) are excluded. A single-ticker leave-one-out sweep is
   more stable (r stays between -0.47 and -0.326, sign never flips), so
   this isn't purely a one-document artifact, but a block of 5 companies
   accounts for most of the effect's apparent strength. Treat this
   feature as a plausible, theoretically motivated candidate (see above),
   not a confirmed finding.
2. **LOOCV performance does not transfer across market regimes.** Leaving
   out one company at a time (LOOCV) shows positive Q² for every full
   model. Leaving out one entire market regime at a time — a harder,
   more honest stand-in for out-of-time testing, see `model.py`'s
   `leave_one_regime_out_predict` — makes every model, including the
   baseline, go Q²-negative (full Ridge: +0.095 -> -0.686; baseline OLS:
   +0.034 -> -1.259). The LOOCV numbers describe interpolation within a
   market environment the model has partly seen; they say nothing about a
   genuinely new regime shift, and right now the honest answer to "would
   this generalize to the next unseen regime" is no.
3. **Nothing here is corrected for multiple comparisons.** This project
   reports results from six regression models, a 3-tier classifier, a
   cost-sensitive detector, an isolation forest, and 20 ranked Lasso
   coefficients, all computed from the same 28-row sample. With that many
   statistics drawn from one small sample, some of them will look
   significant by chance alone even if nothing here is real. No
   Bonferroni or FDR correction is applied anywhere in this codebase —
   every p-value and every "positive Q²" claim above should be read with
   that discount already applied mentally, not taken at face value.
4. **The two v13 additions do not both work, and the README says so
   below, not just in a comment.** The Underwriter Price Breach Model's
   calibrated probabilities do NOT beat a naive "always predict the base
   rate" baseline (Brier 0.260 vs. 0.168) and rank deals *worse* than
   random (ROC-AUC 0.371) on the live n=28 run — a real negative result,
   reported rather than hidden. The locally-adaptive prediction interval
   correctly widens for higher-volatility deals in direction (Spearman
   ρ = +0.31 between its `sigma_hat` and VIX level) but its *average*
   width ends up wider than the simpler constant-width interval's,
   because at this sample size the finite-sample conformal correction is
   dominated by whichever single company's volatility model most
   underestimates its own error. Both are shipped because a well-scoped,
   low-parameter methodology is worth testing and reporting honestly even
   when the answer is "doesn't help yet" — see "Models" below for the
   full detail on each.

## Pipeline stages

1. `src/edgar_fetch.py` — resolve ticker → CIK via SEC's
   `company_tickers.json`, find the S-1/F-1 (or S-1/A / F-1/A) filing via
   EDGAR full-text search, download and locally cache the filing text,
   extract the Risk Factors, MD&A, **and Use of Proceeds** sections
   (Use of Proceeds added to support the debt-repayment-vs-growth-capital
   signal described below).
2. `src/text_features.py` — NLP features from the extracted S-1 text:
   Loughran-McDonald finance-domain sentiment (positive/negative/
   uncertainty/litigious word ratios — the standard in accounting/finance
   text research, not generic VADER), readability (Gunning Fog,
   Flesch-Kincaid, average sentence length), boilerplate similarity
   (TF-IDF cosine similarity of the Risk Factors section against the
   contemporaneous cross-section of other sampled firms), a **raw** (not
   pre-reduced — see "Methodology fixes" below), **chunked and pooled**
   (see "Methodology fixes" — a real truncation bug found and fixed this
   pass) FinBERT sentence-embedding representation of the risk-factor
   text, and a **Use of Proceeds
   debt-vs-growth lean** — a transparent keyword-count classifier
   (`repay`/`redeem`/`credit facility`/`dividend to sponsor` vs.
   `R&D`/`working capital`/`general corporate purposes`/`expand`) meant to
   separate PE-sponsor carve-outs funding debt paydown (e.g. Corebridge,
   Birkenstock) from growth companies funding operations.
3. `src/market_features.py` — VIX level and 30-day change as of the
   roadshow window (FRED series `VIXCLS`, Yahoo `^VIX` fallback), a
   population-level "hot issue market" index (`population_ipo_count_90d`
   — the **true** trailing-90-day count of Form 424B4 filings across all
   of EDGAR, via SEC's full-text search API, replacing the earlier
   in-sample-only proxy), an in-sample sector-heat feature kept alongside
   it as a disclosed narrower alternative, and first-day return computation
   from daily OHLC data (Stooq primary, Yahoo Finance fallback).
4. `src/deal_features.py` — deal size (gross proceeds), underwriter
   reputation tier (Carter-Manaster/Loughran-Ritter 9-point underwriter
   rank), insider retention and share overhang, VC-backing, prior-year
   revenue growth, **price revision** (`(offer_price - filing_range_midpoint)
   / filing_range_midpoint` — the Hanley (1993) / Bradley & Jordan (2002)
   partial-adjustment predictor, sourced from each S-1/A cover page's
   preliminary filing range), and **primary vs. secondary share split**
   (`secondary_share_pct` — what fraction of the offering was existing
   holders cashing out rather than the company raising fresh capital).
5. `src/build_dataset.py` — merges everything into one feature matrix,
   `data/processed/ipo_dataset.csv`, then runs
   `assert_point_in_time_integrity` before writing it — see "Methodology
   fixes" below.
6. `src/discover_ipo_candidates.py` — a standalone scaling tool (not part
   of the main `--mode seed`/`--mode live` pipeline) that queries EDGAR's
   full-text search for every Form 424B4 in a date range and resolves
   tickers, to help grow the sample past n=28. See "Scaling past n=28"
   below — it produces a candidate list for manual review, not an
   auto-populated dataset.
7. `src/model.py` — see "Methodology fixes" and "Models" below.

## Methodology fixes (institutional-review pass)

An earlier draft of this project had real methodological bugs, caught in
review and fixed here:

- **PCA-on-embeddings leakage.** The original pipeline reduced the 768-dim
  FinBERT embedding to 16 dimensions via a single PCA fit on all 18 rows
  *before* the leave-one-out split — so each held-out row's own embedding
  value partly determined the axes it was later projected onto. Fixed: PCA
  is now fit fresh inside each LOOCV fold, on the training rows only, via a
  `ColumnTransformer`-based pipeline (`model.py`'s
  `_embedding_pca_pipeline`); `text_features.py` now returns raw embeddings
  and defers all dimensionality reduction to model-fitting time. A
  regression test (`test_embedding_pca_is_refit_per_fold_not_shared_across_holdout`)
  proves two different LOOCV folds produce different PCA components.
- **p ≫ n and classical adjusted R².** With 17 rows per LOOCV training
  fold and 30+ raw features, adjusted R² (which requires `n - p - 1 > 0`)
  is mathematically undefined for the "full" models — it is only reported,
  correctly, for the 6-feature baseline (`in-sample adjusted R² = 0.564`
  on the current sample). For the full models, cross-validated R² ("Q²",
  computed from the actual LOOCV out-of-fold predictions) is reported
  instead, alongside Spearman rank correlation (less sensitive than
  Pearson to outliers like AFRM +144.8% / ABNB +131.3%).
- **LightGBM replaced as the headline "full" model.** Tree ensembles are
  prone to memorizing idiosyncratic splits at p ≫ n. Ridge, Lasso, and
  ElasticNet — which stay well-posed under L1/L2 regularization even when
  the feature count exceeds the training-fold size — are now the headline
  comparison, sharing the exact same fold-safe feature pipeline as
  LightGBM (kept only as an explicitly-labeled negative control for the
  p ≫ n discussion, so any underperformance is a real finding, not a
  dimensionality artifact from an unfair feature-count mismatch).
- **FinBERT embedding truncation (real bug, found this pass, not a
  stylistic choice).** `SentenceTransformer.encode()` silently truncates
  input to the model's `max_seq_length` (512 tokens for FinBERT/BERT-base)
  with no warning. This dataset's Risk Factors sections run a median of
  ~9,600 words (~12,500 tokens) — so historically only about **4–8% of a
  typical filing**, and **under 1% of the longest one** (CRWV, 52,545
  words), was ever actually being embedded; the rest silently fell off the
  end. Fixed in `text_features.py`: each document is now split into
  overlapping ~380-word windows sized to the model's real token budget,
  each window is embedded separately, and the per-document representation
  is mean+max pooled across all its windows (768 → 1536 raw dims,
  transparently absorbed by the existing per-fold PCA step — see above).
  This fix could not be run end-to-end in the sandbox used to write it (no
  internet access to HuggingFace there); it is verified by running the
  live pipeline in the same Colab environment used for every other change
  in this project.
- **Silent Loughran-McDonald dictionary parse failure (real bug, found on
  a live run, not anticipated in advance).** `load_lm_dictionary()` reads
  `data/raw/loughran_mcdonald_master_dict.csv` and matches its rows'
  `Negative`/`Positive`/`Uncertainty`/`Litigious` columns to build the
  sentiment word sets. On one live Colab run, that file existed and was
  read with **zero exceptions raised** — but produced a dictionary with
  **0 negative AND 0 positive words**, while still reporting itself as the
  real, trusted dictionary (`is_fallback=False`). Every `riskfactors_lm_*`
  sentiment percentage column downstream (negative/positive/uncertainty/
  litigious %, net tone) came out **uniformly 0.0 for all 28 companies**,
  silently discarding this project's own repeatedly-flagged headline
  feature with no visible sign anything was wrong (only `lm_word_count`,
  a plain word count unrelated to the dictionary, stayed nonzero — which
  is what made this catchable at all). Root cause: `row.get("Negative",
  0)` returns its `0` default for a missing key instead of raising, so if
  the actual CSV's category columns aren't named *exactly*
  `Negative`/`Positive`/`Uncertainty`/`Litigious` (a different dictionary
  release, a re-export with renamed or lowercased headers), parsing
  "succeeds" with every word uncategorized rather than failing loudly.
  Fixed: `load_lm_dictionary()` now treats "0 neg AND 0 pos" as a **failed
  parse**, not a successful one — a genuine LM Master Dictionary always has
  on the order of ~2,300 negative / ~350 positive words (Loughran &
  McDonald 2011), so 0/0 is never legitimate. It now falls back to the
  small illustrative word list with `is_fallback` correctly set to `True`,
  and logs an explicit error naming the actual column headers found in the
  file, so a header mismatch is diagnosable instead of silent. Two
  regression tests
  (`test_load_lm_dictionary_falls_back_when_real_file_has_zero_categorized_words`,
  `test_load_lm_dictionary_accepts_correctly_named_columns`) lock in both
  the failure-detection and the still-working happy path. **Confirmed, not
  just suspected, as a material contributor** to the Q²-negative full-model
  runs documented in `model.py` DESIGN DECISIONS point 10: a later run on
  the exact same underlying draw (identical embeddings, deal features, and
  day1_return — verified column-by-column; only the 10 LM sentiment columns
  differed at all) came in with a correctly-parsed dictionary, and
  full_Ridge's Q² recovered from **-0.429 to +0.116** — a full return to
  healthy positive territory, isolated to fixing this one bug. Lasso
  (-0.737 → -0.538) and ElasticNet (-0.992 → -0.327) improved substantially
  but stayed Q²-negative even with the dictionary fixed — that remainder is
  the ordinary small-n L1 instability point 10 documents, genuinely
  separate from this bug rather than explained away by it. Net lesson for
  reading any future run: check `riskfactors_lm_is_fallback_dict` AND that
  the LM percentage columns actually vary across companies before treating
  a Q²-negative full-Ridge run as pure small-sample noise — it may be this
  fixable data bug instead, as it was here.
- **Point-in-time / look-ahead-bias regression guard.**
  `sector_heat_ipo_count_90d` is the one feature in this pipeline computed
  from the sample's own cross-section (every other market feature is
  pulled from an external time series already filtered to the pricing
  date). `assert_point_in_time_integrity` (`build_dataset.py`) now
  independently recomputes that count directly from the dataset's own
  `ipo_date` column and raises a fatal `LookaheadBiasError` if it doesn't
  match exactly — proving, not just asserting by convention, that no
  company's heat feature ever used another company's outcome from on or
  after its own pricing date. This was investigation, not a bug fix: the
  existing date-filtering logic in `market_features.py` was checked line
  by line and confirmed already correct; this guard exists so a future
  change to that filter (`<=` where it should be `<`, say) fails loudly
  instead of silently leaking.

## Models (`src/model.py`)

1. **Percentage-return regression** — baseline OLS (Loughran-Ritter-style
   6-feature model, now including price revision) vs. full Ridge / Lasso /
   ElasticNet vs. LightGBM (negative control), all via LOOCV, reported with
   MAE, RMSE, Pearson r, Spearman ρ, and Q².
2. **Money left on the table** — `(day1_close - offer_price) * shares_offered`,
   the dollar-denominated target underwriting syndicates actually track
   (weights large deals more than a percentage-return target does),
   regressed the same way.
3. **Leave-one-regime-out validation** — a deliberately harder, more
   honest stand-in for out-of-time testing. LOOCV above only proves a
   model isn't memorizing individual training rows; every held-out
   company is still scored by a model trained on other companies from
   its OWN market regime, so it says nothing about whether the model
   would work in a genuinely new regime it has never seen. This instead
   holds out an entire regime (all of `hot_2020_2021`, say) and predicts
   it from a model trained on every other regime. On the live n=28 run
   this is much worse than LOOCV: full Ridge's Q² goes from +0.095
   (LOOCV) to **-0.686** (leave-one-regime-out); baseline OLS goes from
   +0.034 to **-1.259**. That gap is reported explicitly rather than
   buried, because it is the honest answer to "would this have worked on
   IPOs from a market environment the model had never priced through" —
   and the answer, right now, is no. Per-regime breakdown is also
   reported, flagged wherever a regime has too few companies (<8) to
   trust its own number in isolation.
4. **Distribution-free prediction intervals** (`loocv_conformal_intervals`)
   — a point estimate alone is not what a risk desk wants; a calibrated
   interval with a stated failure rate is. Reuses the LOOCV residuals
   already computed for the Q² numbers above to build a leave-one-out
   residual-quantile interval per company (the standard finite-sample
   split-conformal correction, not a plain empirical quantile), rather
   than pulling in an external conformal-prediction library for a
   technique this simple to implement from infrastructure already in this
   codebase. On the live n=28 run, a nominal 90% interval for full Ridge
   achieves ~96% empirical coverage — checked empirically, not asserted —
   with an average width of roughly **±100 percentage points** of
   day1_return. That width is itself the honest finding: this model can
   bound the tails, not pin down a specific IPO's return. Coverage is
   also stress-tested under regime-based (not row-based) calibration —
   the harder version of the same exchangeability question raised by
   leave-one-regime-out above — and reported as an empirical result, not
   a "mathematically guaranteed" one, precisely because this project has
   already shown that assumption is fragile across regimes.
5. **Locally-adaptive (heteroskedastic) prediction intervals**
   (`loocv_locally_adaptive_conformal_intervals`) — an upgrade to item 4
   above: instead of one constant half-width for every deal, the
   non-conformity score is normalized by a per-company estimated local
   volatility `sigma_hat` (a small nested-LOO linear model predicting
   `log|residual|` from VIX level, log gross proceeds, and underwriter
   rank — 3 coefficients on 27 rows, deliberately tiny). This preserves
   the exact same finite-sample coverage guarantee while letting
   high-VIX / large-deal / low-tier-underwriter companies get wider
   intervals than stable ones — verified via a Spearman correlation
   between `sigma_hat` and VIX level (**+0.31** on the live run), not
   just assumed. **Reported honestly, not oversold**: an early version
   without a safeguard produced implausible ±25-point half-widths for
   whichever single company held the sample's most extreme VIX or
   underwriter-rank value (a pure OLS-extrapolation artifact of excluding
   that company's own anchor point from its own nested fit); clipping the
   auxiliary model's prediction to the range of the other 27 companies'
   own observed volatility fixed that. Even after the fix, this
   interval's *average* width (~5.6) is still wider than the
   constant-width version's (~2.1), because at n=28 the finite-sample
   correction needs close to the maximum calibration score, so whichever
   single company's local-volatility model most underestimates its own
   error inflates every other company's interval too — a real, disclosed
   limitation of this technique at small n, not a coding defect. The
   direction of the upgrade is correct; the constant-width interval is
   probably the more robust one to actually use at this sample size.
6. **Underwriter Price Breach Model ("Greenshoe Risk")**
   (`loocv_breach_probability`) — a dedicated LOOCV logistic regression
   outputting a calibrated probability that a deal's offer price breaks
   (`day1_return < 0`), graded with Brier score and **log-loss** (two
   different proper scoring rules for whether the probabilities themselves
   are honest — log-loss penalizes a confident *wrong* probability far
   more harshly than Brier score does) and ROC-AUC (do they rank broken
   deals above healthy ones) — a different question from the hard yes/no
   flag in item 11 below. Deliberately uses an **unweighted** logistic
   regression (unlike the abandoned classifier in item 11's history),
   since class weighting would distort exactly what these scoring rules
   measure. **Honest result**: on the live n=28 run this does **not** beat
   the naive "always predict the sample base rate" baseline on Brier score
   (0.260 vs. 0.168), log-loss (1.535 vs. 0.520), *or* ROC-AUC (0.371 —
   *worse* than random ranking). Reported plainly rather than hidden: a
   calibrated-probability breach model is not yet a genuine no-signal-vs-
   signal question this sample can answer either way. A more heavily
   engineered version of this same classifier —
   `LogisticRegression(penalty='l2')` wrapped in
   `CalibratedClassifierCV(method='isotonic')`, as suggested by an
   external upgrade spec — was tested and **rejected**, not shipped: with
   only 6 positive cases in the full sample, isotonic calibration's own
   internal cross-validation leaves as few as 1–2 positive examples per
   internal fold, and this made every metric *worse* (ROC-AUC 0.371 →
   0.197, log-loss 1.09 vs. ~0.52 naive) rather than merely adding noise —
   isotonic calibration is a monotonic transform of a classifier's own
   scores and cannot manufacture ranking signal that isn't there, and
   `CalibratedClassifierCV`'s internal ensembling of per-fold base-model
   refits is a different, less stable predictor than the single classifier
   it was meant to calibrate. See `model.py`'s DESIGN DECISIONS point 9 for
   the full writeup.
7. **Gaussian Process Regression with Automatic Relevance Determination
   (ARD)** (`gpr_ard_factory` / `loocv_predict_gpr`) — a
   `Matern(nu=2.5) + WhiteKernel` kernel with one length-scale per input
   dimension, fit via marginal-likelihood optimization, reported as an
   **additional** comparison alongside item 1's models, not a replacement
   for full Ridge. **Deliberately scoped to the 6 baseline features only**
   — this was decided by testing, not assumption: the same GP tried on 14
   features (baseline + extra deal/text features, no embeddings) got
   *worse* (Q² dropped to -0.164), and tried on the full ~32-dimensional
   PCA-compressed feature space Ridge uses, it was worse still (Q² -0.075
   vs. full Ridge's +0.095) *and* its predictive standard deviation
   collapsed to a narrow, nearly-constant band (0.38–0.43 across all 28
   companies) — the same p≫n overfitting failure mode this project already
   documents for LightGBM (item 1) and blown-up PCA dimensionality,
   showing up inside a kernel's hyperparameters instead of a tree's splits
   or a linear model's coefficients. At 6 features, LOOCV Q² = 0.039 (it
   does not beat full Ridge, and barely edges out baseline OLS), but the
   learned kernel shows genuine, working ARD feature selection: 4 of 6
   length-scales hit their upper bound (effectively "irrelevant" —
   `vix_level`, `log_gross_proceeds`, `is_tech`, `share_overhang`) while
   `vc_backed` and `price_revision_pct` get small, finite length-scales —
   independently landing on `price_revision_pct`, the strongest classical
   predictor in this project's own theoretical-grounding section (Hanley
   1993).
8. **GP-native locally-adaptive prediction intervals**
   (`gpr_native_locally_adaptive_conformal_intervals`) — the same
   normalized-conformal-score technique as item 5, but sourcing
   `sigma_hat` directly from the item-7 GP's own `return_std=True` output
   instead of a separate nested-LOO auxiliary regression — one model
   producing both the mean and the uncertainty. Verified genuinely
   heteroskedastic on the live run: Spearman ρ between `sigma_hat` and VIX
   level = **+0.41** (higher-VIX deals get wider intervals, as intended).
9. **Stress-testing / scenario engine** (`stress_test_deal`) — re-scores
   one deal (real or hypothetical) under a macro-feature shock and
   reports how the predicted return, its 90% interval, *and* its breach
   probability all move. This is the one function in `model.py` that
   legitimately refits on the full sample rather than per-LOOCV-fold
   (scoring a genuinely new hypothetical deal has no leakage concern — it
   was never in any training fold to begin with). Both the point estimate
   and the interval width move under stress, reusing the same
   `sigma_hat` machinery as item 5: a deal shocked toward higher VIX gets
   a *wider* interval, not just a shifted center. Only `vix_level` and
   `vix_30d_change` can be shocked — the only two features in this
   dataset that are genuinely collected "macro" features; a "delta SPY
   5-day return" shock (seen in some IPO-stress-testing writeups) is
   refused with a clear error rather than faked, since this dataset has
   no broad-market-return feature at all — adding a real SPY fetch is
   legitimate future work, not something to fabricate a plausible-looking
   number for.
10. **3-tier return classification** — `broken` (<0%) / `normal` (0–50%) /
    `extreme_pop` (>50%), replacing the original binary sign classifier
    (15 positive / 3 negative — a base rate so skewed accuracy alone was
    misleading). Evaluated by macro F1, per-class precision/recall, and a
    confusion matrix.
11. **Cost-sensitive broken-deal detector** — flags a deal as "predicted
    broken" from the sign of the full Ridge regression's LOOCV prediction,
    using a threshold picked via a second, nested layer of leave-one-out
    CV that minimizes a 5x-missed-break-vs-1x-false-alarm cost function
    (never looking at the label of the company it's currently scoring).
    This replaced an earlier stand-alone class-weighted logistic regression
    (`class_weight={0:1, 1:5}` on the 6 baseline features), which was tried
    first and consistently scored 0% recall AND 0% precision — verified to
    be a genuine no-signal result at this sample size, not a bug, since its
    LOOCV probabilities for the real broken deals never crossed 0.5 even
    after being handed the full feature set. The regression-sign approach
    catches 4 of 6 actual broken deals with 1 false alarm on the n=28 live
    run (recall=0.67, precision=0.80) by reusing the regression model's
    already-demonstrated real signal instead of fitting a fresh, data-starved
    classifier.
12. **Isolation Forest anomaly detection** — unsupervised, fold-safe
    detection of deals whose fundamentals alone (no return data) diverge
    from the sample's typical profile, checked against actual broken deals
    as a sanity signal rather than a labeled classifier.
13. **Lasso-coefficient feature importance** on the full sample, reported as
    interpretive only (not a causal or out-of-sample-validated ranking).
14. **Regularization-sensitivity diagnostic** (`regularization_alpha_sensitivity`)
    — sweeps a small, pre-registered alpha grid for Ridge/Lasso/ElasticNet
    (5 values each) and reports the best LOOCV Q² found and whether *any*
    alpha in that range crossed into positive territory, **purely as a
    diagnostic** — it never feeds back into the fixed alpha item 1's
    headline numbers are computed with (see item 1 / `model.py` DESIGN
    DECISIONS point 3 for why per-run alpha selection is rejected as
    leakage). This exists because a real live run surfaced a case worth
    telling apart from "the fixed alpha is wrong": on one draw, full
    Ridge/Lasso/ElasticNet all went sharply Q²-negative (-0.43 / -0.74 /
    -0.99), and sweeping alpha showed **no value in the grid crossed into
    positive Q²** for any of the three models (Ridge's best was still
    -0.10, at alpha=20) — even the 24 non-embedding features alone were
    already Q²-negative that day. That rules out "bad alpha choice" as the
    explanation; it's the already-documented small-n instability (item 1)
    being larger than usual on that specific data draw, not a new bug, and
    not something re-tuning would have fixed.
15. **Broken-deal-detector dependency note** — item 9's cost-sensitive
    detector has no model of its own; it thresholds full Ridge's LOOCV
    *sign* by construction, so its recall/precision on any given run is
    mechanically tied to how full Ridge did that run. On the same
    Q²-negative live draw above, the detector's recall collapsed to 0%
    because 5 of the 6 truly broken deals got a **positive**-sign Ridge
    prediction that run (the worst: predicted +1.06 vs. an actual -0.21).
    The report now prints an explicit note whenever full Ridge's Q² is
    negative, so a collapse here reads as the same shared cause as item
    14 above, not a second, independent problem.

## What "accuracy" can and cannot mean here

With n=28, a claimed test-set accuracy number is still close to
meaningless (one flipped fold moves Q² by several points) and reporting
one without saying so is a bigger red flag than not having a headline
number at all. The deliverable is: leave-one-out predicted vs actual for
every IPO, leave-one-regime-out predicted vs actual (a harder, more
honest stand-in for out-of-time testing — see "Read this before any of
the numbers below" above), error analysis on the largest misses, feature
importance with an explicit robustness check on the largest coefficient,
and an explicit discussion of where the NLP/price-revision/proceeds
signal adds anything beyond the classical predictors — framed as a pilot
study whose pipeline is built to scale to the full EDGAR universe of S-1
filings if given real time for hand-verification. That framing is honest
and is also the stronger interview answer.

## Scaling past n=28

`src/discover_ipo_candidates.py` queries EDGAR's full-text search for
every Form 424B4 in a date range, resolves each filer's ticker (parsed
directly from EDGAR's own display name, which survives later delistings/
ticker changes better than joining against today's live ticker map), and
separates true IPO-pricing filings from follow-on/shelf offerings, to
build a candidate list for growing the sample:

```
python -m src.discover_ipo_candidates --start 2020-01-01 --end 2024-12-31 \
    --out data/raw/ipo_candidates.csv
```

A real run of this tool (2019–2025, 4062 raw Form 424B4 hits) surfaced a
finding worth flagging explicitly: 657 CIKs filed 424B4 more than once —
one filer 25 times — because Form 424B4 is used identically for a brand
new IPO and for a routine follow-on/shelf offering by a company that has
been public for years (e.g. American BriVision/ABVC Biopharma, BioLargo,
CHF Solutions). Nothing in the search index itself tells these apart. The
fix: `resolve_ipo_pricing_filings()` looks up each company's S-1/F-1 IPO
registration statement (the same `find_s1_filing()` lookup already used to
source the current 28-company sample) and keeps only the one 424B4 filed
closest after it as `is_likely_ipo_pricing=True`; everything else for that
CIK is a later follow-on, not a new issuance. This adds one EDGAR call per
unique company, so it's the slow step (tens of minutes at ~1,700+
companies) — pass `--skip-ipo-pricing-check` to skip it if you just want
raw candidates fast, but the output will then mix follow-ons in with real
IPOs.

## Version history

`git log` is the source of truth for what changed and why — each commit
message documents the empirical justification for that change (what was
tested, what the numbers were, what was rejected and why), not just a
one-line summary. Briefly:

- **Baseline** — S-1 text/market/deal feature pipeline, Ridge/Lasso/
  ElasticNet + GBM regression, LOOCV, conformal intervals, cost-sensitive
  broken-deal detector, breach-probability model.
- **v15** — added a 6-feature GPR-ARD baseline + GP-native conformal
  intervals, scoped down from a literal "replace Ridge" request after
  empirical testing showed GPR degrades at higher dimensionality.
- **v16** — regularization-sensitivity diagnostic (is any alpha rescuing
  a negative-Q2 model? empirically no, on the draw tested) and made the
  broken-deal detector's mechanical dependency on full_Ridge's sign
  explicit.
- **v17** — found and fixed a real, previously-unknown bug: the
  Loughran-McDonald sentiment dictionary silently parsed to zero
  categorized words while still reporting itself as valid.
- **v18** — added per-document progress/ETA logging to the FinBERT
  embedding step, which previously ran ~40+ minutes with zero console
  output and was mistaken for a hang.
- **v19** — used two live-run datasets that differed in only the 10 LM
  sentiment columns to confirm, not just suspect, the v17 fix's causal
  impact on full_Ridge's Q2 (-0.429 → +0.116 on the same draw).

This deliberately stops short of an auto-populated dataset. Offer price,
filing range, primary/secondary share split, shares outstanding, lead
underwriters, VC-backing, and prior-year revenue growth are cover-page /
cap-table figures with no clean structured API (this is exactly why the
academic literature has historically relied on hand-collected datasets
like Jay Ritter's) — they require a human (or a carefully spot-checked
LLM pass) reading the actual filing, the same way the current 28-company
sample was built. Auto-filling these from a heuristic risks silently
reintroducing the kind of error this project already caught once (CPNG's
`shares_offered` was wrong in an earlier draft until corrected against the
actual 424B4 cover page). Treat the script's output as a shortlist to
triage and hand-verify, not a ready-to-use dataset.

### A lower-provenance starting point: `data/raw/ipo_candidates_manual_shortlist.csv`

The build environment this pipeline was written in cannot reach SEC EDGAR
at all (see "network constraint" at the top of this README), so
`discover_ipo_candidates.py` could not actually be run there to produce a
real EDGAR-sourced candidate list. As a stopgap, `data/raw/
ipo_candidates_manual_shortlist.csv` is a short, hand-picked list of 8 real,
well-known, publicly documented IPOs chosen specifically to strengthen the
three regimes the leave-one-regime-out output already flags as too thin to
trust (`pre_covid_2019`, n=3; `cold_2022`, n=3; `hot_2020_2021_late`, n=1)
plus `reopening_2025` (n=2): Beyond Meat and Zoom (2019), Bausch + Lomb and
Credo Technology (2022), GitLab and SentinelOne (late 2021), Circle Internet
Group and Figma (2025).

**This is a strictly WEAKER starting point than the script's own output,
not a substitute for it**: every ticker, date, sector, and stated rationale
is training-data recall, not a verified EDGAR hit, and the two 2025 names
in particular are close to the edge of what can be recalled confidently.
Treat every row as `NEEDS_VERIFICATION` in the strongest sense — confirm
each company actually filed the registration statement type this pipeline
expects, on approximately the stated date, before doing any further work
on it. Once `discover_ipo_candidates.py` can actually reach EDGAR (i.e. on
a normal machine with internet access), running it properly and
cross-checking these 8 names against its real output is strictly better
than trusting this file on its own — this file only exists to give a
running start on the *regime-balancing* research question ("which specific
gaps would most improve the leave-one-regime-out numbers") while that
proper run isn't available.
