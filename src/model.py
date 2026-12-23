"""
Modeling stage: predict IPO first-day underpricing -- magnitude (percentage
and dollar), a 3-tier return-regime classification, and an unsupervised
anomaly-detection view of "broken" deals. Evaluated with LEAVE-ONE-OUT
cross-validation throughout (n=28 still rules out any train/test split with
a meaningful test set -- LOOCV is the standard, least-bad choice at this
sample size, and even then every number below should be read as
"directionally informative," not "statistically significant").

WHAT'S MODELED
  A) Baseline (Loughran-Ritter / Hanley-style): log gross proceeds,
     tech-sector dummy, VC-backed dummy, share overhang, roadshow-window VIX
     level, and price_revision_pct -- the Hanley (1993) "partial adjustment"
     predictor (% move from the preliminary filing-range midpoint to the
     final offer price).
  B) Full NLP + quant: baseline features plus Loughran-McDonald sentiment/
     readability/boilerplate features, PCA-compressed FinBERT embeddings
     (fit per LOOCV fold, never on the full sample), and deal-structure
     features (underwriter rank, insider retention, secondary-share pct,
     use-of-proceeds debt/growth lean, sector heat, VIX change). Compared
     across Ridge, Lasso, ElasticNet (headline) and LightGBM (documented
     negative comparison -- see DESIGN DECISIONS below).

Targets:
  - day1_return: percentage first-day return (the primary target).
  - money_left_on_table_usd: (day1_close - offer_price) * shares_offered,
    the dollar-denominated version underwriting syndicates actually track;
    weights large deals more heavily than the percentage target does.
  - return_tier: broken (<0%) / normal (0-50%) / extreme_pop (>50%), a
    3-class reformulation of the original binary sign classifier, which
    was undermined by severe class imbalance.
  - a derived binary "broken deal" flag, handled by a dedicated
    cost-sensitive detector rather than the 3-tier classifier above (see
    DESIGN DECISIONS, point 4).

Output: predictions.csv, feature_importance_full_sample.csv, and a printed
comparison table across everything above.

DESIGN DECISIONS (kept here, not scattered as patch notes, because a future
reader needs the reasoning as much as the code)

1. PCA is fit INSIDE each LOOCV fold, never on the full sample. FinBERT
   embeddings are kept raw in the dataset (see text_features.py); PCA lives
   in a per-fold ColumnTransformer (`_embedding_pca_pipeline`) that is
   refit from scratch on only the training rows of each fold. Fitting PCA
   once on the full sample before splitting would let each held-out row's
   own embedding help determine the component axes it's later scored
   against -- a real form of leakage this project deliberately avoids.

2. LightGBM is a documented NEGATIVE COMPARISON, not a headline model. At
   p >> n (even after PCA compression, effective feature count still
   exceeds a single LOOCV training fold's size), a tree ensemble has
   negative classical degrees of freedom and is prone to memorizing
   idiosyncratic splits regardless of regularization depth. It's kept
   specifically to show that outcome, fed the same fold-safe
   PCA-compressed feature space as the linear models so its (frequently
   stronger-looking) Q2 is a real finding about tree ensembles at small n,
   not a trivial dimensionality artifact.

3. Ridge/Lasso/ElasticNet alpha values are FIXED CONSTANTS, not tuned by
   an automated search on the current sample. This was tested and
   rejected, not simply skipped:
     - Per-outer-fold nested CV (GridSearchCV/RidgeCV/LassoCV/ElasticNetCV
       as the inner step of each LOOCV training fold) is the
       textbook-correct way to tune without leakage, but at n_train=27 the
       inner CV's own alpha selection is itself high-variance and does NOT
       track true held-out Q2 well -- it picked the most-regularized alpha
       in the grid on 25-27 of 28 outer folds, yet that choice scored
       WORSE than the fixed alphas below (Ridge Q2 dropped to 0.03-0.09
       depending on inner-CV scheme; Lasso/ElasticNet went Q2-negative).
     - A direct sweep of fixed alphas against the exact LOOCV Q2 being
       reported shows real sensitivity (Ridge's Q2 ranges roughly -0.18 to
       +0.20 across a plausible grid), but adopting whichever alpha looks
       best on that sweep would be a manual version of the same leakage
       nested CV exists to prevent -- picking a hyperparameter using the
       same n=28 draw the headline number is computed on.
   Net effect: the fixed alphas below are not provably optimal, but no
   principled search has beaten them yet, and the honest reading of the
   Q2 numbers is "positive, in a volatile neighborhood" rather than a
   precise estimate. Revisit once n is large enough for inner-CV folds to
   stop being dominated by noise.

4. The cost-sensitive "broken deal" detector reuses the full Ridge
   regression's prediction rather than fitting its own classifier. A
   stand-alone class-weighted logistic regression was tried first (5x
   penalty on missed breaks, `class_weight={0: 1, 1: 5}`) and consistently
   scored 0% recall AND 0% precision, on both the 6 baseline features and
   the full feature set -- its predicted probabilities for every actual
   broken deal never crossed 0.5, while several unrelated healthy deals'
   did. That's a genuine no-signal result at this sample size (a rare
   class, 6 of 28 rows, has nothing left to fit a fresh model on), not a
   bug to patch. `nested_threshold_broken_detector` instead thresholds the
   sign of the full Ridge model's LOOCV prediction -- which already has
   demonstrated real out-of-sample signal -- using a cutoff chosen by a
   SECOND, nested layer of leave-one-out CV so no company's own label ever
   influences the threshold used to classify it. On the pre-v21 target
   this showed recall=0.67, precision=0.80; on the corrected first-day
   closes it catches 1 of 6 broken deals with 6 false alarms (recall 0.17,
   precision 0.14). Under its own 5:1 cost that totals 31, worse than
   flagging every deal (22) or none (30): a documented negative result,
   not a usable detector.

5. LOOCV Q2 is reported as the headline metric, but it is NOT an
   out-of-time test, and this project does not pretend otherwise. LOOCV
   only proves a model isn't purely memorizing individual training rows --
   every held-out company is still evaluated by a model trained on
   companies from EVERY market regime it belongs to, including its own.
   `leave_one_regime_out_predict` runs the harder, more honest version:
   holding out an entire regime (all of hot_2020_2021, say) and predicting
   it from a model that has never seen ANY company from that regime. On
   the corrected v21 data this is much worse than LOOCV -- full Ridge Q2
   goes from -0.197 (LOOCV) to -1.483 (leave-one-regime-out); baseline OLS
   goes from +0.161 to -0.691. That's a real, disclosed finding, not a bug:
   it means the LOOCV numbers describe "can this model interpolate within
   a market environment it has already partly seen," not "would this have
   worked on a genuinely new IPO market regime." Both numbers are reported
   in the output below -- the gap between them is exactly the honest
   caveat a live trading or pricing use case would need before trusting
   this model on the next unseen regime shift.

6. Prediction intervals, not just point estimates, via
   `loocv_conformal_intervals`. A single predicted return is close to
   useless to a risk desk, which cares about the tail, not the mean. This
   reuses the LOOCV residuals already computed for the headline Q2 numbers
   to build a distribution-free interval per company (leave-one-out
   residual-quantile method, with the standard finite-sample split-
   conformal correction), rather than pulling in an external conformal
   prediction library for a technique this simple to implement directly
   from infrastructure the project already has. Empirical coverage is
   checked against the nominal target, not just asserted -- on the live
   n=28 run, a nominal 90% interval achieves ~96% empirical coverage
   (conservative, as expected from a small, discrete sample) with an
   average width of about +/-100 percentage points of day1_return. That
   width is itself an honest finding: it says this model cannot pin down
   a specific IPO's return precisely enough for capital allocation, only
   widely enough to rule out extreme scenarios. Coverage is also checked
   under regime-based (not row-based) calibration -- the harder test of
   whether the interval's validity survives the same regime-shift problem
   documented in point 5 -- and is reported as an empirical result, not
   claimed as a guarantee, precisely because point 5 already shows this
   dataset's exchangeability assumption is fragile across regimes.

7. Locally-adaptive conformal intervals AND the breach-probability model
   both estimate a small, low-parameter auxiliary quantity from a HANDFUL
   of features, not a new capacity increase on the main regression:
     - `loocv_variance_estimates` fits log|residual| ~ {vix_level,
       log_gross_proceeds, underwriter_rank} (3 coefficients on 27
       training rows per nested-LOO fold) to get a per-company local
       volatility estimate sigma_hat_i, then normalizes the conformal
       non-conformity score by it (s_i = |y_i - y_hat_i| / sigma_hat_i,
       standard "locally weighted" conformal prediction -- Papadopoulos
       et al. 2008, Lei et al. 2018). This preserves the exact same
       finite-sample coverage guarantee as the constant-width interval in
       point 6 while letting high-VIX / large-proceeds / low-tier-
       underwriter deals get a wider interval than stable ones -- verified
       via the sigma_hat-vs-VIX Spearman correlation reported alongside
       it, not just assumed from the model's construction. Predicted
       log-sigma is clipped to the range of the OTHER 27 companies' own
       observed log-residuals (see `loocv_variance_estimates`) -- an early
       unclipped version produced +/-25-26 half-widths for whichever
       company held the sample's single most extreme VIX or underwriter-
       rank value, a pure OLS-extrapolation artifact of excluding that
       company's own anchor point from its own nested fit.
       HONEST RESULT, not swept under the rug: even after that fix, the
       locally-adaptive interval's AVERAGE width (~5.6) is still notably
       WIDER than the constant-width interval's (~2.07), and while the
       qualitative "high-VIX deals get wider intervals" direction is real
       (positive Spearman rho), the magnitude is dominated by a single
       small-sample effect -- at n=28 the finite-sample conformal
       correction needs close to the MAXIMUM order statistic of the
       calibration scores (ceil(28*0.9)=26th of 27), so whichever ONE
       company's variance model most underestimates its own true error
       (KVYO, on the live run: sigma_hat predicted a stable deal, the
       actual residual said otherwise) sets a large normalized score that
       then multiplies every OTHER company's sigma_hat when that quantile
       is applied. This is a known, intrinsic weakness of normalized/
       locally-weighted conformal prediction at small calibration-set
       sizes, not a coding defect -- and the honest conclusion is "the
       DIRECTION of this upgrade is correct, but at n=28 the constant-
       width interval in point 6 is probably the more ROBUST one to
       actually use," reported plainly rather than presenting the fancier
       method as a strict improvement just because it is more
       sophisticated.
     - The breach-probability model (`loocv_breach_probability`) answers a
       DIFFERENT question than the point-4 cost-sensitive detector: not
       "flag yes/no" but "what calibrated probability," graded with Brier
       score (are the probabilities themselves honest) and ROC-AUC (do
       they rank broken deals above healthy ones), reported next to the
       naive "always predict the base rate" Brier score so a reader can
       see directly whether it beats that trivial floor. It deliberately
       uses an UNWEIGHTED logistic regression (unlike the abandoned
       class-weighted classifier in point 4) because class weighting would
       distort exactly what Brier score is measuring -- see
       `breach_probability_logit_factory`'s docstring.

8. The stress-testing / scenario engine (`stress_test_deal`) is the one
   place in this file that legitimately refits on the FULL sample rather
   than per-LOOCV-fold: scoring a genuinely new hypothetical deal has no
   leakage concern, because that deal was never part of any training fold
   to begin with (see `fit_full_sample_context`). Both the predicted
   return AND its interval width move under a shock -- a shock toward
   higher VIX widens the interval too, via the same sigma_hat machinery as
   point 7, refit on the full sample -- because a stress test that only
   shifts the point estimate while holding uncertainty fixed would
   understate exactly the thing a stress test exists to surface. Only
   `vix_level` and `vix_30d_change` can be shocked, because those are the
   only two features in this dataset that are actually a "macro shock" in
   the ordinary sense and are genuinely collected; a "delta SPY 5-day
   return" shock (as seen in some IPO stress-testing writeups) is REFUSED
   with a clear error rather than faked, since this dataset has no broad-
   market-return feature at all -- adding one is legitimate future work
   (a real fetch in market_features.py), not something to fabricate a
   plausible-looking number for here.

9. Gaussian Process Regression with ARD (`gpr_ard_factory` /
   `loocv_predict_gpr`) is scoped to the 6 BASELINE_FEATURES ONLY, never to
   the full 792-raw / ~32-PCA-compressed feature space Ridge uses -- and
   this was decided by testing both, not by assumption. A Matern(nu=2.5) +
   WhiteKernel GP with per-dimension ARD length-scales was tried on three
   feature sets before shipping:
     - 6 baseline features: LOOCV Q2 = 0.039, and the learned kernel
       (`kernel_` after a full-sample fit) assigns 4 of 6 length-scales to
       their upper bound (1e3, i.e. "irrelevant" -- vix_level,
       log_gross_proceeds, is_tech, share_overhang) and small, finite
       length-scales only to vc_backed (2.5) and price_revision_pct (0.6)
       -- genuine, working ARD feature selection, and it independently
       lands on price_revision_pct, the strongest classical predictor in
       this project's own theoretical grounding section (Hanley 1993).
     (These tests ran on the pre-v21 target; see point 11.)
     - 14 features (baseline + FULL_EXTRA_FEATURES, no embeddings): Q2
       DROPPED to -0.164 -- adding features made the same GP markedly
       worse, the opposite of what more information should do if ARD were
       reliably identifying and down-weighting the added noise.
     - Full feature set (~32 dims after the same 8-component PCA Ridge
       uses): Q2 = -0.075, clearly worse than full Ridge's +0.095, AND the
       returned predictive std collapsed to a narrow, nearly constant band
       (0.379-0.433 across all 28 companies) -- the WhiteKernel absorbing
       essentially everything, i.e. NOT the "automatically learns to
       ignore useless features via infinite length-scales" behavior in
       theory, because marginal-likelihood optimization over roughly as
       many hyperparameters (32 length-scales + 2 kernel-variance terms)
       as training points (27) is itself an underdetermined, overfitting-
       prone fit -- the exact same p>>n failure mode this project already
       documents for LightGBM (point 2) and blown-up PCA dimensionality,
       just showing up inside a kernel's hyperparameters instead of a
       tree's splits or a linear model's coefficients.
   Net effect: GPR-ARD is a genuine, working addition at LOW dimensionality
   (6 features) -- it does NOT beat full Ridge's Q2 (and on this run its
   Q2 = 0.039 also trails plain baseline OLS's 0.034 only slightly, i.e. it
   is not adding much predictive power over the simplest possible model
   either), but it provides native, verifiably heteroskedastic uncertainty
   (Spearman rho = +0.41 between its predictive std and VIX level in the
   shipped LOOCV run, matching the direction of
   point 7's auxiliary variance model) from ONE model fit rather than a
   separate auxiliary regression. It is reported as an additional,
   honestly-scoped comparison alongside baseline OLS and full Ridge/Lasso/
   ElasticNet/LightGBM -- not as a replacement for any of them.

   `gpr_native_locally_adaptive_conformal_intervals` reuses this GP's own
   `return_std=True` output as sigma_hat, instead of the separate nested-
   LOO auxiliary linear model in point 7 -- a cleaner design in principle
   (one model producing both the mean and the uncertainty), but it is
   built on the 6-feature GPR specifically, since that is the only variant
   whose uncertainty was verified to be non-degenerate.

   A calibrated breach-probability classifier
   (`LogisticRegression(penalty="l2")` wrapped in
   `CalibratedClassifierCV(method="isotonic")`, nested inside the outer
   LOOCV loop) was also tested and REJECTED, not shipped. With only 6
   positive cases in the full n=28 sample, isotonic calibration's own
   internal cross-validation (needed to fit the calibration map on data
   held out from the base classifier) leaves as few as 1-2 positive
   examples per internal fold -- and empirically this did not merely add
   noise, it made things WORSE on every metric that matters (pre-v21
   target; the plain model scores ROC-AUC 0.318 on corrected data): ROC-AUC fell
   from the already-poor 0.371 (plain unweighted logistic regression, see
   point 7) to 0.197 (further below the random-chance 0.5 line), and
   log-loss came back at 1.09 versus about 0.52 for the trivial "always
   predict the sample base rate" strategy. Isotonic calibration is a
   monotonic transform of a classifier's OWN scores WITHIN one fit; it
   cannot manufacture ranking signal that was not there to begin with, and
   `CalibratedClassifierCV`'s internal ensembling of multiple base-
   classifier refits (one per internal fold) is a different, less stable
   predictor than the single classifier it was asked to calibrate -- which
   is consistent with why it got worse rather than merely staying flat.
   The unweighted logistic regression from point 7 remains the shipped
   breach-probability model; log-loss was added to its reported metrics
   (a second proper scoring rule, alongside Brier score) since it is a
   legitimate, cheap addition independent of the calibration-wrapper
   question.

10. Two follow-up findings from live-data draws AFTER points 1-9 shipped,
    investigated because they looked like new regressions but turned out to
    be the SAME already-documented instability showing up more sharply on
    a harder draw, not new bugs. (Every number in this point comes from
    pre-v21 runs on the partly wrong first-day target; point 11 has the
    corrected results.)

    - On one live n=28 run, full_Ridge/Lasso/ElasticNet all went sharply
      Q2-negative (-0.429 / -0.737 / -0.992) while baseline OLS stayed
      mildly positive (+0.034) and LightGBM stayed solidly positive
      (+0.289). The natural first suspicion -- "the fixed alpha (point 3)
      is miscalibrated for this data" -- was tested directly, not assumed:
      `regularization_alpha_sensitivity` sweeps a pre-registered alpha grid
      per model (Ridge: 1/2/5/10/20, Lasso & ElasticNet: 0.01/0.02/0.05/
      0.1/0.5) as a DIAGNOSTIC ONLY (never fed back into which alpha the
      headline numbers use -- doing that would be exactly the leakage
      point 3 already rejects). On this draw, EVERY alpha in EVERY grid
      stayed Q2-negative (Ridge's best was -0.095 at alpha=20; Lasso's
      best was -0.162 at alpha=0.5; ElasticNet's best was -0.305 at
      alpha=0.5). That rules out "wrong alpha" as the explanation -- no
      alpha in a sane range would have helped that day. Even the 24
      non-embedding "other" features alone (no PCA'd embedding block at
      all) were already Q2-negative for all three penalized models on
      this draw, so the embedding block is not the sole driver either.
      This is the point-3 instability being real and, on some draws,
      larger in magnitude than the earlier-documented -0.18-to-+0.20
      range -- not a new failure mode, and not fixable by re-tuning.
    - On that same run, the cost-sensitive broken-deal detector's recall
      collapsed (to 0%, vs. 67% on a better draw). Inspecting the actual
      per-company full_Ridge LOOCV predictions explained it directly: 5 of
      the 6 truly broken deals that run got a POSITIVE-sign Ridge
      prediction (PTON was the worst: predicted +1.063 vs. an actual
      -0.207), so no threshold on Ridge's sign can catch them without
      flagging most of the sample as broken. Since this detector has no
      model of its own -- it thresholds full_Ridge's sign by design (point
      4) -- its quality is MECHANICALLY tied to full_Ridge's Q2 on
      whatever run it's called from; a bad day for full_Ridge is
      necessarily a bad day for this detector too. `results[
      'cost_sensitive_broken_detector']` now carries `full_Ridge_q2_this_
      run` and a boolean flag, and the printed report adds an explicit
      note when full_Ridge's Q2 is negative, so a reader doesn't mistake
      one shared cause for two independent problems.

    ADDENDUM, found investigating this further with the actual uploaded
    dataset from that run: `riskfactors_lm_is_fallback_dict` was False
    for every row (i.e. the pipeline believed it had the real Loughran-
    McDonald dictionary), yet EVERY riskfactors_lm_* sentiment column
    (negative/positive/uncertainty/litigious pct, net tone) was exactly
    0.0 for all 28 companies. That is a separate, real bug in
    `text_features.load_lm_dictionary()` -- a malformed/mismatched CSV
    parsed to zero categorized words while still reporting itself as a
    legitimate real dictionary (see README's "Methodology fixes" section
    for the full writeup and the fix).

    CONFIRMED, not just suspected -- a later run on the SAME underlying
    draw (identical day1_return, identical embeddings, identical deal/
    market features -- verified column-by-column, only the 10 LM sentiment
    columns differed at all) came in with a correctly-parsed dictionary
    (real, nonzero negative/positive word matches). The controlled
    before/after:
        model            broken-LM run    fixed-LM run (same draw otherwise)
        full_Ridge Q2        -0.429            +0.116
        full_Lasso Q2        -0.737            -0.538
        full_ElasticNet Q2   -0.992            -0.327
        broken-detector recall  0.000            0.167
    full_Ridge fully recovered to a healthy positive Q2 -- the LM bug was
    a real, material, and now CAUSALLY ISOLATED contributor to that run's
    collapse, not merely a coincidental correlate. Lasso and ElasticNet
    improved substantially but stayed Q2-negative even with a correctly-
    loaded dictionary -- that remainder is the ordinary small-n L1
    instability point 10 documents, genuinely separate from the LM bug,
    not explained away by it. Net lesson: always check `riskfactors_lm_
    is_fallback_dict` AND that the LM percentage columns actually vary
    across companies before trusting a Q2-negative full-Ridge run as pure
    small-sample noise -- it may be a fixable data bug instead, as it was
    here.

11. v21: THE TARGET ITSELF WAS PARTLY WRONG BEFORE THIS POINT, so every
    number in points 1-10 that came from a live run predates the fix.
    Free daily price history (Yahoo, used when Stooq blocked requests)
    does not start on the IPO day for many tickers, and
    market_features.first_day_return used to take the first bar on or
    after the IPO date, so 21 of 28 "first-day" closes were really from a
    later day (Airbnb $157.30 vs. its real $144.71 close; Robinhood +45%
    vs. -8%). Fix: only a bar dated on the IPO date is accepted, and a
    hand-entered first-day close in deal_characteristics.csv takes
    priority (build_dataset.apply_verified_day1_closes, also applied in
    --mode model). On the corrected target the picture changes: the 6
    baseline features carry the signal (GPR-ARD LOOCV Q2 +0.45, OLS
    +0.161), the full text-heavy Ridge falls to -0.197, and LightGBM,
    documented in point 2 as a negative control, posts the highest LOOCV
    Q2 (+0.470) and also passes the permutation and walk-forward tests in
    evaluation.py. Point 2's expectation (trees memorise at small n) did
    not hold for this heavily constrained tree model on this data. It
    stays labelled a control rather than being promoted to headline,
    because promoting whichever model scored best after seeing the scores
    is exactly the selection bias point 3 rejects.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Feature configuration
# --------------------------------------------------------------------------

BASELINE_FEATURES = [
    "log_gross_proceeds",
    "is_tech",
    "vc_backed",
    "share_overhang",
    "vix_level",
    "price_revision_pct",
]

TEXT_FEATURE_PREFIXES = (
    "riskfactors_lm_", "riskfactors_gunning_fog",
    "riskfactors_flesch_kincaid_grade", "riskfactors_avg_sentence_length",
    "boilerplate_similarity", "emb_",
)

FULL_EXTRA_FEATURES = [
    "underwriter_rank",
    "insider_retention_pct",
    "is_foreign_private_issuer",
    "population_ipo_count_90d",   # true SEC-EDGAR-wide 424B4 count
    "sector_heat_avg_return_90d", # in-sample proxy -- see report Section 7.3
    "vix_30d_change",
    "secondary_share_pct",
    "proceeds_debt_funding_lean", # Use of Proceeds lean: debt repayment vs. growth capital
]

# PCA components the raw embedding block is compressed to, INSIDE each
# LOOCV fold (never on the full sample -- see DESIGN DECISIONS point 1).
# Capped at n_train-2 wherever actually used.
EMBEDDING_PCA_COMPONENTS = 8

# Pre-registered alpha grids for the regularization-sensitivity DIAGNOSTIC
# (see DESIGN DECISIONS point 10 and `regularization_alpha_sensitivity`).
# These are NOT candidates the pipeline ever selects from -- see point 3 for
# why per-run alpha selection is rejected. They exist purely to report, for
# THIS run's specific data draw, whether any alpha in a sane pre-registered
# range would have crossed into positive LOOCV Q2 -- a live, per-run
# extension of the historical alpha-sensitivity sweep point 3 already
# documents. Kept short (5 points each) to bound the added runtime.
RIDGE_ALPHA_SENSITIVITY_GRID = [1.0, 2.0, 5.0, 10.0, 20.0]
LASSO_ALPHA_SENSITIVITY_GRID = [0.01, 0.02, 0.05, 0.1, 0.5]
ELASTICNET_ALPHA_SENSITIVITY_GRID = [0.01, 0.02, 0.05, 0.1, 0.5]

# Cost-sensitive broken-deal detector: relative cost of a missed break vs.
# a false alarm, and the threshold grid the nested search sweeps.
BROKEN_DETECTOR_FN_COST = 5.0
BROKEN_DETECTOR_FP_COST = 1.0
BROKEN_DETECTOR_THRESHOLD_GRID = np.linspace(-0.3, 0.3, 61)


# --------------------------------------------------------------------------
# Data prep
# --------------------------------------------------------------------------

def _add_tech_dummy(df: pd.DataFrame) -> pd.DataFrame:
    tech_sectors = {"Enterprise SaaS / Cloud", "Semiconductors / Hardware"}
    df = df.copy()
    df["is_tech"] = df["sector"].isin(tech_sectors).astype(int)
    df["vc_backed"] = df["vc_backed"].astype(int)
    df["is_foreign_private_issuer"] = df["is_foreign_private_issuer"].astype(int)
    return df


def _add_derived_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["money_left_on_table_usd"] = (
        (df["day1_close"] - df["offer_price"]) * df["shares_offered"]
        if "shares_offered" in df.columns else np.nan
    )

    def _tier(r):
        if r < 0:
            return "broken"
        if r > 0.5:
            return "extreme_pop"
        return "normal"

    df["return_tier"] = df["day1_return"].apply(_tier)
    return df


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(PROCESSED / "ipo_dataset.csv")
    df = _add_tech_dummy(df)
    df = _add_derived_targets(df)
    return df


def full_feature_columns(df: pd.DataFrame) -> list[str]:
    text_cols = [
        c for c in df.columns
        if c.startswith(TEXT_FEATURE_PREFIXES)
        and df[c].dtype != bool
        and c != "riskfactors_lm_is_fallback_dict"
    ]
    return BASELINE_FEATURES + FULL_EXTRA_FEATURES + text_cols


def _embedding_and_other_columns(cols: list[str]) -> tuple[list[str], list[str]]:
    emb_cols = [c for c in cols if c.startswith("emb_")]
    other_cols = [c for c in cols if not c.startswith("emb_")]
    return emb_cols, other_cols


def _clean_X(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    X = df[cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))
    # A column missing for EVERY row (e.g. population_ipo_count_90d in
    # offline --mode seed, which needs a live SEC EDGAR query) has a NaN
    # median too -- fall back to 0 so the model still runs.
    return X.fillna(0.0)


# --------------------------------------------------------------------------
# LOOCV harness
# --------------------------------------------------------------------------

def loocv_predict(X: pd.DataFrame, y: pd.Series, estimator_factory, proba: bool = False) -> np.ndarray:
    loo = LeaveOneOut()
    if proba:
        preds = np.zeros((len(y), len(np.unique(y))))
    else:
        preds = np.zeros(len(y))
    for train_idx, test_idx in loo.split(X):
        model = estimator_factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        if proba:
            p = model.predict_proba(X.iloc[test_idx])
            # Align columns to the full class set in case a fold's training
            # data happened to be missing a class (possible with a rare
            # 3rd class at this sample size).
            for j, cls in enumerate(model.classes_):
                col = list(np.unique(y)).index(cls)
                preds[test_idx, col] = p[:, j]
        else:
            preds[test_idx] = model.predict(X.iloc[test_idx])
    return preds


def loocv_regression(X, y, estimator_factory):
    """Alias kept for readability at call sites that are regressions."""
    return loocv_predict(X, y, estimator_factory, proba=False)


def leave_one_regime_out_predict(X: pd.DataFrame, y: pd.Series, regimes: np.ndarray, estimator_factory) -> np.ndarray:
    """Holds out an entire market REGIME at a time (e.g. all of
    hot_2020_2021) rather than one company at a time. This is the honest
    stand-in for out-of-time validation this project doesn't otherwise
    have: LOOCV only proves a model isn't purely memorizing individual
    training rows, it says nothing about whether a model fit partly on one
    market regime still works in a regime it has never seen. Predicting a
    held-out regime from the others is a much harder, more realistic test
    of "would this have worked on IPOs from a market environment this
    model never trained on."

    Every row in a given regime is predicted by a model trained on every
    OTHER regime only -- no row ever leaks into its own regime's training
    fold, and (unlike LOOCV) no row from the SAME regime as the test row
    leaks in either, which is the whole point.

    This is deliberately kept separate from `results['regression']`
    rather than blended into it -- see DESIGN DECISIONS point 5. Read the
    per-regime breakdown with real caution: several regimes in this
    sample have 1-3 companies, so a single company's miss can swing that
    regime's own MAE enormously. The two regimes large enough to say
    anything at all (hot_2020_2021, n=10; recovery_2023_2024, n=9) are
    the ones worth actually trusting."""
    preds = np.full(len(y), np.nan)
    for r in np.unique(regimes):
        test_idx = np.where(regimes == r)[0]
        train_idx = np.where(regimes != r)[0]
        model = estimator_factory()
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = model.predict(X.iloc[test_idx])
    return preds


def loocv_predict_gpr(X: pd.DataFrame, y: pd.Series, estimator_factory) -> tuple[np.ndarray, np.ndarray]:
    """LOOCV harness for a Gaussian Process Regressor pipeline -- like
    `loocv_predict`, but a plain `pipeline.predict(X_test)` throws away the
    one thing a GP offers beyond a point estimate: its native posterior
    predictive standard deviation. `Pipeline.predict()` doesn't forward a
    `return_std` kwarg to its final step, so each fold manually pushes the
    held-out row through every step EXCEPT the last (`pipeline[:-1].
    transform(...)`, i.e. just the StandardScaler here) and then calls the
    fitted GaussianProcessRegressor's own `.predict(..., return_std=True)`
    directly. Returns (point predictions, predictive std) -- both out of
    fold, same discipline as every other LOOCV function in this file: no
    held-out company's own value ever contributes to its own fold's fit."""
    loo = LeaveOneOut()
    n = len(y)
    preds = np.zeros(n)
    sigmas = np.zeros(n)
    for train_idx, test_idx in loo.split(X):
        pipe = estimator_factory()
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        X_test_transformed = pipe[:-1].transform(X.iloc[test_idx])
        gpr = pipe[-1]
        mean, std = gpr.predict(X_test_transformed, return_std=True)
        preds[test_idx] = mean
        sigmas[test_idx] = std
    return preds, sigmas


# --------------------------------------------------------------------------
# Distribution-free prediction intervals (see DESIGN DECISIONS point 6)
# --------------------------------------------------------------------------

def loocv_conformal_intervals(
    y: np.ndarray, pred_loocv: np.ndarray, alpha: float = 0.10,
    calibration_groups: np.ndarray | None = None,
) -> dict:
    """Distribution-free prediction intervals built from LOOCV residuals --
    a point estimate is not what a risk desk actually wants; a calibrated
    interval with a stated failure rate is. This is deliberately NOT a
    from-scratch reimplementation of a named method (jackknife+, CV+) --
    it's the simpler leave-one-out residual-quantile interval, chosen
    because it reuses `pred_loocv` (already computed for the headline
    Q2 numbers) directly rather than requiring every LOO model to also be
    evaluated at a new test point. Coverage is verified empirically below,
    not just asserted.

    For each company i: the calibration set is |residual| for every OTHER
    company (optionally restricted to `calibration_groups` != that
    company's own group, to test coverage under a harder, non-exchangeable
    calibration set -- see the regime-shift discussion below). The
    (1-alpha) finite-sample-corrected quantile of that calibration set
    (using the standard split-conformal correction, ceil((m+1)(1-alpha))/m
    rather than a plain empirical quantile) sets the half-width of company
    i's interval around its own LOOCV point prediction. No company's own
    residual ever contributes to its own interval.

    THE HONEST CAVEAT, not a footnote: conformal-style coverage guarantees
    require the calibration residuals and the test residual to be
    exchangeable. This project has already shown that assumption is
    questionable here -- `leave_one_regime_out_predict` demonstrates the
    model's error distribution is NOT stable across market regimes (LOOCV
    Q2 -0.197 vs. leave-one-regime-out Q2 -1.483 for full Ridge, v23). So
    "mathematically guaranteed" coverage is the wrong way to describe
    these intervals for a genuinely new IPO in an unseen regime; "coverage
    verified empirically to hold on this sample, under an assumption this
    project has independently shown to be fragile" is the honest framing.
    Pass `calibration_groups=df['regime']` to calibrate each company's
    interval from OTHER regimes only -- the harsher, more honest stress
    test of whether coverage survives when exchangeability is stretched.
    """
    residuals = np.abs(y - pred_loocv)
    n = len(y)
    lower = np.zeros(n)
    upper = np.zeros(n)
    half_width = np.zeros(n)
    for i in range(n):
        if calibration_groups is not None:
            cal = residuals[calibration_groups != calibration_groups[i]]
        else:
            cal = np.delete(residuals, i)
        m = len(cal)
        # The split-conformal half-width is the k-th smallest calibration
        # score, k = ceil((m+1)(1-alpha)). `inverted_cdf` at level k/m
        # returns exactly that order statistic. FIXED in v24: up to v23 this
        # used method="higher", which indexes at q*(m-1) and so returned the
        # (k+1)-th smallest (the maximum, for m=27, alpha=0.10), making every
        # interval one order statistic too wide (GP mean +/-0.69 instead of
        # +/-0.56; LOO coverage 96% instead of 93%). Same fix in the three
        # other conformal functions below.
        q_level = min(1.0, np.ceil((m + 1) * (1 - alpha)) / m)
        q = float(np.quantile(cal, q_level, method="inverted_cdf"))
        lower[i] = pred_loocv[i] - q
        upper[i] = pred_loocv[i] + q
        half_width[i] = q
    covered = (y >= lower) & (y <= upper)
    return {
        "alpha": alpha,
        "nominal_coverage": 1 - alpha,
        "empirical_coverage": float(np.mean(covered)),
        "avg_interval_width": float(np.mean(upper - lower)),
        "lower": lower, "upper": upper, "half_width": half_width, "covered": covered,
    }


def loocv_variance_estimates(residuals_abs: np.ndarray, variance_features: pd.DataFrame) -> np.ndarray:
    """Estimates a per-company local scale sigma_hat_i for locally-adaptive
    conformal prediction, WITHOUT letting company i's own residual
    contribute to its own sigma estimate -- the same nested-LOO discipline
    `nested_threshold_broken_detector` already uses for the same reason.

    A small linear model (log|residual| ~ variance_features, e.g. VIX
    level, log gross proceeds, underwriter rank) is fit on the OTHER 27
    companies for each held-out company, then used to predict that
    company's own sigma_hat. This is intentionally a tiny, low-parameter
    model (3-4 coefficients on 27 training rows) -- nothing like the
    792-feature main regression -- because the question it answers
    ("is this a high- or low-volatility deal") needs far less capacity
    than predicting the return itself, and keeping it simple is what
    makes it trustworthy at this sample size rather than another
    p>>n risk.

    log-space is used (not raw |residual|) so the model can't predict a
    negative scale, and predictions are floored to a small positive
    number to avoid division blowups for a company whose model happens
    to place it in a very low-residual neighborhood.

    CLIPPED TO THE OBSERVED RANGE, and this was found necessary by testing,
    not added defensively up front: an early version without clipping
    produced wildly implausible half-widths (+/-25-26 return-points, vs.
    ~2 for the constant-width interval) for exactly the one or two
    companies holding the sample's most EXTREME value of a variance
    feature (e.g. the single highest-VIX deal, the single lowest-
    underwriter-rank deal) -- because excluding that company from its own
    nested fit, by construction, also removes the one training point that
    would have anchored the OLS line near its own feature value, so the
    fit extrapolates. Predicted log-sigma is therefore clipped to
    [min, max] of the OTHER 27 companies' own observed log-residuals:
    inferring a company is MORE extreme than every actual volatility level
    ever observed in the sample is not a defensible extrapolation, only
    interpolating within that observed range is.
    """
    log_resid = np.log(np.maximum(residuals_abs, 1e-4))
    n = len(residuals_abs)
    sigma_hat = np.zeros(n)
    for i in range(n):
        mask = np.arange(n) != i
        model = Pipeline([("scale", StandardScaler()), ("ols", LinearRegression())])
        model.fit(variance_features.iloc[mask], log_resid[mask])
        log_sigma_i = model.predict(variance_features.iloc[[i]])[0]
        log_sigma_i = float(np.clip(log_sigma_i, log_resid[mask].min(), log_resid[mask].max()))
        sigma_hat[i] = max(np.exp(log_sigma_i), 1e-3)
    return sigma_hat


def loocv_locally_adaptive_conformal_intervals(
    y: np.ndarray, pred_loocv: np.ndarray, variance_features: pd.DataFrame, alpha: float = 0.10,
) -> dict:
    """Heteroskedastic upgrade to `loocv_conformal_intervals`: instead of
    one constant half-width for every company, each company's interval
    width scales with its own estimated local volatility (sigma_hat from
    `loocv_variance_estimates`). The normalized non-conformity score
    s_i = |y_i - pred_i| / sigma_hat_i is calibrated leave-one-out exactly
    like the constant-width version, and the resulting half-width for
    company i is q * sigma_hat_i -- so a company predicted to be
    high-volatility (e.g. a high-VIX, high-proceeds, low-tier-underwriter
    deal) gets a WIDER interval than a stable one, while the same
    finite-sample marginal coverage guarantee still applies (this is a
    monotonic rescaling of the non-conformity score, standard "locally
    weighted" / normalized conformal prediction -- Papadopoulos et al.
    2008, Lei et al. 2018 -- not a new statistical assumption on top of
    the constant-width version).
    """
    residuals = np.abs(y - pred_loocv)
    sigma_hat = loocv_variance_estimates(residuals, variance_features)
    scores = residuals / sigma_hat
    n = len(y)
    lower = np.zeros(n)
    upper = np.zeros(n)
    half_width = np.zeros(n)
    for i in range(n):
        cal = np.delete(scores, i)
        m = len(cal)
        q_level = min(1.0, np.ceil((m + 1) * (1 - alpha)) / m)
        q = float(np.quantile(cal, q_level, method="inverted_cdf"))
        half_width[i] = q * sigma_hat[i]
        lower[i] = pred_loocv[i] - half_width[i]
        upper[i] = pred_loocv[i] + half_width[i]
    covered = (y >= lower) & (y <= upper)
    return {
        "alpha": alpha,
        "nominal_coverage": 1 - alpha,
        "empirical_coverage": float(np.mean(covered)),
        "avg_interval_width": float(np.mean(upper - lower)),
        "sigma_hat": sigma_hat,
        "scores": scores,
        "lower": lower, "upper": upper, "half_width": half_width, "covered": covered,
    }


def gpr_native_locally_adaptive_conformal_intervals(
    y: np.ndarray, pred_gpr: np.ndarray, sigma_gpr: np.ndarray, alpha: float = 0.10,
) -> dict:
    """Locally-adaptive conformal intervals sourced directly from a GPR's
    OWN `return_std=True` posterior uncertainty, instead of the separate
    nested-LOO auxiliary linear model `loocv_variance_estimates` fits for
    the full-Ridge intervals in DESIGN DECISIONS point 7. Same normalized
    non-conformity score (s_i = |y_i - y_hat_i| / sigma_hat_i) and the same
    finite-sample split-conformal quantile correction as
    `loocv_locally_adaptive_conformal_intervals` -- only the SOURCE of
    sigma_hat differs: one GP model producing both the mean and the
    uncertainty, rather than a second regression fit purely to estimate
    scale. See DESIGN DECISIONS point 9 for why this is only ever called on
    the 6-feature baseline GPR (`gpr_ard_factory` scoped to
    BASELINE_FEATURES) -- the one variant whose predictive std was verified
    to be non-degenerate rather than collapsing to a near-constant band."""
    residuals = np.abs(y - pred_gpr)
    scores = residuals / sigma_gpr
    n = len(y)
    lower = np.zeros(n)
    upper = np.zeros(n)
    half_width = np.zeros(n)
    for i in range(n):
        cal = np.delete(scores, i)
        m = len(cal)
        q_level = min(1.0, np.ceil((m + 1) * (1 - alpha)) / m)
        q = float(np.quantile(cal, q_level, method="inverted_cdf"))
        half_width[i] = q * sigma_gpr[i]
        lower[i] = pred_gpr[i] - half_width[i]
        upper[i] = pred_gpr[i] + half_width[i]
    covered = (y >= lower) & (y <= upper)
    return {
        "alpha": alpha,
        "nominal_coverage": 1 - alpha,
        "empirical_coverage": float(np.mean(covered)),
        "avg_interval_width": float(np.mean(upper - lower)),
        "sigma_hat": sigma_gpr,
        "scores": scores,
        "lower": lower, "upper": upper, "half_width": half_width, "covered": covered,
    }


# --------------------------------------------------------------------------
# Model factories
# --------------------------------------------------------------------------

def _embedding_pca_pipeline(emb_cols: list[str], other_cols: list[str], estimator) -> Pipeline:
    """PCA on the embedding block lives inside a ColumnTransformer that is
    refit from scratch every time `.fit()` is called. Because
    `loocv_predict` calls `estimator_factory()` (a brand-new, unfit
    pipeline) once per LOOCV iteration and then calls `.fit(X_train)`
    before `.predict(X_test)`, the PCA components are always learned from
    the training fold only -- see DESIGN DECISIONS point 1. n_components
    is capped defensively below n_train at call time."""
    n_comp = max(1, min(EMBEDDING_PCA_COMPONENTS, len(emb_cols)))
    ct = ColumnTransformer([
        ("emb", Pipeline([("scale", StandardScaler()), ("pca", PCA(n_components=n_comp, random_state=42))]), emb_cols),
        ("other", StandardScaler(), other_cols),
    ])
    return Pipeline([("features", ct), ("model", estimator)])


def baseline_ols_factory():
    return Pipeline([("scale", StandardScaler()), ("ols", LinearRegression())])


def baseline_logit_factory():
    return Pipeline([("scale", StandardScaler()), ("logit", LogisticRegression(max_iter=1000))])


# See DESIGN DECISIONS point 3 for why these alphas are fixed rather than
# tuned per-fold.
def ridge_full_factory(emb_cols, other_cols):
    return lambda: _embedding_pca_pipeline(emb_cols, other_cols, Ridge(alpha=5.0))


def lasso_full_factory(emb_cols, other_cols):
    return lambda: _embedding_pca_pipeline(emb_cols, other_cols, Lasso(alpha=0.02, max_iter=20000))


def elasticnet_full_factory(emb_cols, other_cols):
    return lambda: _embedding_pca_pipeline(emb_cols, other_cols, ElasticNet(alpha=0.02, l1_ratio=0.5, max_iter=20000))


def breach_probability_logit_factory(emb_cols, other_cols):
    """Plain (NOT class-weighted) L2-regularized logistic regression for the
    Underwriter Price Breach Model -- see `loocv_breach_probability` and
    DESIGN DECISIONS point 7. Deliberately different from the exploratory
    class-weighted classifier in point 4 (which scored 0% recall/precision
    and was abandoned): Brier score and ROC-AUC evaluate whether the
    output PROBABILITIES themselves are honest and correctly ranked, which
    is a different question from "does thresholding at 0.5 make a good
    binary classifier." A class-reweighted model would distort that
    evaluation by inflating minority-class probabilities to compensate for
    imbalance rather than reporting it -- exactly what Brier score would
    then penalize."""
    return lambda: _embedding_pca_pipeline(emb_cols, other_cols, LogisticRegression(max_iter=2000))


def gbm_regressor_factory(emb_cols, other_cols):
    """Documented negative comparison -- see DESIGN DECISIONS point 2.
    lightgbm is imported here rather than at module top so the rest of the
    pipeline (and the test suite) imports cleanly without it installed."""
    from lightgbm import LGBMRegressor

    return lambda: _embedding_pca_pipeline(emb_cols, other_cols, LGBMRegressor(
        n_estimators=100, num_leaves=3, max_depth=2, min_child_samples=3,
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.6,
        reg_alpha=1.0, reg_lambda=1.0, verbosity=-1, random_state=42,
        # Single-threaded on purpose: at 27 training rows, LightGBM's default
        # all-cores threading costs far more in coordination than it saves
        # (measured: 73 s vs 2.6 s per LOOCV on the live data, same Q2).
        n_jobs=1,
    ))


def gpr_ard_factory(feature_cols: list[str], n_restarts: int = 5):
    """Gaussian Process Regressor with Automatic Relevance Determination
    (ARD) -- see DESIGN DECISIONS point 9 for the full empirical case for
    why this is scoped to `feature_cols` = BASELINE_FEATURES (6 dims) at
    every call site in this file, not the full/PCA feature space.

    Kernel: ConstantKernel * Matern(nu=2.5, one length-scale PER INPUT
    DIMENSION) + WhiteKernel. Matern(nu=2.5) is the standard choice for
    financial/economic processes that should be twice-differentiable but
    not infinitely smooth (unlike the RBF kernel's implicit assumption);
    WhiteKernel absorbs observational noise so it isn't forced into the
    Matern length-scales. Giving the Matern term one length-scale per
    dimension (`length_scale=np.ones(n_dims)`, a vector, not a scalar) is
    what makes this ARD: marginal-likelihood optimization (`n_restarts_
    optimizer` restarts from different random starting points, since that
    surface is non-convex) drives an irrelevant feature's length-scale
    toward its UPPER bound -- effectively flat/constant in that dimension,
    i.e. "learned to ignore it" -- while a genuinely predictive feature
    gets a small, finite length-scale. `normalize_y=True` centers/scales
    the target internally (GaussianProcessRegressor's own recommended
    practice, since its prior mean is 0), independent of the StandardScaler
    already applied to X.
    """
    n_dims = len(feature_cols)
    kernel = (
        ConstantKernel(1.0, constant_value_bounds=(1e-2, 1e2))
        * Matern(length_scale=np.ones(n_dims), length_scale_bounds=(1e-2, 1e3), nu=2.5)
        + WhiteKernel(noise_level=1.0, noise_level_bounds=(1e-5, 1e2))
    )

    def _factory():
        gpr = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=n_restarts, normalize_y=True, random_state=42,
        )
        return Pipeline([("scale", StandardScaler()), ("gpr", gpr)])

    return _factory


# --------------------------------------------------------------------------
# Regularization-sensitivity diagnostic -- see DESIGN DECISIONS point 10.
# Reports, for THIS run's data draw, whether ANY alpha in a pre-registered
# grid would have crossed into positive LOOCV Q2 -- diagnostic ONLY, never
# used to pick the alpha the headline numbers above are reported with (see
# point 3 for why per-run alpha selection is rejected as leakage).
# --------------------------------------------------------------------------

def regularization_alpha_sensitivity(
    X_full: pd.DataFrame, y: pd.Series, emb_cols: list[str], other_cols: list[str],
) -> dict:
    """For each of Ridge/Lasso/ElasticNet, computes LOOCV Q2 at every alpha
    in that model's pre-registered sensitivity grid (RIDGE_ALPHA_SENSITIVITY_
    GRID / LASSO_ALPHA_SENSITIVITY_GRID / ELASTICNET_ALPHA_SENSITIVITY_GRID)
    and reports the best Q2 found and whether ANY of them was positive.

    THIS IS NOT HYPERPARAMETER TUNING -- nothing here feeds back into which
    alpha the headline `results['regression']` numbers are computed with.
    DESIGN DECISIONS point 3 already tested and rejected picking alpha from
    the current sample (both via nested CV and via a manual best-of-sweep),
    because either one leaks the same n=28 draw the headline number is
    judged on into the choice of hyperparameter used to produce it. This
    function exists for a different, narrower purpose: a live, per-run
    stability readout. On some data draws (see point 10), full linear
    models stay Q2-negative across an ENTIRE reasonable alpha range, not
    just at the fixed alphas this project ships with -- that is a fact
    about the DRAW (the full 1560-dim feature space overwhelming n=28 that
    day), not about the specific alpha chosen, and a reader should be able
    to see that distinction directly in the report rather than wrongly
    concluding "the fixed alpha was a bad pick" when actually "no alpha
    would have helped today."
    """
    def _sweep(model_cls, alpha_grid, **kwargs):
        q2s = []
        for a in alpha_grid:
            factory = lambda a=a: _embedding_pca_pipeline(
                emb_cols, other_cols, model_cls(alpha=a, **kwargs)
            )
            pred = loocv_predict(X_full, y, factory)
            q2s.append(float(_metrics(y.values, pred)["cv_R2_Q2"]))
        best_idx = int(np.argmax(q2s))
        return {
            "alpha_grid": list(alpha_grid),
            "q2_by_alpha": q2s,
            "best_alpha": alpha_grid[best_idx],
            "best_q2": q2s[best_idx],
            "any_alpha_positive": any(q2 > 0 for q2 in q2s),
        }

    return {
        "Ridge": _sweep(Ridge, RIDGE_ALPHA_SENSITIVITY_GRID),
        "Lasso": _sweep(Lasso, LASSO_ALPHA_SENSITIVITY_GRID, max_iter=20000),
        "ElasticNet": _sweep(ElasticNet, ELASTICNET_ALPHA_SENSITIVITY_GRID, l1_ratio=0.5, max_iter=20000),
    }


# --------------------------------------------------------------------------
# Cost-sensitive broken-deal detector -- see DESIGN DECISIONS point 4
# --------------------------------------------------------------------------

def nested_threshold_broken_detector(
    pred_continuous: np.ndarray,
    y_broken: np.ndarray,
    fn_cost: float = BROKEN_DETECTOR_FN_COST,
    fp_cost: float = BROKEN_DETECTOR_FP_COST,
    threshold_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Flag "predicted broken" from the sign of a continuous LOOCV
    regression prediction (`pred_continuous`, already out-of-fold for
    every row) instead of fitting a dedicated classifier.

    The threshold is chosen by a second, nested layer of leave-one-out
    cross-validation: for each held-out company i, the cutoff is picked by
    minimizing the cost function (fn_cost per missed broken deal, fp_cost
    per false alarm) over the OTHER companies' predictions only, then
    applied to company i. Company i's own label never influences the
    threshold used to classify it.
    """
    if threshold_grid is None:
        threshold_grid = BROKEN_DETECTOR_THRESHOLD_GRID
    n = len(y_broken)
    final_pred = np.zeros(n, dtype=int)
    for i in range(n):
        mask = np.arange(n) != i
        preds_other = pred_continuous[mask]
        y_other = y_broken[mask]
        best_cost, best_t = None, 0.0
        for t in threshold_grid:
            flagged = (preds_other < t).astype(int)
            fn = np.sum((flagged == 0) & (y_other == 1))
            fp = np.sum((flagged == 1) & (y_other == 0))
            cost = fn_cost * fn + fp_cost * fp
            if best_cost is None or cost < best_cost:
                best_cost, best_t = cost, t
        final_pred[i] = int(pred_continuous[i] < best_t)
    return final_pred


# --------------------------------------------------------------------------
# Underwriter Price Breach Model ("Greenshoe Risk") -- see DESIGN DECISIONS
# point 7. Distinct from `nested_threshold_broken_detector` above: that
# detector answers "flag yes/no," this answers "what probability" and is
# graded on whether the probability itself is honest (Brier score) and
# correctly ranked (ROC-AUC), not on threshold-based recall/precision.
# --------------------------------------------------------------------------

def loocv_breach_probability(
    X: pd.DataFrame, y_broken: np.ndarray, emb_cols: list[str], other_cols: list[str],
) -> dict:
    """LOOCV-calibrated probability that a deal's offer price breaks
    (day1_return < 0) -- an underwriter's classic "did we have to support
    the stock in the aftermarket" risk. Reuses the fold-safe PCA pipeline
    every other full model in this file uses (see DESIGN DECISIONS point
    1), fed to a plain logistic regression via `breach_probability_logit_
    factory` (no class weighting -- see that factory's docstring for why).

    Graded with Brier score (mean squared error between predicted
    probability and the 0/1 outcome -- the standard proper scoring rule
    for probability calibration, lower is better, 0 is perfect), ROC-AUC
    (ranking quality, ignores calibration/threshold entirely: 0.5 is
    random, 1.0 is a perfect ranking), and log-loss (the other standard
    proper scoring rule, more heavily penalizing a confident WRONG
    probability than Brier score does -- e.g. predicting p=0.95 for a deal
    that then breaks costs log-loss far more than it costs Brier score).
    All three are reported honestly next to the naive "always predict the
    sample base rate" baseline (Brier and log-loss both have a well-defined
    naive-baseline value; log-loss's naive baseline is computed the same
    way -- every prediction fixed at the sample's overall breach rate), so
    a reader can see at a glance whether this model beats that trivial
    floor -- it is entirely possible for it not to at n=28 with 6 positive
    cases, and this project reports that outcome either way rather than
    only shipping it if it looks good (same discipline as point 4's
    abandoned classifier). A separate, more heavily-engineered version of
    this classifier (`LogisticRegression` wrapped in `CalibratedClassifier
    CV(method="isotonic")`) was also tested and REJECTED -- see DESIGN
    DECISIONS point 9 for why, and its concrete (worse) numbers.
    """
    y_series = pd.Series(y_broken)
    proba = loocv_predict(X, y_series, breach_probability_logit_factory(emb_cols, other_cols), proba=True)
    classes = sorted(y_series.unique())
    breach_col = classes.index(1)
    p_breach = proba[:, breach_col]
    brier = float(brier_score_loss(y_broken, p_breach))
    naive_brier = float(np.mean((y_broken - y_broken.mean()) ** 2))
    try:
        auc = float(roc_auc_score(y_broken, p_breach)) if len(np.unique(y_broken)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    # log-loss needs probabilities strictly in (0, 1); clip defensively
    # (logistic regression's own outputs are already in that open interval
    # in practice, but a clip costs nothing and guards against a NaN/0/1
    # edge case blowing up the whole report).
    p_clipped = np.clip(p_breach, 1e-6, 1 - 1e-6)
    logloss = float(log_loss(y_broken, p_clipped, labels=[0, 1]))
    base_rate = np.clip(y_broken.mean(), 1e-6, 1 - 1e-6)
    naive_logloss = float(log_loss(y_broken, np.full_like(p_breach, base_rate), labels=[0, 1]))
    return {
        "p_breach": p_breach,
        "brier_score": brier,
        "brier_score_naive_baseline": naive_brier,
        "roc_auc": auc,
        "log_loss": logloss,
        "log_loss_naive_baseline": naive_logloss,
        "n_actual_broken": int(np.sum(y_broken)),
    }


# --------------------------------------------------------------------------
# Stress-testing / scenario engine -- see DESIGN DECISIONS point 8
# --------------------------------------------------------------------------

def fit_full_sample_context(
    X_full: pd.DataFrame, y: pd.Series, y_broken: np.ndarray,
    emb_cols: list[str], other_full_cols: list[str],
    pred_ridge_loocv: np.ndarray, variance_features: pd.DataFrame,
) -> dict:
    """Fits the full-sample (non-LOOCV) artifacts `stress_test_deal` needs
    to score a genuinely NEW hypothetical deal. This is deliberately kept
    separate from every LOOCV model above: scoring a brand-new candidate
    that isn't part of the n=28 sample has no leakage concern (it was
    never in any training fold to begin with), so refitting on the full
    sample is not just fine but correct here -- unlike everywhere else in
    this file, where full-sample fits would leak.

    The conformal calibration set (`scores`, `sigma_hat`) still comes from
    the LOOCV run (`pred_ridge_loocv`), because THAT set's job is
    different: it calibrates how wrong the full-sample model is likely to
    be on a new point, which can only be estimated from genuinely
    out-of-fold residuals, not in-sample ones.
    """
    ridge_model = ridge_full_factory(emb_cols, other_full_cols)()
    ridge_model.fit(X_full, y)

    breach_model = breach_probability_logit_factory(emb_cols, other_full_cols)()
    breach_model.fit(X_full, pd.Series(y_broken))
    breach_classes = sorted(pd.Series(y_broken).unique())

    residuals = np.abs(y.values - pred_ridge_loocv)
    sigma_hat_loocv = loocv_variance_estimates(residuals, variance_features)
    scores = residuals / sigma_hat_loocv

    variance_model = Pipeline([("scale", StandardScaler()), ("ols", LinearRegression())])
    variance_model.fit(variance_features, np.log(np.maximum(residuals, 1e-4)))

    return {
        "ridge_model": ridge_model,
        "breach_model": breach_model,
        "breach_classes": breach_classes,
        "variance_model": variance_model,
        "calibration_scores": scores,
        "X_full_columns": list(X_full.columns),
        "variance_feature_columns": list(variance_features.columns),
    }


def stress_test_deal(deal_features, macro_shocks: dict, context: dict, alpha: float = 0.10) -> dict:
    """Re-scores one deal (real or hypothetical) under a perturbation of
    its macro-environment features and reports how the predicted return,
    its 90% interval, and its breach probability move.

    `deal_features`: a dict or pd.Series covering every column in
    `context['X_full_columns']` (e.g. one row of X_full).
    `macro_shocks`: {feature_name: additive_delta}. ONLY features that are
    genuinely collected in this dataset can be shocked -- currently
    `vix_level` and `vix_30d_change` (both real FRED-derived features
    already in the model). A "delta SPY 5-day return" shock, which shows
    up in some IPO-stress-testing writeups, is deliberately NOT supported:
    this dataset has no SPY/broad-market return feature at all (see
    market_features.py), and fabricating a plausible-looking number for
    one here would be exactly the kind of unearned realism this project
    has avoided everywhere else. Adding a real SPY fetch is legitimate
    future work, not something to fake in this function.

    Both the point prediction AND the interval width are allowed to move
    under stress: the interval half-width reuses the locally-adaptive
    conformal machinery (`loocv_variance_estimates` / DESIGN DECISIONS
    point 7) refit on the full sample, so a deal stressed toward higher
    VIX gets a WIDER interval, not just a shifted center -- a stress test
    that only moves the point estimate while holding uncertainty fixed
    would understate exactly the thing a stress test exists to show.
    """
    if isinstance(deal_features, dict):
        deal_features = pd.Series(deal_features)

    x_cols = context["X_full_columns"]
    missing = [c for c in x_cols if c not in deal_features.index]
    if missing:
        raise ValueError(f"deal_features is missing required columns: {missing}")

    allowed_shocks = context["variance_feature_columns"] + ["vix_level", "vix_30d_change"]
    unknown = [k for k in macro_shocks if k not in x_cols]
    if unknown:
        raise ValueError(
            f"macro_shocks references column(s) not present in this dataset's feature "
            f"set: {unknown}. Only real, collected macro features can be shocked -- "
            f"see stress_test_deal's docstring for why a feature like a SPY-return shock "
            f"is refused rather than faked. Available macro-ish features include: "
            f"{[c for c in allowed_shocks if c in x_cols]}."
        )

    row = deal_features[x_cols].astype(float)
    stressed_row = row.copy()
    for feat, delta in macro_shocks.items():
        stressed_row[feat] = stressed_row[feat] + delta

    X_baseline = pd.DataFrame([row])
    X_stressed = pd.DataFrame([stressed_row])

    ridge_model = context["ridge_model"]
    breach_model = context["breach_model"]
    breach_classes = context["breach_classes"]
    breach_col = breach_classes.index(1)
    var_cols = context["variance_feature_columns"]

    m = len(context["calibration_scores"])
    q_level = min(1.0, np.ceil((m + 1) * (1 - alpha)) / m)
    q = float(np.quantile(context["calibration_scores"], q_level, method="inverted_cdf"))

    def _score(X_row: pd.DataFrame) -> dict:
        pred = float(ridge_model.predict(X_row)[0])
        log_sigma = float(context["variance_model"].predict(X_row[var_cols])[0])
        sigma_hat = max(float(np.exp(log_sigma)), 1e-3)
        half_width = q * sigma_hat
        p_breach = float(breach_model.predict_proba(X_row)[0, breach_col])
        return {
            "pred_day1_return": pred,
            "pred_90pct_lower": pred - half_width,
            "pred_90pct_upper": pred + half_width,
            "sigma_hat": sigma_hat,
            "breach_probability": p_breach,
        }

    baseline_result = _score(X_baseline)
    stressed_result = _score(X_stressed)
    return {
        "macro_shocks_applied": macro_shocks,
        "baseline": baseline_result,
        "stressed": stressed_result,
        "delta_pred_day1_return": stressed_result["pred_day1_return"] - baseline_result["pred_day1_return"],
        "delta_breach_probability": stressed_result["breach_probability"] - baseline_result["breach_probability"],
        "delta_interval_half_width": stressed_result["sigma_hat"] * q - baseline_result["sigma_hat"] * q,
    }


# --------------------------------------------------------------------------
# Unsupervised anomaly detection
# --------------------------------------------------------------------------

def isolation_forest_anomaly_scores(X: pd.DataFrame, contamination: float) -> np.ndarray:
    """Unsupervised anomaly detection on deal fundamentals (NOT told which
    deals actually broke), fit fold-safely: each row's anomaly score comes
    from a forest trained on the other rows only. `contamination` is set
    to roughly match the sample's actual broken-deal rate so the forest's
    own flagged-fraction is comparable to ground truth, without ever
    showing it the ground truth."""
    loo = LeaveOneOut()
    scores = np.zeros(len(X))
    for train_idx, test_idx in loo.split(X):
        iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=42)
        iso.fit(X.iloc[train_idx])
        scores[test_idx] = iso.decision_function(X.iloc[test_idx])  # lower = more anomalous
    return scores


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    mae = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    pearson = float(np.corrcoef(actual, pred)[0, 1]) if np.std(pred) > 1e-9 else float("nan")
    spearman = float(spearmanr(actual, pred).correlation) if np.std(pred) > 1e-9 else float("nan")
    ss_res = float(np.sum((actual - pred) ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    # Cross-validated R^2 ("Q^2"): computed from LOOCV predictions, not an
    # in-sample fit -- the fair way to report "R^2" for the full (p>n)
    # models (see `_in_sample_adjusted_r2` for why classical adjusted R^2
    # can't be computed for them at all).
    q2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {
        "MAE": mae, "RMSE": rmse,
        "pearson_r": pearson, "spearman_rho": spearman,
        "cv_R2_Q2": q2,
    }


def _in_sample_adjusted_r2(X: pd.DataFrame, y: pd.Series) -> float:
    """Classical adjusted R^2 = 1 - (1-R^2)*(n-1)/(n-p-1), computed from an
    IN-SAMPLE OLS fit (adjusted R^2 is an in-sample-df correction with no
    standard cross-validated analogue). Only meaningful when n-p-1 > 0 --
    true for the baseline model, but not for the full models, where even
    after PCA compression effective p is still >= n_train-1 in every
    LOOCV fold, so this is not called for them."""
    n, p = len(y), X.shape[1]
    if n - p - 1 <= 0:
        return float("nan")
    model = LinearRegression().fit(StandardScaler().fit_transform(X), y)
    pred = model.predict(StandardScaler().fit_transform(X))
    ss_res = np.sum((y.values - pred) ** 2)
    ss_tot = np.sum((y.values - y.values.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return float(1 - (1 - r2) * (n - 1) / (n - p - 1))


# --------------------------------------------------------------------------
# Pipeline entry point
# --------------------------------------------------------------------------

def run(dataset_path: str | Path | None = None) -> tuple[dict, pd.DataFrame, pd.Series]:
    df = load_dataset() if dataset_path is None else _add_derived_targets(_add_tech_dummy(pd.read_csv(dataset_path)))
    y = df["day1_return"]
    y_money = df["money_left_on_table_usd"]
    y_tier = df["return_tier"]

    baseline_cols = BASELINE_FEATURES
    full_cols = full_feature_columns(df)
    emb_cols, other_full_cols = _embedding_and_other_columns(full_cols)

    X_base = _clean_X(df, baseline_cols)
    X_full = _clean_X(df, full_cols)

    results = {
        "n": len(df), "n_features_baseline": len(baseline_cols),
        "n_features_full_raw": len(full_cols),
        "n_embedding_raw_dims": len(emb_cols),
        "embedding_pca_components_per_fold": min(EMBEDDING_PCA_COMPONENTS, len(emb_cols)),
    }

    # --- Magnitude (regression): percentage first-day return ---
    pred_base = loocv_predict(X_base, y, baseline_ols_factory)
    pred_ridge = loocv_predict(X_full, y, ridge_full_factory(emb_cols, other_full_cols))
    pred_lasso = loocv_predict(X_full, y, lasso_full_factory(emb_cols, other_full_cols))
    pred_enet = loocv_predict(X_full, y, elasticnet_full_factory(emb_cols, other_full_cols))
    pred_gbm = loocv_predict(X_full, y, gbm_regressor_factory(emb_cols, other_full_cols))

    # Does log-transforming the target help, given the sample's fat right
    # tail (AFRM, ABNB, ALAB all >100% pops)? Fit the same fold-safe Ridge
    # pipeline on log1p(day1_return), invert with expm1 BEFORE scoring, so
    # metrics stay on the same raw-return scale as every other row and are
    # directly comparable. day1_return's sample minimum keeps 1+y > 0 for
    # every row, so log1p is well-defined throughout.
    y_log = np.log1p(y)
    pred_ridge_log_raw = loocv_predict(X_full, y_log, ridge_full_factory(emb_cols, other_full_cols))
    pred_ridge_log = np.expm1(pred_ridge_log_raw)

    # Gaussian Process Regression with ARD -- see DESIGN DECISIONS point 9.
    # Deliberately fit on X_base (6 BASELINE_FEATURES), not X_full: tested
    # against the full/PCA feature space and found worse on both Q2 and the
    # non-degeneracy of its own predictive std (see that point for numbers).
    pred_gpr, sigma_gpr = loocv_predict_gpr(X_base, y, gpr_ard_factory(baseline_cols))

    results["regression"] = {
        "baseline_OLS": _metrics(y.values, pred_base),
        "full_Ridge": _metrics(y.values, pred_ridge),
        "full_Lasso": _metrics(y.values, pred_lasso),
        "full_ElasticNet": _metrics(y.values, pred_enet),
        "full_LightGBM_negative_control": _metrics(y.values, pred_gbm),
        "full_Ridge_log1p_target": _metrics(y.values, pred_ridge_log),
        "baseline_GPR_ARD": _metrics(y.values, pred_gpr),
    }
    results["baseline_adjusted_R2_in_sample"] = _in_sample_adjusted_r2(X_base, y)
    results["full_models_adjusted_R2"] = None  # undefined at p >= n_train -- see _in_sample_adjusted_r2

    # --- Regularization-sensitivity diagnostic (see DESIGN DECISIONS point
    # 10) -- reports whether ANY alpha in a pre-registered grid crosses into
    # positive Q2 on THIS run's draw. Purely diagnostic; never feeds back
    # into the alpha the headline numbers above were computed with. ---
    results["regularization_sensitivity_diagnostic"] = regularization_alpha_sensitivity(
        X_full, y, emb_cols, other_full_cols
    )

    # --- Leave-one-REGIME-out validation (see DESIGN DECISIONS point 5) ---
    # A harder, more honest stand-in for out-of-time testing: LOOCV proves
    # a model isn't memorizing individual rows, but every held-out company
    # is still scored by a model that has seen OTHER companies from its
    # own regime. This holds out entire regimes instead.
    regimes = df["regime"].values
    pred_ridge_loro = leave_one_regime_out_predict(
        X_full, y, regimes, ridge_full_factory(emb_cols, other_full_cols)
    )
    pred_base_loro = leave_one_regime_out_predict(X_base, y, regimes, baseline_ols_factory)
    regime_counts = pd.Series(regimes).value_counts().to_dict()
    per_regime_mae = {
        r: float(np.mean(np.abs(y.values[regimes == r] - pred_ridge_loro[regimes == r])))
        for r in np.unique(regimes)
    }
    results["leave_one_regime_out"] = {
        "full_Ridge": _metrics(y.values, pred_ridge_loro),
        "baseline_OLS": _metrics(y.values, pred_base_loro),
        "regime_counts": regime_counts,
        "per_regime_MAE_full_ridge": per_regime_mae,
        "reliable_regimes": [r for r, c in regime_counts.items() if c >= 8],
    }

    # --- Prediction intervals (see DESIGN DECISIONS point 6) ---
    # A point estimate alone is not what a risk desk wants -- a calibrated
    # interval is. Built from the full Ridge LOOCV residuals already
    # computed above. Reported twice: once with standard leave-one-out
    # calibration (each company's interval calibrated from every OTHER
    # company), and once with regime-based calibration (each company's
    # interval calibrated from OTHER REGIMES only) -- the harsher stress
    # test of whether coverage survives the same exchangeability problem
    # documented in leave_one_regime_out above.
    conformal_90 = loocv_conformal_intervals(y.values, pred_ridge, alpha=0.10)
    conformal_90_regime = loocv_conformal_intervals(y.values, pred_ridge_loro, alpha=0.10, calibration_groups=regimes)

    # Locally-adaptive (heteroskedastic) upgrade -- see DESIGN DECISIONS
    # point 7. sigma_hat is estimated from VIX, log gross proceeds, and
    # underwriter rank: a small, low-parameter proxy for "is this a
    # high- or low-volatility deal," deliberately much simpler than the
    # 792-feature main regression (see loocv_variance_estimates docstring).
    VARIANCE_FEATURE_COLS = ["vix_level", "log_gross_proceeds", "underwriter_rank"]
    variance_features = X_full[VARIANCE_FEATURE_COLS].reset_index(drop=True)
    locally_adaptive_90 = loocv_locally_adaptive_conformal_intervals(
        y.values, pred_ridge, variance_features, alpha=0.10
    )
    # Sanity-check the claim this upgrade is actually FOR: do estimated
    # high-volatility deals really get wider intervals? Spearman rho
    # between sigma_hat and vix_level, reported (not just assumed).
    sigma_vix_rho = float(spearmanr(locally_adaptive_90["sigma_hat"], variance_features["vix_level"]).correlation)

    # GP-native locally-adaptive intervals -- see DESIGN DECISIONS point 9.
    # Same idea as the block above, but sigma_hat comes directly from the
    # baseline GPR's own return_std=True output (one model producing both
    # the mean and the uncertainty) instead of a separate auxiliary
    # regression. Sanity-checked the same way: does sigma_hat actually rise
    # with VIX? (tested and verified: Spearman rho ~= +0.31).
    gpr_locally_adaptive_90 = gpr_native_locally_adaptive_conformal_intervals(
        y.values, pred_gpr, sigma_gpr, alpha=0.10
    )
    sigma_vix_rho_gpr = float(spearmanr(sigma_gpr, X_base["vix_level"]).correlation)

    results["prediction_intervals"] = {
        "loocv_calibrated": {
            "alpha": conformal_90["alpha"],
            "nominal_coverage": conformal_90["nominal_coverage"],
            "empirical_coverage": conformal_90["empirical_coverage"],
            "avg_interval_width": conformal_90["avg_interval_width"],
        },
        "regime_calibrated_stress_test": {
            "alpha": conformal_90_regime["alpha"],
            "nominal_coverage": conformal_90_regime["nominal_coverage"],
            "empirical_coverage": conformal_90_regime["empirical_coverage"],
            "avg_interval_width": conformal_90_regime["avg_interval_width"],
        },
        "locally_adaptive_calibrated": {
            "alpha": locally_adaptive_90["alpha"],
            "nominal_coverage": locally_adaptive_90["nominal_coverage"],
            "empirical_coverage": locally_adaptive_90["empirical_coverage"],
            "avg_interval_width": locally_adaptive_90["avg_interval_width"],
            "min_half_width": float(np.min(locally_adaptive_90["half_width"])),
            "max_half_width": float(np.max(locally_adaptive_90["half_width"])),
            "sigma_hat_vs_vix_spearman_rho": sigma_vix_rho,
            "variance_features_used": VARIANCE_FEATURE_COLS,
        },
        "gpr_native_locally_adaptive": {
            "alpha": gpr_locally_adaptive_90["alpha"],
            "nominal_coverage": gpr_locally_adaptive_90["nominal_coverage"],
            "empirical_coverage": gpr_locally_adaptive_90["empirical_coverage"],
            "avg_interval_width": gpr_locally_adaptive_90["avg_interval_width"],
            "min_half_width": float(np.min(gpr_locally_adaptive_90["half_width"])),
            "max_half_width": float(np.max(gpr_locally_adaptive_90["half_width"])),
            "sigma_hat_vs_vix_spearman_rho": sigma_vix_rho_gpr,
            "gpr_Q2": results["regression"]["baseline_GPR_ARD"]["cv_R2_Q2"],
        },
    }

    # --- Magnitude (regression): dollar money left on the table ---
    valid_money = y_money.notna()
    pred_ridge_money = loocv_predict(
        X_full[valid_money].reset_index(drop=True),
        y_money[valid_money].reset_index(drop=True),
        ridge_full_factory(emb_cols, other_full_cols),
    )
    results["regression_money_left_on_table"] = _metrics(y_money[valid_money].values, pred_ridge_money)

    # --- 3-tier return-regime classification ---
    pred_tier_proba = loocv_predict(
        X_full, y_tier,
        lambda: _embedding_pca_pipeline(emb_cols, other_full_cols, LogisticRegression(max_iter=2000)),
        proba=True,
    )
    classes_sorted = sorted(y_tier.unique())
    pred_tier = np.array(classes_sorted)[pred_tier_proba.argmax(axis=1)]
    results["return_tier_classification"] = {
        "classes": classes_sorted,
        "class_counts": {c: int((y_tier == c).sum()) for c in classes_sorted},
        "macro_f1": float(f1_score(y_tier, pred_tier, average="macro")),
        "per_class_report": classification_report(y_tier, pred_tier, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_tier, pred_tier, labels=classes_sorted).tolist(),
    }

    # --- Cost-sensitive "broken deal" binary detector (see DESIGN DECISIONS point 4) ---
    y_broken = (y_tier == "broken").astype(int).values
    pred_broken = nested_threshold_broken_detector(pred_ridge, y_broken)
    full_ridge_q2_this_run = results["regression"]["full_Ridge"]["cv_R2_Q2"]
    results["cost_sensitive_broken_detector"] = {
        "n_actual_broken": int(y_broken.sum()),
        "recall_on_broken": float(np.mean(pred_broken[y_broken == 1] == 1)) if y_broken.sum() > 0 else float("nan"),
        "precision_on_broken": float(np.sum((pred_broken == 1) & (y_broken == 1)) / max(np.sum(pred_broken == 1), 1)),
        "n_flagged_broken": int(np.sum(pred_broken == 1)),
        "method": "nested-threshold on full_Ridge sign (see nested_threshold_broken_detector)",
        # This detector has NO independent signal of its own -- it thresholds
        # full_Ridge's LOOCV sign (see DESIGN DECISIONS point 4), so its
        # quality is MECHANICALLY tied to full_Ridge's Q2 on this specific
        # run. Surfaced explicitly rather than left implicit, because a
        # reader seeing this detector's recall collapse on a run where
        # full_Ridge Q2 also went negative could otherwise mistake a single,
        # shared cause for two separate problems -- see DESIGN DECISIONS
        # point 10 for a live run where this happened.
        "full_Ridge_q2_this_run": full_ridge_q2_this_run,
        "full_Ridge_q2_negative_this_run": full_ridge_q2_this_run < 0,
    }

    # --- Underwriter Price Breach Model ("Greenshoe Risk") -- see DESIGN
    # DECISIONS point 7. A probability, graded by Brier score and ROC-AUC,
    # not a hard yes/no flag -- complementary to, not a replacement for,
    # the cost-sensitive detector above. ---
    breach_result = loocv_breach_probability(X_full, y_broken, emb_cols, other_full_cols)
    p_breach = breach_result["p_breach"]
    results["breach_probability_model"] = {
        "n_actual_broken": breach_result["n_actual_broken"],
        "brier_score": breach_result["brier_score"],
        "brier_score_naive_baseline": breach_result["brier_score_naive_baseline"],
        "roc_auc": breach_result["roc_auc"],
        "log_loss": breach_result["log_loss"],
        "log_loss_naive_baseline": breach_result["log_loss_naive_baseline"],
        "beats_naive_baseline": breach_result["brier_score"] < breach_result["brier_score_naive_baseline"],
        "beats_naive_baseline_logloss": breach_result["log_loss"] < breach_result["log_loss_naive_baseline"],
        "method": "in-fold L2 logistic regression, unweighted (see breach_probability_logit_factory), LOOCV probabilities",
    }

    # --- Stress-testing / scenario engine -- see DESIGN DECISIONS point 8.
    # Fits FULL-SAMPLE artifacts (no leakage concern -- see
    # fit_full_sample_context docstring) and demonstrates one illustrative
    # scenario in the report: the single largest real deal in the sample,
    # under a +10-point VIX shock (the only genuinely collected "macro
    # shock" feature this dataset supports -- see stress_test_deal
    # docstring for why a SPY-return shock is refused rather than faked). ---
    stress_context = fit_full_sample_context(
        X_full, y, y_broken, emb_cols, other_full_cols, pred_ridge, variance_features,
    )
    example_idx = int(X_full["log_gross_proceeds"].values.argmax())
    example_ticker = df["ticker"].iloc[example_idx]
    example_deal = X_full.iloc[example_idx]
    stress_shock = {"vix_level": 10.0}
    stress_result = stress_test_deal(example_deal, stress_shock, stress_context, alpha=0.10)
    results["stress_test_example"] = {
        "ticker": example_ticker,
        **stress_result,
    }

    # --- Isolation Forest anomaly detection on fundamentals only ---
    anomaly_cols = [c for c in other_full_cols if c not in ("sector_heat_ipo_count_90d", "sector_heat_avg_return_90d")]
    X_anomaly = _clean_X(df, anomaly_cols)
    contamination = max(min(y_broken.mean(), 0.4), 0.05)
    anomaly_scores = isolation_forest_anomaly_scores(X_anomaly, contamination=contamination)
    flagged = anomaly_scores < np.percentile(anomaly_scores, 100 * contamination)
    results["isolation_forest"] = {
        "contamination_used": contamination,
        "n_flagged": int(flagged.sum()),
        "overlap_with_actual_broken": int(np.sum(flagged & (y_broken == 1))),
        "flagged_tickers": df.loc[flagged, "ticker"].tolist(),
        "actual_broken_tickers": df.loc[y_broken == 1, "ticker"].tolist(),
    }

    # --- Per-IPO prediction table ---
    pred_table = pd.DataFrame({
        "ticker": df["ticker"],
        "sector": df["sector"],
        "regime": df["regime"],
        "actual_day1_return": y,
        "actual_return_tier": y_tier,
        "actual_money_left_on_table_usd": y_money,
        "pred_baseline_OLS": pred_base,
        "pred_full_Ridge": pred_ridge,
        "pred_full_Lasso": pred_lasso,
        "pred_full_ElasticNet": pred_enet,
        "pred_full_LightGBM": pred_gbm,
        "pred_full_Ridge_log1p_target": pred_ridge_log,
        "pred_return_tier": pred_tier,
        "abs_error_baseline": np.abs(y - pred_base),
        "abs_error_full_ridge": np.abs(y - pred_ridge),
        "pred_full_Ridge_90pct_lower": conformal_90["lower"],
        "pred_full_Ridge_90pct_upper": conformal_90["upper"],
        "pred_full_Ridge_90pct_covered": conformal_90["covered"],
        "pred_full_Ridge_90pct_lower_adaptive": locally_adaptive_90["lower"],
        "pred_full_Ridge_90pct_upper_adaptive": locally_adaptive_90["upper"],
        "pred_full_Ridge_90pct_covered_adaptive": locally_adaptive_90["covered"],
        "sigma_hat_local_volatility": locally_adaptive_90["sigma_hat"],
        "pred_breach_probability": p_breach,
        "actual_broken_offer": y_broken.astype(bool),
        "pred_baseline_GPR_ARD": pred_gpr,
        "pred_baseline_GPR_ARD_sigma": sigma_gpr,
        "pred_baseline_GPR_ARD_90pct_lower": gpr_locally_adaptive_90["lower"],
        "pred_baseline_GPR_ARD_90pct_upper": gpr_locally_adaptive_90["upper"],
        "pred_baseline_GPR_ARD_90pct_covered": gpr_locally_adaptive_90["covered"],
    }).sort_values("abs_error_full_ridge", ascending=False)
    pred_table.to_csv(REPORTS / "predictions.csv", index=False)

    # --- Feature importance, fit on the FULL sample (interpretive only --
    # NOT an LOOCV metric). Lasso is used deliberately: any coefficient
    # reported as exactly 0.0 below was zeroed out by L1, directly
    # answering which FinBERT/LM dimensions survive feature selection. ---
    full_lasso_pipeline = _embedding_pca_pipeline(emb_cols, other_full_cols, Lasso(alpha=0.02, max_iter=20000))
    full_lasso_pipeline.fit(X_full, y)
    pca_names = [f"emb_pca_{i}" for i in range(min(EMBEDDING_PCA_COMPONENTS, len(emb_cols)))]
    coef_names = pca_names + other_full_cols
    coefs = pd.Series(full_lasso_pipeline.named_steps["model"].coef_, index=coef_names)
    importances = coefs.reindex(coefs.abs().sort_values(ascending=False).index)
    importances.to_csv(REPORTS / "feature_importance_full_sample.csv", header=["lasso_coefficient"])

    return results, pred_table, importances


# --------------------------------------------------------------------------
# Report printing
# --------------------------------------------------------------------------

def print_report(results: dict, pred_table: pd.DataFrame, importances: pd.Series):
    print("\n=== SAMPLE ===")
    print(f"n = {results['n']}  |  baseline features = {results['n_features_baseline']}  |  "
          f"full raw features = {results['n_features_full_raw']} "
          f"(of which {results['n_embedding_raw_dims']} raw embedding dims, "
          f"PCA-compressed to {results['embedding_pca_components_per_fold']} per LOOCV fold)")

    print("\n=== p>>n NOTE ===")
    print("  Even after PCA compression, the full models' effective feature count still exceeds")
    print("  each LOOCV training fold's size, so classical ADJUSTED R^2 (which requires n-p-1>0)")
    print("  is undefined for them. It IS well-defined for the baseline model:")
    print(f"    baseline in-sample adjusted R^2 = {results['baseline_adjusted_R2_in_sample']:.3f}")
    print("  For the full models, cross-validated R^2 (Q^2, computed from LOOCV predictions) is")
    print("  reported instead below -- the fair, comparable-across-models statistic here.")

    print("\n=== REGRESSION (LOOCV) -- predicting day1_return magnitude ===")
    for name, m in results["regression"].items():
        print(f"  {name:28s}  MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  "
              f"Pearson r={m['pearson_r']:.3f}  Spearman rho={m['spearman_rho']:.3f}  Q2={m['cv_R2_Q2']:.3f}")

    rs = results["regularization_sensitivity_diagnostic"]
    print("\n=== REGULARIZATION SENSITIVITY (diagnostic only -- see DESIGN DECISIONS point 10) ===")
    print("  NOT used to pick the alpha the Q2 numbers above are computed with (see point 3 for why per-run")
    print("  alpha selection is rejected as leakage). This only answers: on TODAY's data draw, would ANY alpha")
    print("  in a pre-registered range have crossed into positive Q2?")
    for name in ("Ridge", "Lasso", "ElasticNet"):
        r = rs[name]
        grid_str = ", ".join(f"{a:g}:{q:+.3f}" for a, q in zip(r["alpha_grid"], r["q2_by_alpha"]))
        flag = "" if r["any_alpha_positive"] else "  <-- NO alpha in this grid was positive on this draw"
        print(f"  {name:12s} best Q2={r['best_q2']:+.3f} @ alpha={r['best_alpha']:g}{flag}")
        print(f"    [{grid_str}]")

    print("\n=== LEAVE-ONE-REGIME-OUT (harder, out-of-time-style test -- see DESIGN DECISIONS point 5) ===")
    print("  LOOCV above only proves a model isn't memorizing individual rows -- every held-out company is")
    print("  still scored by a model that saw OTHER companies from its own market regime. This instead holds")
    print("  out an entire regime and predicts it from a model that has never seen ANY company from it:")
    lro = results["leave_one_regime_out"]
    for name, m in [("full_Ridge", lro["full_Ridge"]), ("baseline_OLS", lro["baseline_OLS"])]:
        print(f"  {name:28s}  MAE={m['MAE']:.4f}  RMSE={m['RMSE']:.4f}  "
              f"Pearson r={m['pearson_r']:.3f}  Spearman rho={m['spearman_rho']:.3f}  Q2={m['cv_R2_Q2']:.3f}")
    print("  per-regime MAE (full Ridge), n = number of companies in that regime:")
    for r, mae in lro["per_regime_MAE_full_ridge"].items():
        n_r = lro["regime_counts"][r]
        flag = "" if n_r >= 8 else "  <-- too few companies to trust this number on its own"
        print(f"    {r:22s} n={n_r:2d}  MAE={mae:.3f}{flag}")
    print("  READ THIS AS: whatever Q2 the LOOCV table above reports describes interpolation within a market")
    print("  regime this model has partly seen. It says nothing about a genuinely new regime shift.")

    print("\n=== PREDICTION INTERVALS (full Ridge, distribution-free, see DESIGN DECISIONS point 6) ===")
    pi = results["prediction_intervals"]
    lc = pi["loocv_calibrated"]
    rc = pi["regime_calibrated_stress_test"]
    print(f"  leave-one-out calibrated    nominal={lc['nominal_coverage']:.0%}  empirical={lc['empirical_coverage']:.1%}  "
          f"avg width={lc['avg_interval_width']:.3f} (+/-{lc['avg_interval_width']/2:.1%} of day1_return)")
    print(f"  regime-calibrated (harsher) nominal={rc['nominal_coverage']:.0%}  empirical={rc['empirical_coverage']:.1%}  "
          f"avg width={rc['avg_interval_width']:.3f} (+/-{rc['avg_interval_width']/2:.1%} of day1_return)")
    print("  NOT a mathematical guarantee for a new IPO in an unseen regime -- coverage here is verified")
    print("  empirically on this sample, under an exchangeability assumption point 5 above already shows is")
    print("  fragile across regimes. The width itself is a finding: this model cannot pin down a specific")
    print("  IPO's return precisely, only widely enough to bound the tails.")

    ac = pi["locally_adaptive_calibrated"]
    print("\n=== LOCALLY-ADAPTIVE (HETEROSKEDASTIC) INTERVALS -- see DESIGN DECISIONS point 7 ===")
    print(f"  variance features: {ac['variance_features_used']}")
    print(f"  nominal={ac['nominal_coverage']:.0%}  empirical={ac['empirical_coverage']:.1%}  "
          f"avg width={ac['avg_interval_width']:.3f}  "
          f"half-width range=[{ac['min_half_width']:.3f}, {ac['max_half_width']:.3f}]")
    print(f"  sigma_hat vs. VIX level, Spearman rho = {ac['sigma_hat_vs_vix_spearman_rho']:.3f} "
          "(positive = higher-VIX deals get a wider interval, as intended)")
    print("  Same finite-sample coverage guarantee as the constant-width interval above -- this is a")
    print("  monotonic rescaling of the non-conformity score, not a new statistical assumption.")
    print(f"  HONEST CAVEAT: average width ({ac['avg_interval_width']:.2f}) is actually WIDER than the")
    print(f"  constant-width interval ({lc['avg_interval_width']:.2f}) -- at n=28 the finite-sample correction")
    print("  needs near the MAXIMUM calibration score, so whichever single company's variance model most")
    print("  underestimates its own error inflates every other company's interval. The DIRECTION (high-VIX =")
    print("  wider) is real; the constant-width interval above is probably the more robust one to actually use.")

    gc = pi["gpr_native_locally_adaptive"]
    print("\n=== GAUSSIAN PROCESS (ARD) -- NATIVE LOCALLY-ADAPTIVE INTERVALS -- see DESIGN DECISIONS point 9 ===")
    print(f"  baseline GPR (6 features), LOOCV Q2 = {gc['gpr_Q2']:.3f}  |  sigma_hat sourced from the GP's own")
    print("  return_std=True output (one model, mean + uncertainty), not a separate auxiliary regression")
    print(f"  nominal={gc['nominal_coverage']:.0%}  empirical={gc['empirical_coverage']:.1%}  "
          f"avg width={gc['avg_interval_width']:.3f}  "
          f"half-width range=[{gc['min_half_width']:.3f}, {gc['max_half_width']:.3f}]")
    print(f"  sigma_hat vs. VIX level, Spearman rho = {gc['sigma_hat_vs_vix_spearman_rho']:.3f} "
          "(positive = higher-VIX deals get a wider interval, as intended)")
    gpr_q2 = results["regression"]["baseline_GPR_ARD"]["cv_R2_Q2"]
    ridge_q2 = results["regression"]["full_Ridge"]["cv_R2_Q2"]
    verdict = "beats" if gpr_q2 > ridge_q2 else "does NOT beat"
    print(f"  This run it {verdict} full Ridge's Q2 ({gpr_q2:+.3f} vs {ridge_q2:+.3f}); compare both in")
    print("  the evaluation layer (permutation + walk-forward) rather than on one LOOCV number.")

    print("\n=== UNDERWRITER PRICE BREACH MODEL (Greenshoe Risk) -- see DESIGN DECISIONS point 7 ===")
    bp = results["breach_probability_model"]
    print(f"  actual broken deals: {bp['n_actual_broken']} of {results['n']}")
    print(f"  Brier score = {bp['brier_score']:.4f}  (naive 'always base rate' baseline = {bp['brier_score_naive_baseline']:.4f})  "
          f"-- {'beats' if bp['beats_naive_baseline'] else 'does NOT beat'} the naive baseline")
    print(f"  Log-loss   = {bp['log_loss']:.4f}  (naive 'always base rate' baseline = {bp['log_loss_naive_baseline']:.4f})  "
          f"-- {'beats' if bp['beats_naive_baseline_logloss'] else 'does NOT beat'} the naive baseline")
    print(f"  ROC-AUC = {bp['roc_auc']:.3f}  (0.5 = random ranking, 1.0 = perfect ranking)")
    print("  Brier score and log-loss both grade whether the probabilities themselves are honest (log-loss")
    print("  penalizes a confident wrong probability more harshly); ROC-AUC grades whether they rank broken")
    print("  deals above healthy ones, independent of any threshold. A CalibratedClassifierCV(isotonic)-wrapped")
    print("  version of this same classifier was tested and REJECTED -- see DESIGN DECISIONS point 9 for why.")

    print("\n=== STRESS TEST / SCENARIO ENGINE EXAMPLE -- see DESIGN DECISIONS point 8 ===")
    st = results["stress_test_example"]
    print(f"  deal: {st['ticker']}  |  shock applied: {st['macro_shocks_applied']}")
    b, s = st["baseline"], st["stressed"]
    print(f"  baseline  pred={b['pred_day1_return']:+.3f}  90%=[{b['pred_90pct_lower']:+.3f}, {b['pred_90pct_upper']:+.3f}]  "
          f"breach_prob={b['breach_probability']:.3f}")
    print(f"  stressed  pred={s['pred_day1_return']:+.3f}  90%=[{s['pred_90pct_lower']:+.3f}, {s['pred_90pct_upper']:+.3f}]  "
          f"breach_prob={s['breach_probability']:.3f}")
    print(f"  delta: pred={st['delta_pred_day1_return']:+.3f}  breach_prob={st['delta_breach_probability']:+.3f}  "
          f"interval half-width={st['delta_interval_half_width']:+.3f}")
    print("  Call stress_test_deal(deal_features, macro_shocks, context) directly for any other deal/shock --")
    print("  only vix_level and vix_30d_change are real, shockable features in this dataset (no fabricated SPY input).")

    print("\n=== REGRESSION (LOOCV) -- money left on the table (USD), full Ridge model ===")
    m = results["regression_money_left_on_table"]
    print(f"  MAE=${m['MAE']:,.0f}  RMSE=${m['RMSE']:,.0f}  Spearman rho={m['spearman_rho']:.3f}")

    print("\n=== 3-TIER RETURN CLASSIFICATION (LOOCV) -- broken / normal / extreme_pop ===")
    tc = results["return_tier_classification"]
    print(f"  class counts: {tc['class_counts']}")
    print(f"  macro F1 = {tc['macro_f1']:.3f}")
    for cls in tc["classes"]:
        r = tc["per_class_report"].get(cls, {})
        print(f"    {cls:14s}  precision={r.get('precision', float('nan')):.3f}  "
              f"recall={r.get('recall', float('nan')):.3f}  f1={r.get('f1-score', float('nan')):.3f}")
    print(f"  confusion matrix (rows=actual, cols=predicted, order={tc['classes']}):")
    for row in tc["confusion_matrix"]:
        print(f"    {row}")

    print("\n=== COST-SENSITIVE BROKEN-DEAL DETECTOR (nested LOOCV, 5x penalty on missed breaks) ===")
    cs = results["cost_sensitive_broken_detector"]
    print(f"  method: {cs['method']}")
    print(f"  actual broken deals: {cs['n_actual_broken']}  |  flagged: {cs['n_flagged_broken']}  |  "
          f"recall on broken={cs['recall_on_broken']:.3f}  precision={cs['precision_on_broken']:.3f}")
    if cs["full_Ridge_q2_negative_this_run"]:
        print(f"  NOTE: full_Ridge's own LOOCV Q2 is NEGATIVE this run ({cs['full_Ridge_q2_this_run']:+.3f}) -- this")
        print("  detector has no independent signal of its own (it thresholds full_Ridge's sign, see DESIGN")
        print("  DECISIONS point 4), so a weak run for full_Ridge mechanically drags this detector down too.")
        print("  A low recall/precision here on such a run is the SAME underlying instability, not a new bug.")

    print("\n=== ISOLATION FOREST ANOMALY DETECTION (unsupervised, fundamentals only) ===")
    iso = results["isolation_forest"]
    print(f"  contamination={iso['contamination_used']:.3f}  flagged={iso['n_flagged']}  "
          f"overlap with actual broken deals={iso['overlap_with_actual_broken']}/{cs['n_actual_broken']}")
    print(f"  flagged tickers: {iso['flagged_tickers']}")
    print(f"  actual broken tickers: {iso['actual_broken_tickers']}")

    print("\n=== LARGEST LOOCV MISSES (full Ridge model) ===")
    print(pred_table.head(5)[["ticker", "sector", "regime", "actual_day1_return", "pred_full_Ridge", "abs_error_full_ridge"]]
          .to_string(index=False))

    print("\n=== LASSO COEFFICIENTS, FULL SAMPLE (interpretive only; 0.0 = zeroed out by L1) ===")
    print(importances.head(20).to_string())
    n_zeroed = int((importances == 0).sum())
    print(f"  ({n_zeroed} of {len(importances)} coefficients zeroed out by L1 regularization)")


if __name__ == "__main__":
    results, pred_table, importances = run()
    print_report(results, pred_table, importances)
