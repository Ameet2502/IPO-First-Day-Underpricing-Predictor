"""
Lightweight smoke tests that don't require network access -- run with:
    python -m pytest tests/ -q
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.edgar_fetch import (  # noqa: E402
    extract_section, RISK_FACTORS_START, MDNA_START, RISK_FACTORS_INTRO_RE,
    USE_OF_PROCEEDS_START, IPO_REGISTRATION_FORMS, _candidates_from_form_lists,
)
from src.text_features import (  # noqa: E402
    sentiment_ratios, LMDictionary, readability_features, use_of_proceeds_features,
    load_lm_dictionary,
)
from src import text_features as tf  # noqa: E402
from src.deal_features import lookup_underwriter_rank, compute_deal_features  # noqa: E402
from src import market_features as mf  # noqa: E402
from src import model as model_mod  # noqa: E402
from src import discover_ipo_candidates as dic  # noqa: E402


def test_extract_section_finds_second_occurrence():
    doc = (
        "TABLE OF CONTENTS\nRisk Factors ... 12\n"
        + "x" * 50
        + "\nRISK FACTORS\nInvesting in our common stock involves a high degree of risk. "
        + "Blah " * 500
        + "\nUSE OF PROCEEDS\nWe intend to use the net proceeds..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=100)
    assert "high degree of risk" in section
    assert "USE OF PROCEEDS" not in section


def test_extract_section_prefers_real_heading_over_dense_inline_mention():
    """Regression test for the second real bug hit in production: a
    Prospectus Summary paragraph mentioning 'Risk Factors' inline, inside
    one long unbroken sentence (no newlines), scored HIGHER on raw prose
    density than the real heading -- because the real section's own body
    is broken up by bullet subheadings and therefore has more newlines
    nearby. A genuine standalone heading line must win regardless."""
    dense_mention = (
        "Before investing in our common stock you should carefully consider "
        "the information set forth under the heading Risk Factors beginning "
        "on page 12 of this prospectus together with our financial "
        "statements and the related notes and the other information "
        "contained in this prospectus before deciding whether to purchase "
        "shares of our common stock in this offering. "
    ) * 3  # one long dense paragraph, effectively zero newlines
    doc = (
        "PROSPECTUS SUMMARY\n" + dense_mention +
        "\nRISK FACTORS\n"
        "Investing in our common stock involves a high degree of risk.\n"
        "Risks Related to Our Business\n"
        + ("We face intense competition. " * 60) +
        "\nRisks Related to Our Common Stock\n"
        + ("Our stock price may be volatile. " * 60) +
        "\nUSE OF PROCEEDS\nWe intend to use the net proceeds..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=500)
    assert section.startswith("RISK FACTORS")
    assert "high degree of risk" in section
    assert "USE OF PROCEEDS" not in section
    assert len(section) > 2000


def test_extract_section_intro_pattern_beats_cover_page_pointer_sentence():
    """Regression test for the real BMBL/BIRK/CAVA bug: a cover-page or
    Prospectus Summary pointer sentence like 'See "Risk Factors" beginning
    on page 28' can get chopped onto its own short line by surrounding
    quote-mark HTML, passing the standalone-heading check just like the
    real heading does -- and can score just as high on local text density
    (verified directly against real filings, not assumed). Only the real
    section opens with self-referential boilerplate ('...described
    below...'); a pointer sentence talks about the section, it doesn't
    open it. Without intro_pattern this doc would incorrectly grab the
    cover-page bullet."""
    doc = (
        # No "PROSPECTUS SUMMARY" standalone-line marker in this doc --
        # matching the REAL BMBL/BIRK filings, where that section is
        # titled differently (just "Summary") and so
        # `_toc_exclusion_end` finds nothing to exclude (toc_end=0). That
        # means TOC-region exclusion does NOT filter out the cover-page
        # bullet below; only intro_pattern does. (A doc WITH a detectable
        # Prospectus Summary marker is already covered by
        # test_extract_section_excludes_table_rendered_toc_entry.)
        "COVER PAGE TEXT. Investing in our common stock involves risks. See \"\n"
        "Risk Factors\n"  # <-- chopped onto its own line by quote-mark HTML
        "\" beginning on page 28 of this prospectus for a discussion of factors "
        "you should consider before investing. " + ("Filler cover text. " * 30) +
        "\nTABLE OF CONTENTS\nRisk Factors\n28\nUse of Proceeds\n40\n"
        # long enough gap that INTRO_CHECK_WINDOW (600 chars) from the TOC
        # entry above does NOT reach all the way into the real section's
        # own intro sentence below -- otherwise this test would spuriously
        # "pass" for the wrong reason (window leakage), not because the
        # TOC entry was correctly rejected.
        "\nCOMPANY OVERVIEW\nOur company is great. " + ("Word " * 300) +
        "\nRISK FACTORS\n"
        "Investing in our common stock involves a high degree of risk. You "
        "should carefully consider all of the risks and uncertainties "
        "described below before deciding to invest.\n"
        + ("We face intense competition in our industry. " * 80) +
        "\nUSE OF PROCEEDS\nWe intend to use the net proceeds..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=500, intro_pattern=RISK_FACTORS_INTRO_RE)
    assert section.startswith("RISK FACTORS")
    assert "intense competition" in section
    assert "beginning on page 28" not in section
    assert "USE OF PROCEEDS" not in section
    assert len(section) > 2000


def test_extract_section_excludes_table_rendered_toc_entry():
    """Regression test for the real bug hit in production (confirmed by
    directly reproducing it, see debug_extraction.py history): when a TOC
    is rendered as an HTML table, the title and its page number land on
    SEPARATE lines (each table cell becomes its own text line via
    BeautifulSoup's get_text), so the title's own line has no digits on
    it and passes the plain standalone-heading check. Structural
    TOC-region detection (table of contents -> prospectus summary) is
    what correctly excludes it."""
    doc = (
        "TABLE OF CONTENTS\nRisk Factors\n23\nSpecial Note\n45\n"
        "\nPROSPECTUS SUMMARY\nOur company is great. " + "Word " * 50 +
        "\nRISK FACTORS\n"
        + ("Real content discussing our business risks in detail. " * 80)
        + "\nUSE OF PROCEEDS\nWe intend to use the net proceeds..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=500)
    assert section.startswith("RISK FACTORS")
    assert "Real content discussing" in section
    assert "USE OF PROCEEDS" not in section
    assert len(section) > 2000


def test_extract_section_uses_earliest_heading_not_a_later_running_header_repeat():
    """Regression test for the CAVA case: a section title that repeats as
    a running page header throughout the section's own long body must not
    cause the extractor to jump to a LATE repeat (picking by density could
    land near the section's end and extract almost nothing)."""
    body_part_1 = "We face intense competition in our industry. " * 60
    body_part_2 = "Our growth strategy may not be successful. " * 60
    doc = (
        "RISK FACTORS\n" + body_part_1 +
        "\nRISK FACTORS\n" +  # running header repeat, mid-section
        body_part_2 +
        "\nUSE OF PROCEEDS\nWe intend to use the net proceeds..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=500)
    assert "intense competition" in section  # from body_part_1 -- must not be skipped
    assert "growth strategy" in section
    assert "USE OF PROCEEDS" not in section


def test_mdna_pattern_matches_curly_apostrophe():
    """Regression test: real EDGAR filings almost always render the
    heading with a curly/smart right-single-quote (U+2019), e.g.
    'Management’s Discussion and Analysis' -- not a straight
    apostrophe. A straight-quote-only regex silently matches nothing on
    real filings, which is what caused mdna_text to come back empty for
    16 of 18 companies in production."""
    text = "MANAGEMENT’S DISCUSSION AND ANALYSIS OF FINANCIAL CONDITION"
    assert MDNA_START.search(text) is not None
    # straight apostrophe and no-apostrophe variants must still work too
    assert MDNA_START.search("Management's Discussion and Analysis") is not None
    assert MDNA_START.search("Managements Discussion and Analysis") is not None


def test_extract_section_does_not_stop_at_internal_business_subheading():
    """Regression test for the real bug hit in production: an unanchored
    search for 'business' matched Risk Factors subheadings like 'Risks
    Related to Our Business and Industry' (which appear constantly inside
    the section itself) and cut the section off after only ~2-3k chars.
    The real standalone 'BUSINESS' section heading elsewhere in the
    filing should still correctly end the section."""
    doc = (
        "RISK FACTORS\nInvesting in our common stock involves risk.\n"
        "Risks Related to Our Business and Industry\n"
        + ("Our business faces significant competition. " * 80)
        + "\nRisks Related to Ownership of Our Common Stock\n"
        + ("Our stock price may be volatile. " * 80)
        + "\nBUSINESS\nWe are a leading provider of..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=500)
    assert "Risks Related to Our Business and Industry" in section
    assert "Risks Related to Ownership" in section
    assert "We are a leading provider" not in section
    assert len(section) > 3000


def test_extract_section_skips_toc_and_cross_reference_mentions():
    """Three mentions of the section title -- a TOC listing, an inline
    cross-reference sentence elsewhere in the doc, and the real heading --
    should still land on the real one, not just 'the second occurrence'."""
    doc = (
        "TABLE OF CONTENTS\nRisk Factors ... 12\nBusiness ... 45\n"
        "PROSPECTUS SUMMARY\nOur company is great. " + "Word " * 50 +
        " You should carefully consider the Risk Factors described elsewhere "
        "in this prospectus before investing. " + "Word " * 50 +
        "\nRISK FACTORS\nInvesting in our common stock involves a high degree of risk. "
        + "Blah " * 800
        + "\nUSE OF PROCEEDS\nWe intend to use the net proceeds..."
    )
    section = extract_section(doc, RISK_FACTORS_START, min_len=500)
    assert section.startswith("RISK FACTORS")
    assert "high degree of risk" in section
    assert "USE OF PROCEEDS" not in section
    assert len(section) > 2000


def test_sentiment_ratios_basic():
    lm = LMDictionary(negative={"risk", "loss"}, positive={"growth"}, uncertainty={"may"}, litigious=set())
    text = "Our business faces risk and loss but also growth. We may expand."
    r = sentiment_ratios(text, lm)
    assert r["lm_negative_pct"] > 0
    assert r["lm_positive_pct"] > 0
    assert r["lm_net_tone"] == r["lm_positive_pct"] - r["lm_negative_pct"]


def test_readability_nonzero_for_real_text():
    text = (
        "This is a simple sentence. This is another one. And a third, slightly "
        "longer sentence here. Here is a fourth sentence to pad out the length. "
        "And a fifth one for good measure, just to be safe about the minimum."
    )
    feats = readability_features(text)
    assert feats["avg_sentence_length"] > 0
    assert feats["gunning_fog"] > 0


def test_load_lm_dictionary_falls_back_when_real_file_has_zero_categorized_words(monkeypatch, tmp_path):
    """Regression test for a real bug found on a live run: a file existed at
    LM_DICT_PATH, was read with no exceptions raised, but its category
    columns were named differently than expected ('negative'/'positive'
    instead of 'Negative'/'Positive') -- so every `row.get('Negative', 0)`
    silently returned the 0 default, producing a dictionary with 0
    negative AND 0 positive words that STILL reported itself as the real,
    trusted dictionary (is_fallback=False). That's strictly worse than the
    honest fallback: every riskfactors_lm_* sentiment column downstream
    comes out uniformly 0.0 for the whole sample, silently, with no signal
    the sample is broken. This test builds exactly that malformed CSV
    (right 'Word' column, wrong category column names) and asserts the
    loader now detects the 0/0 outcome and falls back instead of lying
    about is_fallback."""
    bad_csv = tmp_path / "bad_lm_dict.csv"
    bad_csv.write_text(
        "Word,negative,positive,uncertainty,litigious\n"
        "LOSS,2009,0,0,0\n"
        "GROWTH,0,2009,0,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tf, "LM_DICT_PATH", bad_csv)
    lm = load_lm_dictionary()
    assert lm.is_fallback is True
    assert lm.negative == tf._FALLBACK_NEGATIVE
    assert lm.positive == tf._FALLBACK_POSITIVE


def test_load_lm_dictionary_accepts_correctly_named_columns(monkeypatch, tmp_path):
    """Sanity check the happy path still works: correct column names ('Word',
    'Negative', 'Positive', ...) produce a real, non-fallback dictionary."""
    good_csv = tmp_path / "good_lm_dict.csv"
    good_csv.write_text(
        "Word,Negative,Positive,Uncertainty,Litigious\n"
        "LOSS,2009,0,0,0\n"
        "GROWTH,0,2009,0,0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(tf, "LM_DICT_PATH", good_csv)
    lm = load_lm_dictionary()
    assert lm.is_fallback is False
    assert lm.negative == {"loss"}
    assert lm.positive == {"growth"}


def test_underwriter_rank_known_vs_unknown():
    known = lookup_underwriter_rank(["Goldman Sachs", "Morgan Stanley"])
    unknown = lookup_underwriter_rank(["Some Obscure Regional Broker"])
    assert known == 9.0
    assert unknown > 0  # falls back to median, not zero


def test_price_revision_pct_matches_hanley_partial_adjustment_formula():
    """SNOW priced at $120 against a final filing range of $100-$110
    (midpoint $105) -- a well-documented real "priced above range" case.
    price_revision_pct should be (120-105)/105 = +14.29%, the Hanley
    (1993) partial-adjustment predictor this iteration of the pipeline
    added after the first version explicitly flagged it as missing."""
    row = pd.Series({
        "offer_price": 120.0, "shares_offered": 28_000_000, "shares_outstanding_post": 276_694_828,
        "lead_underwriters": "Goldman Sachs;Morgan Stanley", "vc_backed": True,
        "prior_year_revenue_growth_pct": 174.0, "is_foreign_private_issuer": False,
        "filing_range_low": 100.0, "filing_range_high": 110.0,
        "primary_shares": 28_000_000, "secondary_shares": 0,
    })
    feats = compute_deal_features(row)
    assert feats["price_revision_pct"] == pytest.approx((120.0 - 105.0) / 105.0, rel=1e-6)
    assert feats["secondary_share_pct"] == 0.0


def test_secondary_share_pct_for_all_secondary_deal():
    """CRBG was a pure carve-out secondary sale (AIG selling 80,000,000
    shares, the company itself issuing none) -- secondary_share_pct must
    come out to exactly 1.0, not some partial-credit value."""
    row = pd.Series({
        "offer_price": 21.0, "shares_offered": 80_000_000, "shares_outstanding_post": 645_000_000,
        "lead_underwriters": "Morgan Stanley", "vc_backed": False,
        "prior_year_revenue_growth_pct": 55.3, "is_foreign_private_issuer": False,
        "filing_range_low": 21.0, "filing_range_high": 24.0,
        "primary_shares": 0, "secondary_shares": 80_000_000,
    })
    feats = compute_deal_features(row)
    assert feats["secondary_share_pct"] == pytest.approx(1.0)


def test_return_tier_cut_points():
    """Regression test for the 3-tier reformulation that replaced the
    original binary sign classifier (which was undermined by a 15/3 class
    imbalance). Broken < 0%, normal 0-50%, extreme_pop > 50%."""
    df = pd.DataFrame({
        "day1_return": [-0.05, 0.0, 0.25, 0.50, 0.51, 1.2],
        "day1_close": [1, 1, 1, 1, 1, 1], "offer_price": [1, 1, 1, 1, 1, 1],
    })
    out = model_mod._add_derived_targets(df)
    assert out["return_tier"].tolist() == ["broken", "normal", "normal", "normal", "extreme_pop", "extreme_pop"]


def test_embedding_pca_is_refit_per_fold_not_shared_across_holdout():
    """Regression test for the real leakage bug in the first iteration of
    this pipeline: FinBERT embeddings used to be PCA-reduced ONCE on all 18
    rows before the LOOCV split, so a held-out row's own value partly
    determined the axes it was projected onto. The fix wraps PCA in a
    ColumnTransformer rebuilt fresh by `_embedding_pca_pipeline` every time
    the LOOCV loop calls the estimator factory. This test proves two
    different training folds (which overlap in all rows but one) produce
    DIFFERENT fitted PCA components -- if a whole-sample PCA were reused
    across folds instead, the components would be identical."""
    rng = np.random.RandomState(0)
    n = 10
    emb_cols = [f"emb_{i}" for i in range(6)]
    other_cols = ["log_gross_proceeds"]
    X = pd.DataFrame(rng.normal(size=(n, len(emb_cols))), columns=emb_cols)
    X["log_gross_proceeds"] = rng.normal(size=n)
    y = pd.Series(rng.normal(size=n))

    pipe_a = model_mod._embedding_pca_pipeline(emb_cols, other_cols, model_mod.Ridge(alpha=1.0))
    pipe_a.fit(X.iloc[:9], y.iloc[:9])  # drop row 9
    comp_a = pipe_a.named_steps["features"].named_transformers_["emb"].named_steps["pca"].components_.copy()

    pipe_b = model_mod._embedding_pca_pipeline(emb_cols, other_cols, model_mod.Ridge(alpha=1.0))
    pipe_b.fit(X.iloc[1:], y.iloc[1:])  # drop row 0 instead
    comp_b = pipe_b.named_steps["features"].named_transformers_["emb"].named_steps["pca"].components_.copy()

    assert not np.allclose(comp_a, comp_b), (
        "PCA components were identical across two different training folds -- "
        "this means PCA is NOT being refit per-fold as intended."
    )


def test_fetch_vix_series_falls_back_to_yahoo_when_fred_unreachable(monkeypatch):
    """Regression test for the real production bug: FRED timed out on all
    3 retries from a Colab session that could reach EDGAR and Yahoo/Stooq
    fine in the same run -- a single unreachable host, not a transient
    blip, so fetch_vix_series must fail over to a different source
    (Yahoo's '^VIX' index) rather than just erroring out."""

    def _boom():
        raise mf.requests.exceptions.ReadTimeout("simulated FRED timeout")

    fake_close = pd.Series(
        [15.0, 16.5, 14.2],
        index=pd.to_datetime(["2023-01-03", "2023-01-04", "2023-01-05"]),
        name="Close",
    )

    monkeypatch.setattr(mf, "_fetch_vix_series_fred", _boom)
    monkeypatch.setattr(mf, "_fetch_daily_ohlc_yahoo", lambda ticker: pd.DataFrame({"Close": fake_close}))

    result = mf.fetch_vix_series()
    assert list(result.values) == [15.0, 16.5, 14.2]


def test_use_of_proceeds_extraction_finds_section_with_start_pattern():
    """Regression test for item 4.3 of the institutional-review roadmap:
    Use of Proceeds extraction should find the real section body (long
    prose, mentions how proceeds will be used), not a cover-page pointer
    sentence or table-of-contents entry."""
    filler = "Lorem ipsum dolor sit amet, risk factor language. " * 40
    full_text = (
        "TABLE OF CONTENTS\n"
        "Use of Proceeds .......... 45\n"
        "PROSPECTUS SUMMARY\n"
        + filler +
        "\nUse of Proceeds\n"
        "We estimate that the net proceeds from this offering will be "
        "approximately $500 million. We intend to use the net proceeds "
        "from this offering to repay outstanding borrowings under our "
        "term loan credit facility, with the remainder for working "
        "capital and general corporate purposes. " * 5 +
        "\nDividend Policy\n" + filler
    )
    section = extract_section(full_text, USE_OF_PROCEEDS_START, min_len=300)
    assert "net proceeds" in section
    assert "Dividend Policy" not in section
    assert "Lorem ipsum" not in section


def test_use_of_proceeds_features_debt_repayment_lean():
    """A PE-carve-out-style Use of Proceeds section (debt paydown language)
    should score with a positive debt-funding lean; a growth-company-style
    section (R&D/working capital language) should score negative."""
    debt_text = (
        "We intend to use the net proceeds from this offering to repay "
        "outstanding indebtedness under our term loan and credit facility, "
        "and to redeem a portion of our outstanding notes. Any remaining "
        "proceeds will be used to pay down other borrowings."
    )
    growth_text = (
        "We intend to use the net proceeds from this offering for working "
        "capital and general corporate purposes, including research and "
        "development, sales and marketing, and capital expenditures to "
        "fund our growth and expand our operations."
    )
    debt_feats = use_of_proceeds_features(debt_text)
    growth_feats = use_of_proceeds_features(growth_text)
    assert debt_feats["proceeds_debt_funding_lean"] > 0
    assert growth_feats["proceeds_debt_funding_lean"] < 0
    assert debt_feats["proceeds_text_available"] is True

    empty_feats = use_of_proceeds_features("")
    assert empty_feats["proceeds_text_available"] is False
    assert np.isnan(empty_feats["proceeds_debt_funding_lean"])


def test_looks_non_operating_flags_spac_and_fund_names_not_real_companies():
    """Regression test for the n=50+ scaling tool (item 4.4): Form 424B4 is
    also used by SPACs, closed-end funds/trusts, and note programs for
    routine prospectus filings that are not IPO underpricing events. This
    cheap name-based triage should flag those while leaving ordinary
    operating-company names alone."""
    assert dic._looks_non_operating("Acme Acquisition Corp")
    assert dic._looks_non_operating("Global Opportunities Fund")
    assert dic._looks_non_operating("Structured Note Program Trust")
    assert not dic._looks_non_operating("Snowflake Inc")
    assert not dic._looks_non_operating("CAVA Group Inc")


def test_parse_display_name_handles_all_three_edgar_formats():
    """Regression test for the ticker-resolution bug found on the first real
    (non-sandbox) run of discover_ipo_candidates.py: an earlier version
    assumed a top-level scalar _source['cik'] field that does not exist
    (the real field is 'ciks', a list), so every row's CIK -- and therefore
    every ticker -- came back empty. This locks in the fix: parsing the
    ticker and/or CIK back out of EDGAR's display_names string, which comes
    in three shapes seen in the live API response."""
    # ticker + CIK both present
    ticker, cik = dic._parse_display_name("New Fortress Energy LLC (NFE) (CIK 0001749723)")
    assert ticker == "NFE"
    assert cik == "0001749723"
    # ticker only, no CIK suffix
    ticker, cik = dic._parse_display_name("COGNITION THERAPEUTICS INC (CGTX)")
    assert ticker == "CGTX"
    assert cik == ""
    # CIK only, no ticker (company wasn't listed under a ticker as of filing)
    ticker, cik = dic._parse_display_name("Natur International Corp. (CIK 0001552845)")
    assert ticker == ""
    assert cik == "0001552845"


def test_ipo_registration_forms_include_reit_s11():
    """Regression test for a real finding from running the IPO-vs-follow-on
    resolver at scale: a cluster of unambiguous real IPOs (Invitation
    Homes, NETSTREIT, Broadstone Net Lease, Phillips Edison, and more) all
    came back no_s1_found=True even though they genuinely IPO'd, because
    REITs register on Form S-11, not S-1/F-1 -- SEC requires it for real
    estate issuers. _candidates_from_form_lists must pick an S-11 up as an
    IPO registration statement, and correctly still skip an unrelated S-3
    (the shelf-registration form actual follow-on offerings use)."""
    assert "S-11" in IPO_REGISTRATION_FORMS
    assert "S-11/A" in IPO_REGISTRATION_FORMS
    out = _candidates_from_form_lists(
        forms=["S-3", "S-11", "S-11/A"],
        accessions=["0001", "0002", "0003"],
        dates=["2020-01-01", "2019-06-01", "2019-08-01"],
        primary_docs=["a.htm", "b.htm", "c.htm"],
    )
    forms_found = {c[1] for c in out}
    assert forms_found == {"S-11", "S-11/A"}  # the S-3 (shelf/follow-on) must be excluded


def test_resolve_ipo_pricing_filings_separates_ipo_from_followon_424b4s(monkeypatch):
    """Regression test for a real finding from the first live run of the
    scaling tool: some small-cap CIKs file Form 424B4 dozens of times over
    the years (follow-on/shelf offerings), and nothing in EDGAR's search
    index itself flags those extra filings as non-IPO events. This checks
    that resolve_ipo_pricing_filings() (1) finds the one 424B4 nearest-after
    a company's S-1 and marks only that one is_likely_ipo_pricing, (2)
    leaves later same-CIK 424B4s unmarked, and (3) flags a CIK with no S-1
    at all (no_s1_found) rather than guessing."""

    def fake_find_s1_filing(cik10, ticker):
        if cik10 == "0000880242":  # BioLargo: has a real S-1, filed long before any of these rows
            return dic.ef.FilingRef(ticker=ticker, cik=cik10, accession_no="0000-old",
                                     form_type="S-1", filing_date="2010-01-01", primary_doc="x.htm")
        return None  # e.g. a direct listing or an unrecognized foreign registration form

    monkeypatch.setattr(dic.ef, "find_s1_filing", fake_find_s1_filing)

    df = pd.DataFrame([
        # BioLargo: 3 follow-on 424B4s over the years -- only the one closest
        # after the S-1 (still ~9 years later, but it's the "first in our
        # window" one) within max_days_after_s1 should be marked. Use a
        # tight window here to make the "no eligible row" case checkable too.
        {"cik": 880242, "ticker": "BLGO", "company_name": "BioLargo, Inc.",
         "filing_date": "2019-05-23", "accession_no": "0001", "form_type": "424B4",
         "ticker_needs_manual_lookup": False, "likely_non_ipo_424b4": False},
        {"cik": 880242, "ticker": "BLGO", "company_name": "BioLargo, Inc.",
         "filing_date": "2019-09-13", "accession_no": "0002", "form_type": "424B4",
         "ticker_needs_manual_lookup": False, "likely_non_ipo_424b4": False},
        # A genuine new IPO: S-1-less in this fake, so it should be flagged no_s1_found.
        {"cik": 9999999, "ticker": "NEWCO", "company_name": "Newco Direct Listing Inc",
         "filing_date": "2024-01-01", "accession_no": "0003", "form_type": "424B4",
         "ticker_needs_manual_lookup": False, "likely_non_ipo_424b4": False},
    ])
    out = dic.resolve_ipo_pricing_filings(df, max_days_after_s1=100000)
    blgo = out[out["cik"] == 880242].sort_values("filing_date")
    assert blgo["is_likely_ipo_pricing"].sum() == 1  # only one of the two marked
    assert blgo.iloc[0]["is_likely_ipo_pricing"] == True  # noqa: E712 -- the earlier of the two
    assert blgo.iloc[1]["is_likely_ipo_pricing"] == False  # noqa: E712 -- the follow-on

    newco = out[out["cik"] == 9999999].iloc[0]
    assert newco["no_s1_found"] == True  # noqa: E712
    assert newco["is_likely_ipo_pricing"] == False  # noqa: E712


def test_refresh_unresolved_ipo_pricing_filings_only_touches_previously_missing(monkeypatch):
    """After a fix that changes which registration forms count (e.g. adding
    S-11 for REITs), re-running the full ~1700-company S-1 resolver from
    scratch just to pick up a handful of newly-recognized companies wastes
    a lot of EDGAR round-trips. refresh_unresolved_ipo_pricing_filings()
    must retry ONLY rows previously flagged no_s1_found=True, and must
    leave every already-resolved row completely alone -- including not
    even calling find_s1_filing for it."""
    calls = []

    def fake_find_s1_filing(cik10, ticker):
        calls.append(cik10)
        if cik10 == "0001687229":  # Invitation Homes: now resolves thanks to the S-11 fix
            return dic.ef.FilingRef(ticker=ticker, cik=cik10, accession_no="0000-invh",
                                     form_type="S-11", filing_date="2019-01-15", primary_doc="x.htm")
        return None  # still genuinely unresolved

    monkeypatch.setattr(dic.ef, "find_s1_filing", fake_find_s1_filing)

    df = pd.DataFrame([
        # already resolved on a prior run -- must NOT be retried or altered.
        {"cik": 880242, "ticker": "BLGO", "filing_date": "2019-05-23",
         "is_likely_ipo_pricing": True, "no_s1_found": False, "s1_filing_date": "2010-01-01",
         "days_since_s1": 3430},
        # previously unresolved, now resolvable (the REIT case).
        {"cik": 1687229, "ticker": "INVH", "filing_date": "2019-03-21",
         "is_likely_ipo_pricing": False, "no_s1_found": True, "s1_filing_date": "",
         "days_since_s1": pd.NA},
        # previously unresolved, still not resolvable -- stays flagged.
        {"cik": 7332, "ticker": "SWN", "filing_date": "2021-12-13",
         "is_likely_ipo_pricing": False, "no_s1_found": True, "s1_filing_date": "",
         "days_since_s1": pd.NA},
    ])
    out = dic.refresh_unresolved_ipo_pricing_filings(df)

    assert "0000880242" not in calls  # untouched row's CIK was never even looked up
    invh = out.loc[out["cik"] == 1687229].iloc[0]
    assert invh["no_s1_found"] == False  # noqa: E712
    assert invh["is_likely_ipo_pricing"] == True  # noqa: E712
    swn = out.loc[out["cik"] == 7332].iloc[0]
    assert swn["no_s1_found"] == True  # noqa: E712 -- still unresolved, left as-is
    blgo = out.loc[out["cik"] == 880242].iloc[0]
    assert blgo["is_likely_ipo_pricing"] == True  # noqa: E712 -- unchanged


def test_attach_tickers_flags_unresolvable_ciks_for_manual_lookup(monkeypatch):
    """Ticker resolution must (1) prefer the ticker already parsed out of
    EDGAR's own display_names string, (2) fall back to a CIK-map join only
    when that's empty, and (3) flag -- never silently drop or mis-tag -- a
    candidate that resolves from neither source (pre-listing filer, or an
    ADR/foreign issuer the map doesn't carry)."""
    monkeypatch.setattr(
        dic.ef, "load_ticker_cik_map",
        lambda: {"CAVA": "0001057379"},
    )
    df = pd.DataFrame([
        # ticker already recovered from display_names -- CIK map isn't even consulted.
        {"cik": "0001640147", "ticker_from_display_name": "SNOW", "company_name": "Snowflake Inc",
         "filing_date": "2020-09-16", "accession_no": "0001", "form_type": "424B4"},
        # display_names had a CIK but no ticker suffix -- falls back to the CIK-map join.
        {"cik": "0001057379", "ticker_from_display_name": "", "company_name": "CAVA Group Inc",
         "filing_date": "2023-06-15", "accession_no": "0002", "form_type": "424B4"},
        # resolves from neither source -- must be flagged for manual lookup.
        {"cik": "0009999999", "ticker_from_display_name": "", "company_name": "Unknown Newco Inc",
         "filing_date": "2024-01-01", "accession_no": "0003", "form_type": "424B4"},
    ])
    out = dic.attach_tickers(df)
    assert out.loc[out["cik"] == "0001640147", "ticker"].iloc[0] == "SNOW"
    assert out.loc[out["cik"] == "0001057379", "ticker"].iloc[0] == "CAVA"
    assert out.loc[out["cik"] == "0009999999", "ticker_needs_manual_lookup"].iloc[0] == True  # noqa: E712


def test_first_day_return_refuses_a_bar_from_a_later_day():
    """Regression test for the v21 target bug: price history that starts the
    day AFTER the IPO must not be treated as day 1."""
    from src import market_features as mf
    ohlc = pd.DataFrame(
        {"Open": [135.0, 130.0], "Close": [157.3, 139.0]},
        index=pd.to_datetime(["2020-12-11", "2020-12-14"]),
    )
    r = mf.first_day_return(68.0, ohlc, "2020-12-10")
    assert np.isnan(r["day1_return"]) and np.isnan(r["day1_close"])
    assert r["day1_bar_date"] == pd.Timestamp("2020-12-11")

    ohlc_ok = pd.DataFrame({"Open": [146.0], "Close": [144.71]}, index=pd.to_datetime(["2020-12-10"]))
    ok = mf.first_day_return(68.0, ohlc_ok, "2020-12-10")
    assert ok["day1_return"] == pytest.approx(144.71 / 68.0 - 1)


def test_verified_day1_close_overrides_downloaded_and_recomputes_heat(tmp_path):
    from src import build_dataset as bd
    deals = tmp_path / "deals.csv"
    pd.DataFrame({"ticker": ["A", "B"], "day1_close": [12.0, None]}).to_csv(deals, index=False)
    ds = pd.DataFrame({
        "ticker": ["A", "B"], "ipo_date": ["2021-01-01", "2021-02-01"],
        "offer_price": [10.0, 20.0], "day1_open": [15.0, 21.0], "day1_open_pop": [0.5, 0.05],
        "day1_close": [16.0, 22.0], "day1_return": [0.6, 0.1],
    })
    out = bd.apply_verified_day1_closes(ds, deals)
    a, b = out.set_index("ticker").loc["A"], out.set_index("ticker").loc["B"]
    assert a["day1_return"] == pytest.approx(0.2) and a["day1_price_source"] == "hand_verified"
    assert np.isnan(a["day1_open"])                      # downloaded bar disagreed, so its open is dropped
    assert b["day1_return"] == pytest.approx(0.1) and b["day1_price_source"] == "downloaded"
    assert b["sector_heat_avg_return_90d"] == pytest.approx(0.2)   # heat uses A's corrected return
