"""
Deal-characteristic features: gross proceeds, underwriter reputation tier,
insider retention, and a few structural variables read off the S-1 cover
page / prospectus summary and capitalization table.

These are almost entirely hand-collected from the prospectus (the cover
page has offer price, shares offered, and lead underwriters; the
capitalization/beneficial-ownership tables have pre- and post-IPO share
counts). There is no clean public API for these, which is why the IPO
underpricing literature has historically been built on hand-collected
datasets (Jay Ritter's founder datasets are exactly this). This module
therefore centers on:

  1. `UNDERWRITER_RANK` -- the published Carter-Manaster / Loughran-Ritter
     underwriter reputation ranking (0-9 scale, 9 = most prestigious,
     e.g. Goldman Sachs, Morgan Stanley, JPMorgan). This is a real,
     citable, static lookup table (Ritter maintains and periodically
     updates it; see https://site.warrington.ufl.edu/ritter/ipo-data/ ,
     "Underwriter rankings" file). A compact version is embedded below
     covering the underwriters relevant to the current 28-IPO sample;
     extend it from Ritter's full table if you widen the sample further.

  2. Helper functions to compute proceeds, overhang, and retention once
     you have hand-collected the cover-page numbers into
     data/raw/deal_characteristics.csv (see that file's header for the
     exact fields to pull, and where on the S-1 to find them).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Loughran-Ritter underwriter rank, 0 (least prestigious) to 9 (most).
# Source: Jay Ritter's underwriter reputation rankings, an update of
# Carter & Manaster (1990) / Carter, Dark & Singh (1998). Populate/extend
# from the published table at site.warrington.ufl.edu/ritter/ipo-data/
# for any underwriter not listed here.
UNDERWRITER_RANK = {
    "goldman sachs": 9.0,
    "morgan stanley": 9.0,
    "j.p. morgan": 9.0,
    "jpmorgan": 9.0,
    "bofa securities": 8.9,
    "bank of america merrill lynch": 8.9,
    "citigroup": 8.9,
    "barclays": 8.7,
    "credit suisse": 8.6,
    "deutsche bank": 8.5,
    "jefferies": 8.0,
    "allen & company": 8.0,
    "ubs": 8.0,
    "wells fargo securities": 7.5,
    "rbc capital markets": 7.3,
    "cowen": 7.0,
    "piper sandler": 6.8,
    "william blair": 6.5,
}


def lookup_underwriter_rank(lead_underwriters: list[str]) -> float:
    """Average rank across a deal's lead-left / joint bookrunners. Unknown
    underwriters default to the sample median rank (a conservative,
    documented choice -- do not silently impute 0)."""
    ranks = [UNDERWRITER_RANK.get(u.strip().lower()) for u in lead_underwriters]
    known = [r for r in ranks if r is not None]
    if not known:
        return float(np.median(list(UNDERWRITER_RANK.values())))
    return float(np.mean(known))


def compute_deal_features(row: pd.Series) -> dict:
    """row must have: offer_price, shares_offered, shares_outstanding_post,
    lead_underwriters (list[str] or ';'-joined str), vc_backed (bool),
    prior_year_revenue, prior_year_revenue_growth_pct (optional),
    filing_range_low/filing_range_high (optional -- enables price_revision_pct),
    primary_shares/secondary_shares (optional -- enables secondary_share_pct)."""
    offer_price = float(row["offer_price"])
    shares_offered = float(row["shares_offered"])
    shares_out_post = float(row["shares_outstanding_post"])

    gross_proceeds = offer_price * shares_offered
    log_proceeds = np.log1p(gross_proceeds)

    # overhang = (shares outstanding post-IPO - shares offered) / shares offered
    # a common L&R-literature control: how much "dry powder" of unsold
    # insider shares exists relative to the float actually being offered
    overhang = (shares_out_post - shares_offered) / shares_offered if shares_offered else np.nan

    # insider retention = fraction of post-IPO shares NOT sold in the offering
    retention = (shares_out_post - shares_offered) / shares_out_post if shares_out_post else np.nan

    lead = row.get("lead_underwriters", "")
    if isinstance(lead, str):
        lead_list = [x for x in lead.split(";") if x.strip()]
    else:
        lead_list = list(lead) if lead else []
    underwriter_rank = lookup_underwriter_rank(lead_list)

    # Price revision (Hanley 1993 "partial adjustment" predictor): how far
    # the FINAL offer price moved from the midpoint of the preliminary
    # filing range disclosed weeks earlier on the S-1/A cover page. This is
    # the single strongest predictor in the classic underpricing literature
    # (underwriters who see strong book-building demand raise price only
    # partially, leaving the rest of the demand to show up as a first-day
    # pop) -- and one this project's earlier draft explicitly flagged as
    # missing (see model.py's original literature-baseline docstring).
    range_low = row.get("filing_range_low", np.nan)
    range_high = row.get("filing_range_high", np.nan)
    try:
        range_low = float(range_low)
        range_high = float(range_high)
        midpoint = (range_low + range_high) / 2.0
        price_revision_pct = (offer_price - midpoint) / midpoint if midpoint else np.nan
    except (TypeError, ValueError):
        midpoint, price_revision_pct = np.nan, np.nan

    # Primary vs. secondary share mix: what fraction of the offering was
    # existing holders cashing out (secondary) rather than the company
    # raising fresh capital (primary). High secondary selling at pricing is
    # associated in the literature with weaker first-day momentum (it can
    # read as an insider-exit signal rather than a growth-capital raise).
    primary = row.get("primary_shares", np.nan)
    secondary = row.get("secondary_shares", np.nan)
    try:
        primary = float(primary)
        secondary = float(secondary)
        total = primary + secondary
        secondary_share_pct = secondary / total if total else np.nan
    except (TypeError, ValueError):
        secondary_share_pct = np.nan

    return {
        "shares_offered": shares_offered,
        "gross_proceeds_usd": gross_proceeds,
        "log_gross_proceeds": log_proceeds,
        "share_overhang": overhang,
        "insider_retention_pct": retention,
        "underwriter_rank": underwriter_rank,
        "vc_backed": bool(row.get("vc_backed", False)),
        "prior_year_revenue_growth_pct": row.get("prior_year_revenue_growth_pct", np.nan),
        "is_foreign_private_issuer": bool(row.get("is_foreign_private_issuer", False)),
        "filing_range_midpoint": midpoint,
        "price_revision_pct": price_revision_pct,
        "secondary_share_pct": secondary_share_pct,
    }


def build_deal_feature_table(deal_csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(deal_csv_path)
    rows = []
    for _, row in df.iterrows():
        feats = compute_deal_features(row)
        feats["ticker"] = row["ticker"]
        rows.append(feats)
    return pd.DataFrame(rows)
