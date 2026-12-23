"""
Candidate discovery tool for scaling the sample past n=28 (item 4.4 of the
institutional-review roadmap: "automated EDGAR 424B4 scraper"). The
sample has already been grown once by hand using this tool's output (from
an original n=18 to the current n=28); this remains the recommended path
to grow it further.

WHAT THIS DOES: queries SEC EDGAR's full-text search index for every Form
424B4 (final prospectus, filed once an IPO actually prices) filed by an
operating company in a given date range, resolves each filer's as-of-filing
ticker (parsed from EDGAR's own display name, falling back to a join
against SEC's current ticker map), and writes a candidate CSV with
everything that's free and structured: ticker, company name, CIK, filing
date, accession number.

WHAT THIS DELIBERATELY DOES NOT DO: it does NOT auto-populate
deal_characteristics.csv. Offer price, filing range, primary/secondary
share split, shares outstanding post-IPO, lead underwriters, VC-backing,
and prior-year revenue growth are cover-page / cap-table / prospectus-
summary figures that do not live in any structured EDGAR field -- they
have to be read off each filing by a person (or a very carefully-checked
LLM pass with a human spot-check), exactly as the current 28-company
sample was built. Jay Ritter's own founder/IPO datasets exist precisely
because no clean API for this data exists. Auto-filling these fields from
a heuristic would silently reintroduce the kind of data error this project
already caught once (CPNG's shares_offered was wrong in the original
hand-collected sample until a research pass corrected it against the
actual 424B4 cover page).

Practical scale-up path this tool enables:
  1. Run this script over a date range (e.g. 2020-01-01..2024-12-31) to get
     a long list of real IPO candidates with tickers and filing dates.
  2. Filter out non-IPO users of Form 424B4. Two independent filters are
     applied automatically: a cheap name-based heuristic (SPAC/fund/trust/
     etc. in the company name), and -- the more important one, added after
     a real run showed 657 CIKs filing 424B4 more than once, one of them 25
     times -- an EDGAR S-1/F-1 lookup per company (resolve_ipo_pricing_filings())
     that separates the actual IPO-pricing 424B4 from later follow-on/shelf
     offerings by the same, already-public, company. Only rows with
     is_likely_ipo_pricing=True are real new-issue IPO candidates; manual
     review of that shortlist is still required.
  3. For each surviving candidate, hand-collect deal_characteristics.csv
     fields from the actual filing (this repo's edgar_fetch.py will fetch
     and cache the S-1/F-1 text for the Risk Factors / MD&A / Use of
     Proceeds NLP features automatically; the cap-table numbers still need
     a human read of the cover page and cap table).
  4. Add verified rows to data/raw/ipo_list.csv and
     data/raw/deal_characteristics.csv, then re-run
     `python -m src.build_dataset --mode live` and
     `python -m src.run_pipeline --mode live`.

This is shipped as ready-to-run tooling, not as an executed n=50+ dataset:
hand-verifying cap-table figures for 28 companies already took two
dedicated research passes; doing the same for 50+ is a much larger
undertaking than fits in the current "do the best on n=28, plus tooling
to scale further" scope. Running this script and reviewing its candidate
list is the recommended next step to actually grow the sample.

Usage (real internet required; not runnable inside this sandbox):
    python -m src.discover_ipo_candidates --start 2020-01-01 --end 2024-12-31 \
        --out data/raw/ipo_candidates.csv
"""
from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from . import edgar_fetch as ef

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"

# SEC's full-text search index only covers filings from 2001 onward, and
# paginates at 100 hits per request ("from" + fixed page size) -- this is a
# hard API limit, not a design choice made here.
PAGE_SIZE = 100
MAX_PAGES = 200  # safety cap: 20,000 hits: far more than any realistic date range needs

# Cheap, disclosed heuristics for filtering out 424B4s that are NOT IPOs.
# Form 424B4 is also used for follow-on/secondary offerings by companies
# already public, and by closed-end funds/trusts/SPACs for routine
# prospectus updates -- none of those are "IPO underpricing" events in the
# sense this project studies. These flags are a starting triage, not a
# substitute for manually checking each candidate's actual filing.
_NON_OPERATING_COMPANY_HINTS = (
    "fund", "trust", "acquisition corp", "acquisition corporation",
    "capital corp", "spac", "etf", "note program", "depositary",
)

# EDGAR full-text search's _source.display_names entries look like
# "COGNITION THERAPEUTICS INC (CGTX)" when a ticker is known, or
# "New Fortress Energy LLC (NFE) (CIK 0001749723)" / "Natur International
# Corp. (CIK 0001552845)" when the index additionally (or only) has a CIK
# suffix -- confirmed by direct inspection of the live API response, since
# an earlier version of this module incorrectly assumed a plain top-level
# "cik" string field (it's actually "ciks", a list) and silently produced
# an empty CIK for every single row as a result. This regex pulls the
# optional ticker and the CIK back out of the display name whenever the
# "ciks" field itself is empty or unusable, and -- more importantly --
# pulls the AS-OF-FILING ticker directly from EDGAR's own index, which is
# more reliable than joining against today's live ticker map for a company
# that has since delisted, been acquired, or changed its ticker symbol.
_DISPLAY_NAME_RE = re.compile(
    r"^(?P<name>.*?)\s*(?:\((?P<ticker>[A-Z][A-Z.\-]{0,5})\)\s*)?\(CIK\s*(?P<cik>\d{1,10})\)\s*$"
)
# Some display_names have ONLY a ticker suffix, no "(CIK ...)" at all, e.g.
# "COGNITION THERAPEUTICS INC (CGTX)" -- this second pattern catches those.
_DISPLAY_NAME_TICKER_ONLY_RE = re.compile(r"^(?P<name>.*?)\s*\((?P<ticker>[A-Z][A-Z.\-]{0,5})\)\s*$")


def _parse_display_name(display_name: str) -> tuple[str, str]:
    """Returns (ticker, cik_10digit) parsed out of one EDGAR display_names
    string, either of which may come back empty if not present in that
    particular entry. See _DISPLAY_NAME_RE's comment for why this is used
    instead of trusting a top-level "cik" field."""
    display_name = (display_name or "").strip()
    m = _DISPLAY_NAME_RE.match(display_name)
    if m:
        return (m.group("ticker") or "", m.group("cik").zfill(10))
    m = _DISPLAY_NAME_TICKER_ONLY_RE.match(display_name)
    if m:
        return (m.group("ticker") or "", "")
    return ("", "")


def search_424b4_filings(start: str, end: str) -> pd.DataFrame:
    """Pages through SEC EDGAR full-text search for every Form 424B4 filed
    in [start, end] (YYYY-MM-DD), returning one row per hit with whatever
    the search index exposes directly (company name, CIK, filing date,
    accession number) -- no per-filing download at this stage, so this is
    fast even over a multi-year window."""
    rows = []
    for page in range(MAX_PAGES):
        params = {
            "forms": "424B4",
            "startdt": start,
            "enddt": end,
            "from": page * PAGE_SIZE,
        }
        resp = ef._get(ef.FULLTEXT_SEARCH_URL, params=params)
        data = resp.json()
        hits = data.get("hits", {}).get("hits", [])
        if not hits:
            break
        for h in hits:
            src = h.get("_source", {})
            display_name = (src.get("display_names") or [""])[0]
            ticker_from_name, cik_from_name = _parse_display_name(display_name)
            # "ciks" (plural) is the real top-level field EDGAR returns --
            # a list of CIK strings, usually with one element. Prefer it
            # when present; fall back to the display-name-parsed CIK
            # otherwise (both are cross-checked in a smoke test).
            ciks_field = src.get("ciks") or []
            cik = str(ciks_field[0]).zfill(10) if ciks_field else cik_from_name
            rows.append({
                "cik": cik,
                "ticker_from_display_name": ticker_from_name,
                "company_name": display_name,
                "filing_date": src.get("file_date", ""),
                "accession_no": h.get("_id", "").split(":")[0],
                "form_type": src.get("form", ""),
            })
        total = data.get("hits", {}).get("total", {}).get("value", 0)
        logger.info("Fetched page %d (%d/%d hits so far)", page, len(rows), total)
        if len(rows) >= total:
            break
        time.sleep(ef.SLEEP_SECONDS)
    return pd.DataFrame(rows)


def _looks_non_operating(company_name: str) -> bool:
    name = (company_name or "").lower()
    return any(hint in name for hint in _NON_OPERATING_COMPANY_HINTS)


def attach_tickers(df: pd.DataFrame) -> pd.DataFrame:
    """Ticker resolution, in priority order: (1) the ticker EDGAR's own
    search index already carries in display_names as of the filing date --
    the most reliable source, since it doesn't depend on the company still
    being listed under that symbol today; (2) a fallback join of this row's
    CIK against SEC's current company_tickers.json map, for rows where
    display_names had a CIK but no ticker. Some legitimate IPO filers
    genuinely have neither (pre-listing at filing time, or an identifier
    SEC's map doesn't carry) -- those rows come back with an empty ticker
    and are flagged for manual lookup rather than silently dropped."""
    df = df.copy()
    ticker = df["ticker_from_display_name"].fillna("")

    missing = ticker == ""
    if missing.any():
        cik_to_ticker: dict[str, str] = {}
        ticker_map = ef.load_ticker_cik_map()
        for tkr, cik in ticker_map.items():
            cik_to_ticker.setdefault(cik, tkr)  # first ticker wins on CIK collisions (rare)
        fallback = df.loc[missing, "cik"].map(cik_to_ticker).fillna("")
        ticker = ticker.copy()
        ticker.loc[missing] = fallback

    df["ticker"] = ticker
    df["ticker_needs_manual_lookup"] = df["ticker"] == ""
    return df


def resolve_ipo_pricing_filings(df: pd.DataFrame, max_days_after_s1: int = 400) -> pd.DataFrame:
    """Tells an actual IPO-pricing 424B4 apart from a follow-on/shelf-
    offering 424B4 filed by a company that has already been public for
    years -- a real problem discovered by running this tool against live
    data: at n=4062 raw hits, 657 CIKs show up more than once (one filer
    appeared 25 times), and manual inspection showed these are small/micro-
    cap companies doing repeated secondary offerings (e.g. American
    BriVision / ABVC Biopharma, BioLargo, CHF Solutions), not new issuers.
    Nothing in EDGAR's full-text search index itself distinguishes "IPO
    424B4" from "follow-on 424B4" -- both use the identical form type.

    The fix reuses find_s1_filing() -- the exact same lookup already used
    to source the hand-verified 18-company sample -- applied at scale: an
    IPO always has a prior S-1 (or F-1 for a foreign private issuer)
    registration statement; a follow-on/shelf offering by an
    already-reporting company generally does not (it's typically registered
    on Form S-3 instead, which find_s1_filing() does not match). For each
    CIK:
      - No S-1/F-1 ever found -> no_s1_found=True. Not auto-dropped: this
        can mean a direct listing, a foreign issuer on a registration form
        this project doesn't yet recognize, or a filer the cheap name-based
        _looks_non_operating() heuristic missed. Needs a human look.
      - S-1/F-1 found -> among that CIK's candidate rows, the 424B4 filed
        closest to (and on/after) the S-1 date, within max_days_after_s1
        days, is marked is_likely_ipo_pricing=True. Every other 424B4 row
        for that CIK is a later follow-on, not a new IPO event.

    This makes one extra EDGAR call per unique company (more if the S-1 is
    old enough to have fallen out of the "recent" 1000-filing window and
    older shards need paging) -- for over a thousand companies this can
    take a real amount of time (tens of minutes), which is expected, not a
    bug. Scoped to rows that already have a resolved ticker and are not
    flagged _looks_non_operating(), since spending an EDGAR round-trip on
    an already-filtered-out fund/SPAC/trust name isn't worth it."""
    df = df.copy()
    df["s1_filing_date"] = ""
    df["days_since_s1"] = pd.NA
    df["is_likely_ipo_pricing"] = False
    df["no_s1_found"] = False
    df["s1_lookup_attempted"] = False

    in_scope = df[(~df["ticker_needs_manual_lookup"]) & (~df["likely_non_ipo_424b4"])]
    unique_ciks = in_scope[["cik", "ticker"]].drop_duplicates(subset=["cik"])

    s1_dates: dict[str, Optional[str]] = {}
    total = len(unique_ciks)
    for i, row in enumerate(unique_ciks.itertuples(index=False), start=1):
        cik10 = str(row.cik).zfill(10)
        try:
            ref = ef.find_s1_filing(cik10, row.ticker)
        except Exception as e:  # noqa: BLE001 -- one bad CIK shouldn't kill a multi-hour run
            logger.warning("find_s1_filing failed for CIK %s (%s): %s", cik10, row.ticker, e)
            ref = None
        s1_dates[cik10] = ref.filing_date if ref else None
        if i % 50 == 0 or i == total:
            logger.info("S-1 lookup progress: %d/%d companies", i, total)

    df["_cik10"] = df["cik"].apply(lambda c: str(c).zfill(10))
    for cik10, group_idx in df[df["_cik10"].isin(s1_dates)].groupby("_cik10").groups.items():
        df.loc[group_idx, "s1_lookup_attempted"] = True
        s1_date = s1_dates.get(cik10)
        if not s1_date:
            df.loc[group_idx, "no_s1_found"] = True
            continue
        s1_dt = pd.Timestamp(s1_date)
        gap = (pd.to_datetime(df.loc[group_idx, "filing_date"]) - s1_dt).dt.days
        df.loc[group_idx, "s1_filing_date"] = s1_date
        df.loc[group_idx, "days_since_s1"] = gap
        eligible = gap[(gap >= 0) & (gap <= max_days_after_s1)]
        if len(eligible) > 0:
            df.loc[eligible.idxmin(), "is_likely_ipo_pricing"] = True
    df = df.drop(columns=["_cik10"])
    return df


def refresh_unresolved_ipo_pricing_filings(df: pd.DataFrame, max_days_after_s1: int = 400) -> pd.DataFrame:
    """Re-attempts the S-1/F-1/S-11 lookup ONLY for CIKs previously flagged
    no_s1_found=True, leaving every other row's already-resolved result
    exactly as it was. Use this after a fix that changes which
    registration forms count (e.g. adding S-11 for REITs) instead of
    re-running resolve_ipo_pricing_filings() from scratch on the full
    ~1700-company candidate list -- there's no reason to redo an EDGAR
    round-trip for a company that already resolved correctly the first
    time. Reads whatever a prior discover_ipo_candidates.py run already
    wrote to s1_filing_date / days_since_s1 / is_likely_ipo_pricing /
    no_s1_found and only touches rows where no_s1_found was True."""
    df = df.copy()
    needs_retry = df[df["no_s1_found"] == True]  # noqa: E712
    unique_ciks = needs_retry[["cik", "ticker"]].drop_duplicates(subset="cik")
    logger.info("Refreshing S-1 lookup for %d previously-unresolved companies ...", len(unique_ciks))

    resolved, still_missing = 0, 0
    for row in unique_ciks.itertuples(index=False):
        cik10 = str(row.cik).zfill(10)
        try:
            ref = ef.find_s1_filing(cik10, row.ticker)
        except Exception as e:  # noqa: BLE001
            logger.warning("find_s1_filing retry failed for CIK %s (%s): %s", cik10, row.ticker, e)
            continue
        if ref is None:
            still_missing += 1
            continue  # still not found -- leave no_s1_found=True as-is, nothing else to update
        resolved += 1
        group_idx = df.index[df["cik"] == row.cik]
        s1_dt = pd.Timestamp(ref.filing_date)
        gap = (pd.to_datetime(df.loc[group_idx, "filing_date"]) - s1_dt).dt.days
        df.loc[group_idx, "s1_filing_date"] = ref.filing_date
        df.loc[group_idx, "days_since_s1"] = gap
        df.loc[group_idx, "no_s1_found"] = False
        eligible = gap[(gap >= 0) & (gap <= max_days_after_s1)]
        if len(eligible) > 0:
            df.loc[eligible.idxmin(), "is_likely_ipo_pricing"] = True
        logger.info("  resolved: CIK %s (%s) -> registration statement dated %s", cik10, row.ticker, ref.filing_date)

    logger.info("Refresh done: %d newly resolved, %d still no S-1/F-1/S-11 found (needs a human look).",
                resolved, still_missing)
    return df


def build_candidate_list(start: str, end: str, resolve_ipo_pricing: bool = True) -> pd.DataFrame:
    logger.info("Querying SEC EDGAR full-text search for 424B4 filings, %s to %s ...", start, end)
    df = search_424b4_filings(start, end)
    if df.empty:
        logger.warning("No 424B4 filings found for this date range.")
        return df
    df = attach_tickers(df)
    df["likely_non_ipo_424b4"] = df["company_name"].apply(_looks_non_operating)
    df = df.sort_values("filing_date").reset_index(drop=True)
    logger.info(
        "%d total 424B4 filings | %d flagged likely-non-IPO | %d missing a resolvable ticker "
        "-- all still require manual review before use (see module docstring).",
        len(df), df["likely_non_ipo_424b4"].sum(), df["ticker_needs_manual_lookup"].sum(),
    )
    if resolve_ipo_pricing:
        n_scope = len(df[(~df["ticker_needs_manual_lookup"]) & (~df["likely_non_ipo_424b4"])]["cik"].unique())
        logger.info(
            "Resolving IPO-pricing vs. follow-on 424B4s for %d unique companies "
            "(one EDGAR call each -- this is the slow step, expect tens of minutes) ...",
            n_scope,
        )
        df = resolve_ipo_pricing_filings(df)
        logger.info(
            "%d rows marked is_likely_ipo_pricing | %d companies had no S-1/F-1 found (needs a human look)",
            df["is_likely_ipo_pricing"].sum(), df.loc[df["s1_lookup_attempted"], "no_s1_found"].sum(),
        )
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", help="YYYY-MM-DD (required unless --refresh-unresolved is given)")
    parser.add_argument("--end", help="YYYY-MM-DD (required unless --refresh-unresolved is given)")
    parser.add_argument("--out", default=str(RAW / "ipo_candidates.csv"))
    parser.add_argument(
        "--skip-ipo-pricing-check", action="store_true",
        help="Skip the extra per-company EDGAR S-1 lookup that separates IPO-pricing "
             "424B4s from follow-on/shelf offerings. Much faster, but the output will "
             "then contain many repeat-filer follow-on rows mixed in with real IPOs "
             "(see resolve_ipo_pricing_filings() docstring).",
    )
    parser.add_argument(
        "--refresh-unresolved", metavar="EXISTING_CSV", default=None,
        help="Skip the full EDGAR full-text search entirely. Instead, read an existing "
             "candidate CSV from a prior run of this script and only retry the S-1/F-1/S-11 "
             "lookup for rows previously flagged no_s1_found=True -- e.g. after a code fix "
             "that changes which registration forms count. Every other row is left exactly "
             "as it was. --start/--end/--skip-ipo-pricing-check are ignored in this mode.",
    )
    args = parser.parse_args()

    if args.refresh_unresolved:
        logger.info("Refresh mode: reading %s (no full re-search, no re-fetch of already-resolved rows) ...",
                    args.refresh_unresolved)
        df = pd.read_csv(args.refresh_unresolved)
        df = refresh_unresolved_ipo_pricing_filings(df)
    else:
        if not args.start or not args.end:
            parser.error("--start and --end are required unless --refresh-unresolved is given")
        df = build_candidate_list(args.start, args.end, resolve_ipo_pricing=not args.skip_ipo_pricing_check)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    logger.info("Wrote %d candidate rows to %s -- manually review before adding to ipo_list.csv", len(df), out_path)


if __name__ == "__main__":
    main()
