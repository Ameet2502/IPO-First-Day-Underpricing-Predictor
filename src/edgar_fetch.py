"""
SEC EDGAR fetch module.

Resolves ticker -> CIK, finds each company's S-1 (or first S-1/A if the
original S-1 was materially amended before pricing) via EDGAR full text
search, downloads the filing, and extracts the Risk Factors and MD&A
sections as plain text.

SEC EDGAR requires a descriptive User-Agent with contact info on every
request, and asks for <= 10 requests/second. This module is polite by
default (SLEEP_SECONDS between requests) -- do not remove that when you
run this for real, or SEC will start returning 403s / rate-limiting you.

Usage (on a machine with real internet access):

    python -m src.edgar_fetch --all
    python -m src.edgar_fetch --ticker ABNB

This module makes network calls; it is NOT executed inside the sandboxed
build environment (see README.md "network constraint"). It is validated
by unit tests in tests/test_edgar_fetch.py that mock the HTTP layer.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import requests

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# --- CONFIG ---------------------------------------------------------------

USER_AGENT = "IPO-Underpricing-Research contact: replace-with-your-email@example.com"
HEADERS = {"User-Agent": USER_AGENT}
SLEEP_SECONDS = 0.15  # keep well under SEC's 10 req/s guidance

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FULLTEXT_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik10}.json"
ARCHIVES_BASE = "https://www.sec.gov/Archives/edgar/data"

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "s1_filings"
RAW_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class FilingRef:
    ticker: str
    cik: str  # zero-padded to 10 digits
    accession_no: str  # dashed format, e.g. 0001193125-20-278488
    form_type: str
    filing_date: str
    primary_doc: str


REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 3  # doubles each retry: 3s, 6s, 12s


def _get(url: str, params: Optional[dict] = None) -> requests.Response:
    """A single slow/flaky connection shouldn't kill a run that's already
    made progress through 17 of 18 tickers -- retry with backoff before
    giving up (mirrors the same fix applied to market_features.py after a
    plain FRED read-timeout crashed a production run)."""
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=REQUEST_TIMEOUT)
            resp.raise_for_status()
            time.sleep(SLEEP_SECONDS)
            return resp
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Request to %s failed (attempt %d/%d): %s -- retrying in %ds",
                    url, attempt, MAX_RETRIES, e, wait,
                )
                time.sleep(wait)
    raise last_exc


def load_ticker_cik_map() -> dict:
    """SEC publishes a single JSON blob mapping ticker -> CIK for all
    registrants. This is the correct, robust way to resolve CIKs -- do not
    hardcode CIK numbers, they are easy to get wrong and SEC's own mapping
    is one HTTP call away."""
    resp = _get(TICKER_MAP_URL)
    raw = resp.json()  # {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}, ...}
    return {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in raw.values()}


# S-1/S-1-A: domestic IPO registration statement.
# F-1/F-1-A: the SAME thing for a "foreign private issuer" (a non-US
# company, e.g. incorporated in the UK, Jersey, Cayman, etc.) -- Arm
# Holdings (UK) and Birkenstock (Jersey) both file F-1s, not S-1s, for
# exactly this reason. Coupang is also a foreign private issuer but chose
# to file on Form S-1 anyway (issuers can sometimes choose), which is why
# it didn't need this fix. Always check both families for any company
# incorporated outside the US.
# S-11/S-11-A: the SAME thing again, but for REITs and other real-estate
# issuers -- SEC requires real estate companies to register on Form S-11
# instead of S-1. Found by running discover_ipo_candidates.py's IPO-vs-
# follow-on resolver at scale: a cluster of clearly-real IPOs (Invitation
# Homes, NETSTREIT, Broadstone Net Lease, Phillips Edison, NewLake Capital,
# FrontView REIT, American Healthcare REIT, ...) were all coming back
# no_s1_found=True despite genuinely having IPO'd, because none of them
# ever filed an S-1 -- they filed an S-11. None of the original 18
# hand-verified companies are REITs, so adding this is purely additive and
# does not change any previously-verified filing lookup.
IPO_REGISTRATION_FORMS = ("S-1", "S-1/A", "F-1", "F-1/A", "S-11", "S-11/A")


def _candidates_from_form_lists(forms, accessions, dates, primary_docs) -> list:
    out = []
    for form, acc, date, pdoc in zip(forms, accessions, dates, primary_docs):
        if form in IPO_REGISTRATION_FORMS:
            out.append((date, form, acc, pdoc))
    return out


def find_s1_filing(cik10: str, ticker: str) -> Optional[FilingRef]:
    """Walk the company's EDGAR submissions JSON and return the earliest
    S-1/F-1 (falling back to S-1/A / F-1/A) filing. IPO registration
    statements are what we want -- not later S-1s some companies file for
    follow-on shelf registrations, so we take the EARLIEST such filing,
    which is the IPO registration.

    IMPORTANT: `filings.recent` in the main submissions JSON only holds a
    company's ~1000 MOST RECENT filings. A company that IPO'd a few years
    ago and has since filed many 10-Ks/10-Qs/8-Ks/proxies can easily have
    pushed its original IPO S-1 out of that window -- this bit everyone the
    first time they use this endpoint. `data["filings"]["files"]` lists
    additional older-filing JSON shards to check when nothing turns up in
    `recent`; we page through those from oldest-looking to newest until we
    find an S-1, since the IPO S-1 is by definition an old filing."""
    resp = _get(SUBMISSIONS_URL.format(cik10=cik10))
    data = resp.json()
    recent = data.get("filings", {}).get("recent", {})
    candidates = _candidates_from_form_lists(
        recent.get("form", []), recent.get("accessionNumber", []),
        recent.get("filingDate", []), recent.get("primaryDocument", []),
    )

    if not candidates:
        for shard in data.get("filings", {}).get("files", []):
            shard_url = f"https://data.sec.gov/submissions/{shard['name']}"
            try:
                shard_data = _get(shard_url).json()
            except Exception as e:  # noqa: BLE001
                logger.warning("Could not fetch shard %s: %s", shard_url, e)
                continue
            # older shards are a flat list, not wrapped in "recent"
            candidates.extend(_candidates_from_form_lists(
                shard_data.get("form", []), shard_data.get("accessionNumber", []),
                shard_data.get("filingDate", []), shard_data.get("primaryDocument", []),
            ))
            if candidates:
                break  # found the shard containing the S-1; no need to keep paging

    if not candidates:
        return None

    candidates.sort(key=lambda c: c[0])  # earliest first
    date, form, acc, pdoc = candidates[0]
    return FilingRef(
        ticker=ticker,
        cik=cik10,
        accession_no=acc,
        form_type=form,
        filing_date=date,
        primary_doc=pdoc,
    )


def download_filing_text(ref: FilingRef) -> str:
    """Download the primary document of a filing and return raw text
    (HTML tags stripped). Caches to disk so repeated runs don't re-hit
    EDGAR."""
    cache_path = RAW_DIR / f"{ref.ticker}_{ref.form_type.replace('/', '')}.txt"
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="ignore")

    acc_nodash = ref.accession_no.replace("-", "")
    cik_int = str(int(ref.cik))  # archives path uses non-padded CIK
    url = f"{ARCHIVES_BASE}/{cik_int}/{acc_nodash}/{ref.primary_doc}"
    resp = _get(url)
    text = _strip_html(resp.text)
    cache_path.write_text(text, encoding="utf-8")
    return text


def _strip_html(html: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.decompose()
    text = soup.get_text(separator="\n")
    # collapse excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --- section extraction ----------------------------------------------------

# [\'‘’`]? matches a straight apostrophe ('), curly/smart quotes
# (U+2018 (single quote open) / U+2019 (right single quote, the common
# case)), a backtick, OR no apostrophe at all. Word processors and EDGAR's
# own HTML rendering very commonly convert straight quotes to the U+2019
# "smart quote" -- a plain `'?` (straight-quote-only) misses "Management’s
# Discussion" entirely, which is why MD&A extraction was silently
# returning 0 matches for almost every real filing.
APOSTROPHE = r"[\'‘’`]?"
RISK_FACTORS_START = re.compile(r"risk\s+factors", re.IGNORECASE)
MDNA_START = re.compile(
    rf"management{APOSTROPHE}s?\s+discussion\s+and\s+analysis", re.IGNORECASE
)
# "Use of Proceeds" (item 4.3 of the institutional-review roadmap): a short,
# early section between the Prospectus Summary/Risk Factors block and
# Dividend Policy that states, in plain prose, what the company intends to
# do with the money it raises -- debt repayment (common in PE-sponsor
# carve-outs like Corebridge/Birkenstock, where proceeds often go straight
# to the sponsor or to paying down leveraged-buyout debt) vs. R&D/working
# capital/general corporate purposes (the more typical growth-company
# framing). It was already present as an END-boundary hint in
# NEXT_SECTION_HINTS (used to know where Risk Factors stops) but had no
# dedicated START pattern of its own until now.
USE_OF_PROCEEDS_START = re.compile(r"use\s+of\s+proceeds", re.IGNORECASE)
# The REAL Risk Factors section, across many otherwise very differently
# formatted filings (confirmed directly against BMBL, BIRK, and CAVA's
# actual filing text), opens with near-boilerplate self-referential
# language: "...the risks ... described below..." or "...the following
# information about these risks...". A cover-page bullet or Prospectus
# Summary pointer sentence ("See 'Risk Factors' beginning on page 28",
# "you should carefully consider ... before deciding to invest") can look
# exactly like a standalone heading (HTML around the quote marks often
# chops it onto its own short line) but never uses this specific
# self-referential phrasing, because it isn't the section itself -- it's
# pointing AT the section. This is what finally distinguishes them: not
# local text density (verified NOT to work: a genuine front-matter
# reference can score just as high, or higher, than the real heading --
# see the BIRK diagnostic), but this evidence-based language pattern.
RISK_FACTORS_INTRO_RE = re.compile(
    r"described\s+below|following\s+(?:information|risks)|risks?\s+(?:described|discussed)\s+below",
    re.IGNORECASE,
)
INTRO_CHECK_WINDOW = 600

# common section headers that follow Risk Factors / precede MD&A in an S-1
NEXT_SECTION_HINTS = [
    r"special\s+note\s+regarding\s+forward",
    r"use\s+of\s+proceeds",
    r"industry\s+and\s+market\s+data",
    rf"management{APOSTROPHE}s?\s+discussion",
    r"business\b",
    r"dividend\s+policy",
]
# IMPORTANT: each hint is anchored to the START of a line (re.MULTILINE +
# ^ per branch). An earlier, unanchored version of this regex matched
# "business" ANYWHERE, including constantly inside Risk Factors itself --
# that section is full of subheadings like "Risks Related to Our Business
# and Industry" -- so it was ending the section after only ~2-3k
# characters, at the first such subheading. Anchoring to line-start
# doesn't fully fix it alone (a bullet point that happens to start with
# "Business..." would still match), so _find_next_section_boundary below
# ALSO requires the matched line to be short -- a real heading is a few
# words on its own line; a paragraph is not.
NEXT_SECTION_RE = re.compile(
    "|".join(rf"^[ \t]*(?:{h})" for h in NEXT_SECTION_HINTS),
    re.IGNORECASE | re.MULTILINE,
)
WORD_RE = re.compile(r"[A-Za-z]+")
MAX_HEADING_LINE_LEN = 120


def _find_next_section_boundary(tail: str, min_offset: int) -> Optional[int]:
    """First real next-section heading in `tail` at/after `min_offset`, or
    None. Skips matches whose line is too long to be a heading (see note
    on NEXT_SECTION_RE above)."""
    for m in NEXT_SECTION_RE.finditer(tail):
        if m.start() < min_offset:
            continue
        line_end = tail.find("\n", m.start())
        if line_end == -1:
            line_end = len(tail)
        if (line_end - m.start()) <= MAX_HEADING_LINE_LEN:
            return m.start()
    return None


def _prose_score(text: str, pos: int, window: int = 800) -> float:
    """Higher = more likely `pos` is the start of the REAL section body,
    not a table-of-contents entry / cross-reference pointing at it.

    A table-of-contents entry looks like "Risk Factors .......... 23\\n"
    followed immediately by the NEXT entry on its own short line -- lots
    of newlines packed close together, few real words per line. The real
    section body is a long run of unbroken prose -- few newlines, many
    words. words-per-newline is a simple, formatting-agnostic proxy for
    that distinction that doesn't require guessing at a specific HTML
    structure (which varies filing to filing).

    NOTE: this alone is not sufficient -- see _is_standalone_heading_line.
    A Prospectus Summary paragraph that mentions "...as described under
    Risk Factors beginning on page 12..." inline, in one long unbroken
    sentence, can score HIGHER than the real heading (whose own body is
    broken up by bullet subheadings, so it has more newlines nearby). Word
    density alone can't tell "dense narrative paragraph mentioning the
    phrase" apart from "the section itself"; only line-shape can."""
    chunk = text[pos:pos + window]
    words = len(WORD_RE.findall(chunk))
    newlines = chunk.count("\n") + 1
    return words / newlines


def _is_standalone_heading_line(line: str) -> bool:
    """True if `line` looks like an actual section heading on its own
    line -- just the title, nothing else -- as opposed to a table-of-
    contents entry (has a trailing page number / dot-leader) or a sentence
    that happens to contain the phrase mid-paragraph (line would be much
    longer than just the title)."""
    line = line.strip()
    if not line or len(line) > 60:
        return False
    if any(ch.isdigit() for ch in line):
        return False  # excludes "Risk Factors .......... 23" TOC entries
    if re.search(r"\.{2,}", line):
        return False  # excludes dot-leader TOC formatting
    return True


# A local-density threshold turned out NOT to reliably separate a
# table-rendered TOC entry from a real heading: a real heading that opens
# with a short intro sentence before its first subheading (extremely
# common in actual S-1s -- "Investing in our stock involves risk.\nRisks
# Related to Our Business\n...") scores just as low, locally, as a TOC
# entry does. No fixed window/threshold pair separates both cases at
# once (verified empirically across window sizes 100-800). Structural
# detection of the TOC region itself, below, is the reliable signal.

TOC_MARKER_RE = re.compile(r"table\s+of\s+contents", re.IGNORECASE)
# "Prospectus Summary" is the near-universal first real content heading
# immediately after the table of contents in an S-1/F-1 -- a structural
# convention of these filings, not a guess about HTML formatting.
POST_TOC_MARKER_RE = re.compile(r"^[ \t]*prospectus\s+summary[ \t]*$", re.IGNORECASE | re.MULTILINE)


def _toc_exclusion_end(text: str) -> int:
    """Index up to which `text` should be treated as front-matter/table-
    of-contents and excluded from section-start candidates. Finds
    'TABLE OF CONTENTS' and, after it, the 'PROSPECTUS SUMMARY' heading
    that structurally follows the TOC listing in these filings -- and
    excludes everything before that. Returns 0 (no exclusion) if either
    marker isn't found, in which case the standalone-line + fallback
    density checks are all that's left to fall back on."""
    toc_m = TOC_MARKER_RE.search(text)
    if not toc_m:
        return 0
    summary_m = POST_TOC_MARKER_RE.search(text, pos=toc_m.end())
    return summary_m.start() if summary_m else 0


def _line_at(text: str, pos: int) -> str:
    line_start = text.rfind("\n", 0, pos) + 1
    line_end = text.find("\n", pos)
    if line_end == -1:
        line_end = len(text)
    return text[line_start:line_end]


def extract_section(
    full_text: str,
    start_pattern: re.Pattern,
    min_len: int = 2000,
    intro_pattern: Optional[re.Pattern] = None,
) -> str:
    """Find every occurrence of start_pattern (a section title can appear
    several times: in the table of contents, in cross-references from
    other sections, as a running page header repeated throughout the
    section's own body, in cover-page/Prospectus-Summary pointer
    sentences whose surrounding quote-mark HTML can chop them onto their
    own short line, as well as the real heading) and pick the start:

    1. Exclude anything before `_toc_exclusion_end` -- the structurally-
       detected table-of-contents / front-matter region (see that
       function).
    2. If `intro_pattern` is given (e.g. RISK_FACTORS_INTRO_RE) and any
       remaining standalone-looking match (`_is_standalone_heading_line`)
       is followed within `INTRO_CHECK_WINDOW` chars by that pattern, take
       the EARLIEST such match. This is the highest-confidence tier:
       verified directly against real filings that a cover-page/Prospectus
       Summary pointer sentence can pass the standalone-line check AND
       score just as high (or higher) on local text density as the real
       heading -- so text density alone cannot separate them (see
       extract_section's git history / the BMBL/BIRK/CAVA diagnostics).
       What DOES separate them is that only the real section opens with
       specific self-referential boilerplate ("...the risks described
       below...", "...the following information about these risks...");
       a pointer sentence talks ABOUT the section instead ("see 'Risk
       Factors' beginning on page 28"), never using that phrasing.
    3. Otherwise, among the matches that remain, take the EARLIEST one
       that sits alone on a short line with no digits/dot-leaders. A long
       section's title commonly repeats as a running header on every
       "page" of the flattened document, so earliest (not highest-
       scoring) avoids jumping to a LATE repeat near the section's end.
    4. If nothing qualifies (unusual formatting), fall back to whichever
       remaining occurrence has the densest prose immediately following
       it, which at least avoids a plain (non-table) TOC-style listing.

    This replaces a fragile "take the Nth occurrence" rule, which breaks
    whenever a filing mentions the section title a different number of
    times than expected. Still a heuristic -- S-1 HTML formatting is not
    standardized -- so extracted sections should be spot-checked, not
    trusted blindly at scale. If the result comes back suspiciously
    short, log a warning so it's visible in the fetch output rather than
    silently wrong."""
    matches = list(start_pattern.finditer(full_text))
    if not matches:
        return ""

    toc_end = _toc_exclusion_end(full_text)
    candidates = [m for m in matches if m.start() >= toc_end] or matches

    standalone_matches = [
        m for m in candidates if _is_standalone_heading_line(_line_at(full_text, m.start()))
    ]

    best_match = None
    if intro_pattern is not None and standalone_matches:
        intro_matches = [
            m for m in standalone_matches
            if intro_pattern.search(full_text[m.end():m.end() + INTRO_CHECK_WINDOW])
        ]
        if intro_matches:
            best_match = intro_matches[0]
    if best_match is None:
        if standalone_matches:
            best_match = standalone_matches[0]
        else:
            best_match = max(candidates, key=lambda m: _prose_score(full_text, m.end()))
    start_idx = best_match.start()

    tail = full_text[start_idx:]
    # Don't let a "next section" match end things before we're at least
    # min_len characters in -- real Risk Factors / MD&A sections run tens
    # of thousands of characters, so an early match is almost always an
    # inline cross-reference ("...as described under Use of Proceeds...")
    # rather than the actual next heading.
    end_idx = _find_next_section_boundary(tail, min_offset=min_len)
    if end_idx is None:
        end_idx = min(len(tail), 200_000)
    section = tail[:end_idx].strip()

    if len(section) < min_len:
        logger.warning(
            "extract_section: extracted section is only %d chars (%d total "
            "matches for pattern, %d looked like standalone headings) -- "
            "likely still caught a TOC entry or cross-reference, not the "
            "real section body. Inspect the cached file in "
            "data/raw/s1_filings/ manually.",
            len(section), len(matches), len(standalone_matches),
        )
    return section


def fetch_one(ticker: str, ticker_cik_map: dict) -> dict:
    cik10 = ticker_cik_map.get(ticker.upper())
    if cik10 is None:
        raise ValueError(f"Ticker {ticker} not found in SEC ticker map")
    ref = find_s1_filing(cik10, ticker)
    if ref is None:
        raise ValueError(f"No S-1/F-1 filing found for {ticker} (CIK {cik10})")
    full_text = download_filing_text(ref)
    risk_factors = extract_section(full_text, RISK_FACTORS_START, intro_pattern=RISK_FACTORS_INTRO_RE)
    mdna = extract_section(full_text, MDNA_START)
    # Use of Proceeds sections are typically much shorter than Risk Factors
    # or MD&A (often just a few paragraphs), so the 2000-char default
    # min_len used for those would swallow the Capitalization/Dilution
    # sections that immediately follow before finding a "next section"
    # boundary. A smaller min_len is appropriate here.
    use_of_proceeds = extract_section(full_text, USE_OF_PROCEEDS_START, min_len=300)
    return {
        "ticker": ticker,
        "cik": cik10,
        "accession_no": ref.accession_no,
        "form_type": ref.form_type,
        "filing_date": ref.filing_date,
        "risk_factors_text": risk_factors,
        "mdna_text": mdna,
        "use_of_proceeds_text": use_of_proceeds,
        "full_text_len": len(full_text),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", type=str, default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument(
        "--ipo-list",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "ipo_list.csv"),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(Path(__file__).resolve().parents[1] / "data" / "raw" / "s1_text.jsonl"),
    )
    args = parser.parse_args()

    import csv

    tickers = []
    if args.ticker:
        tickers = [args.ticker]
    elif args.all:
        with open(args.ipo_list) as f:
            tickers = [row["ticker"] for row in csv.DictReader(f)]
    else:
        parser.error("pass --ticker TICKER or --all")

    cik_map = load_ticker_cik_map()
    out_path = Path(args.out)
    # A fresh --all run overwrites stale output rather than appending to it
    # (appending would leave old bad extractions sitting alongside fixed
    # ones in the same file); a single --ticker re-run appends/updates.
    write_mode = "w" if args.all else "a"
    with open(out_path, write_mode, encoding="utf-8") as out_f:
        for t in tickers:
            try:
                record = fetch_one(t, cik_map)
                out_f.write(json.dumps(record) + "\n")
                rf_len = len(record["risk_factors_text"])
                md_len = len(record["mdna_text"])
                flag = ""
                if rf_len < 5000:
                    flag = "  <-- SUSPICIOUSLY SHORT, inspect data/raw/s1_filings/ manually"
                print(f"OK   {t}: risk_factors={rf_len} chars, mdna={md_len} chars, "
                      f"full_doc={record['full_text_len']} chars{flag}")
            except Exception as e:  # noqa: BLE001 - report and keep going for --all
                print(f"FAIL {t}: {e}")


if __name__ == "__main__":
    main()
