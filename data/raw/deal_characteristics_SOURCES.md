# Sources and caveats for deal_characteristics.csv

Every `offer_price`, `shares_offered`, and `shares_outstanding_post` figure below
was pulled from each company's actual SEC 424B4 (final IPO prospectus) cover
page / "The Offering" section on EDGAR. `prior_year_revenue_growth_pct` comes
from each filing's Summary Financial Data or MD&A. `insider_retention_pct` and
`share_overhang` are NOT stored here -- `src/deal_features.py` derives them
from `shares_offered` and `shares_outstanding_post` as
`(shares_outstanding_post - shares_offered) / shares_outstanding_post` and
`(shares_outstanding_post - shares_offered) / shares_offered` respectively.
That is a simplification (see caveat below).

**Added in the institutional-review pass:** `filing_range_low`/
`filing_range_high` (the preliminary offer-price range disclosed on the
S-1/A cover page weeks before pricing -- enables `price_revision_pct`, the
Hanley 1993 partial-adjustment predictor) and `primary_shares`/
`secondary_shares` (the split, disclosed in each 424B4's "The Offering"
section, between newly issued shares and existing-holder shares sold --
enables `secondary_share_pct`). Same source documents as above (each
company's 424B4 cover page / "The Offering" section); see caveat 6 below
for the one structural exception (BMBL).

| Ticker | Source (424B4 unless noted) |
|---|---|
| ABNB | https://www.sec.gov/Archives/edgar/data/1559720/000119312520315318/d81668d424b4.htm |
| DASH | https://www.sec.gov/Archives/edgar/data/1792789/000119312520313884/d752207d424b4.htm |
| SNOW | https://www.sec.gov/Archives/edgar/data/1640147/000162828020013667/snowflake424b4.htm |
| AFRM | https://www.sec.gov/Archives/edgar/data/1820953/000110465921004276/tm2026663-21_s1a.htm |
| BMBL | https://www.sec.gov/Archives/edgar/data/1830043/000119312521041904/d20761d424b4.htm (shares_outstanding_post from first 10-K cover, 2/26/21) |
| PATH | https://www.sec.gov/Archives/edgar/data/1734722/000119312521125014/d98556d424b4.htm |
| CPNG | https://www.sec.gov/Archives/edgar/data/1834584/000162828021004565/coupang-424b4.htm |
| HOOD | https://www.sec.gov/Archives/edgar/data/1783879/000162828021015076/robinhood424.htm |
| RIVN | https://www.sec.gov/Archives/edgar/data/1874178/000119312521328239/d157488d424b4.htm |
| MBLY | https://www.sec.gov/Archives/edgar/data/1910139/000110465922112004/tm227410-23_424b4.htm |
| CRBG | https://www.sec.gov/Archives/edgar/data/1889539/000114036122033508/ny20001795x22_424b4.htm |
| TPG | https://www.sec.gov/Archives/edgar/data/1880661/000119312522009890/d197780d424b4.htm |
| ARM | https://www.sec.gov/Archives/edgar/data/1973239/000119312523235320/d550931d424b4.htm |
| CART | https://www.sec.gov/Archives/edgar/data/1579091/000119312523237900/d55348d424b4.htm (shares_outstanding_post from first 10-Q cover, 10/31/23) |
| KVYO | https://www.sec.gov/Archives/edgar/data/1835830/000162828023032570/klaviyoincfinalprospectus.htm |
| BIRK | https://www.sec.gov/Archives/edgar/data/1977102/000119312523254724/d507917d424b4.htm |
| CAVA | https://www.sec.gov/Archives/edgar/data/1639438/000162828023022472/cava-424b4x61623.htm |
| RDDT | https://www.sec.gov/Archives/edgar/data/1713445/000162828024012380/reddit-final424b4.htm |
| UBER | https://www.sec.gov/Archives/edgar/data/1543151/000119312519144716/d647752d424b4.htm (filing_range from S-1/A: https://www.sec.gov/Archives/edgar/data/1543151/000119312519120759/d647752ds1a.htm) |
| CHWY | https://www.sec.gov/Archives/edgar/data/1766502/000119312519174261/d665122d424b4.htm (filing_range from S-1/A: https://www.sec.gov/Archives/edgar/data/1766502/000119312519163344/d665122ds1a.htm) |
| PTON | https://www.sec.gov/Archives/edgar/data/1639825/000119312519255124/d738839d424b4.htm (filing_range from S-1/A: https://www.sec.gov/Archives/edgar/data/1639825/000119312519254052/d738839ds1a.htm) |
| DUOL | https://www.sec.gov/Archives/edgar/data/1562088/000162828021014753/duolingo424b4.htm (filing_range from S-1/A "upsize" amendment: https://www.sec.gov/Archives/edgar/data/1562088/000162828021014402/duolingos-1a2upsize_new.htm) |
| ONON | https://www.sec.gov/Archives/edgar/data/1858985/000119312521275158/d175570d424b4.htm (filing_range from F-1/A: https://www.sec.gov/Archives/edgar/data/1858985/000119312521270834/) |
| KVUE | https://www.sec.gov/Archives/edgar/data/1944048/000162828023015837/kenvue424b4.htm (filing_range from S-1/A Amdt. 4: https://www.sec.gov/Archives/edgar/data/1944048/000162828023012570/; shares_outstanding_post from first 10-Q cover, 8/2/23, accession 0001944048-23-000020 -- see caveat 12) |
| AS | https://www.sec.gov/Archives/edgar/data/1988894/000110465924010053/tm2322981-18_424b4.htm (filing_range from F-1/A: https://www.sec.gov/Archives/edgar/data/1988894/000110465924007307/tm2322981-15_f1a.htm) |
| ALAB | https://www.sec.gov/Archives/edgar/data/1736297/000119312524073873/d285484d424b4.htm (filing_range derived from S-1/A: https://www.sec.gov/Archives/edgar/data/1736297/000119312524069611/d285484ds1a.htm -- see caveat 14) |
| VG | https://www.sec.gov/Archives/edgar/data/2007855/000119312525012218/d146310d424b4.htm (filing_range from S-1/A: https://www.sec.gov/Archives/edgar/data/2007855/000119312525009960/) |
| CRWV | https://www.sec.gov/Archives/edgar/data/1769628/000119312525067651/d899798d424b4.htm (filing_range from S-1/A: https://www.sec.gov/Archives/edgar/data/1769628/000119312525058309/) |

## Caveats to disclose in the report (don't hide these -- they're exactly the
## kind of judgment call a reviewer will probe)

1. **`insider_retention_pct` is a proxy, not a direct disclosure, for every
   ticker.** It's computed as `1 - shares_offered / shares_outstanding_post`
   ("what fraction of the post-IPO share count wasn't sold in this
   offering"), applied uniformly across all 18 deals for methodological
   consistency. For four of them -- **BMBL, TPG, MBLY, CRBG** -- this proxy
   is a real understatement/overstatement of true economic retention because
   they use Up-C or dual-class-with-super-voting structures where most
   pre-IPO holder value sits in units/shares not captured by the simple
   share count (e.g. Bumble: proxy gives ~57%, but Blackstone + founder
   affiliates' actually-disclosed combined economic retention was closer to
   ~68%; TPG: proxy gives ~89%, but the prospectus states professionals'
   retained economic stake at ~80%). Worth one sentence in the report's
   limitations section.
2. **RIVN prior_year_revenue_growth_pct is blank (NaN), not zero.** Rivian
   had no commercial revenue in either FY2019 or FY2020 (first deliveries
   were Q3 2021), so YoY growth is mathematically undefined, not "0% growth."
   The modeling pipeline median-imputes it like any other missing value
   (`src/model.py::_clean_X`) -- flag this explicitly if asked, rather than
   let it look like an unexplained gap.
3. **CRBG's 55.3% revenue growth is GAAP total revenue for a life/retirement
   insurer**, which includes volatile net realized investment gains/losses --
   it's directly sourced from the 424B4, but is a noisy proxy for organic
   growth rather than a clean operating metric.
4. **TPG's 6.4% revenue growth is the lowest-confidence number in this
   file.** It could not be pulled directly from the S-1's own summary table;
   it leans on a third-party financial-data aggregator (stockanalysis.com)
   for the FY2019 figure, cross-checked against TPG's own Q4-2021 earnings
   release for FY2020. GAAP revenue for a PE firm is lumpy (driven by
   performance-fee allocations), so treat this one specifically as
   directional, not precise.
5. **BMBL revenue growth**: the 424B4 discloses two different YoY
   comparisons depending on fiscal-year convention (predecessor/successor
   accounting from the 2020 Blackstone buyout). This file uses the
   FY2020-vs-FY2019 comparison (18.7%) as the "prior fiscal year before
   IPO" figure; the filing separately states 35.8% for FY2019-vs-FY2018.
6. **BMBL's `primary_shares`/`secondary_shares` split uses the official
   cover-page framing**, for consistency with how every other deal in this
   sample is treated, even though Bumble's actual structure is an Up-C
   with a unit redemption from Blackstone/founder holding entities layered
   underneath -- the same structural caveat already noted in point 1 for
   `insider_retention_pct`. A more granular economic-substance framing
   would source secondary volume from the redemption mechanics described
   deeper in the prospectus instead of the cover page; not done here so
   all 18 deals are measured the same way.
7. **CPNG's `shares_offered` was corrected during this review pass.** An
   earlier draft of this file had `shares_offered=100,000,000` (primary
   shares only); the actual 424B4 cover page discloses 100,000,000 primary
   + 30,000,000 secondary = 130,000,000 total shares offered. This was a
   real data error caught while researching the primary/secondary split,
   not a deliberate methodology choice -- `gross_proceeds_usd`,
   `log_gross_proceeds`, `share_overhang`, `insider_retention_pct`, and
   `money_left_on_table_usd` for CPNG all changed once this was fixed, so
   any results reported before this pass understated CPNG's deal size.

## Second sample-expansion batch (10 companies added when scaling past n=18)

These 10 were hand-verified the same way as the original 18 -- primary
424B4/S-1A/F-1A filings on EDGAR, cross-checked where the raw HTML file was
too large for a single fetch to reach a given section (several of these
are 4+ MB documents; the "Principal Stockholders"/"Selected Financial
Data" sections routinely sit past what one fetch can return). Where that
happened, the specific number or name was instead confirmed present in
that exact filing via SEC EDGAR's full-text search index
(efts.sec.gov/LATEST/search-index, scoped to the filing's own accession
number) rather than read directly off the table -- every such case is
flagged below rather than presented as a table read. **`ipo_date` for all
18 original companies and these 10 is the first NYSE/Nasdaq TRADING day,
not the 424B4 EDGAR filing date** -- these two dates are not always the
same. For three of the ten new companies (AS, ALAB, CRWV) the 424B4 was
actually filed on EDGAR one to three business days AFTER the stock had
already started trading; using the filing date instead of the confirmed
first-trade date (cross-checked against contemporary financial-press
reporting -- CNBC, Bloomberg, SiliconANGLE -- for each) would have
misaligned the day-1 return calculation against the wrong trading day.

8. **UBER's `vc_backed=True` and `prior_year_revenue_growth_pct=42.1`
   are partial-confidence.** The 424B4's "Principal and Selling
   Stockholders" table (~p.265) and "Selected Consolidated Financial
   Data" table (~p.96) both sit past what a single fetch of this 4.7MB
   document could return. `vc_backed` rests on the Prospectus Summary's
   own disclosure of a SoftBank Vision Fund investment and a full-text
   search hit for "Benchmark Capital" within this specific filing (1 hit),
   not a direct read of the ownership percentages. The 42.1% growth figure
   is calculated from two revenue numbers (11,270 / 7,932, in millions)
   confirmed via full-text search to appear in this exact filing, and
   matches the prospectus's own rounded "up 42%" claim almost exactly --
   high corroboration, but not a direct visual read of the table row.
9. **CHWY's `vc_backed=True`** is confirmed directly from the 424B4's own
   text (PetSmart, majority-owned by BC Partners and other PE/institutional
   funds, will retain ~69% of shares/~77% of voting power post-IPO) --
   this is a PE-backed carve-out, not venture-stage VC, but coded True
   under the same PE-or-VC convention already used for ABNB/DASH/AFRM etc.
10. **DUOL and PTON's `vc_backed=True`** rest partly on full-text-search
    confirmation rather than a direct "Principal Stockholders" table read
    (both 424B4s are large enough to hit the same truncation issue).
    Direct-read evidence used instead: Peloton's concurrent $100M TCV
    private placement (named directly in the fetched text) and Duolingo's
    founder supervoting-control disclosure (97.8% voting power). Additional
    named VC firms (True Ventures, Tiger Global, FMR/Fidelity for PTON;
    Union Square Ventures, Kleiner Perkins for DUOL) were confirmed present
    in each exact filing via full-text search but not read off an
    ownership-percentage table row.
11. **ONON's `vc_backed` is coded False, with residual uncertainty.**
    Direct reads confirm the "extended founder team" (not any PE/VC fund)
    controls 59.4% of post-IPO voting power, and the offering's selling
    shareholders are those same individual founders, not an institutional
    holder. A full-text search for "Tiger Global" across every On Holding
    SEC filing returns zero hits, disproving one candidate VC-backing
    hypothesis. However, the "Principal Shareholders" table itself
    (~p.140) sat past the fetch truncation point, so a smaller
    institutional holder cannot be fully ruled out -- False is the
    best-supported call, not a categorical certainty. Its FY2019 revenue
    comparator (CHF 267.1 million, used for the 59.2% growth figure) is
    likewise not a direct 424B4 read -- it was cross-sourced from the
    identical historical figure restated in On Holding's own FY2021 20-F.
12. **KVUE's `shares_outstanding_post=1,914,894,444` is not the exact
    cover-page "immediately after this offering" figure.** The 424B4's own
    "The Offering" table sat past the fetch truncation point (this is a
    4.7MB document). The figure used instead is Kenvue's actual outstanding
    share count from its first 10-Q (filed 8/2/23, ~3 months post-IPO) --
    a real, audited, primary-source number, but from slightly after
    closing rather than the exact IPO-date snapshot; treat this one field
    as a close proxy, not an exact match. Its FY2021/FY2022 revenue
    figures (used for the -0.69% growth figure) are similarly cross-sourced
    from Kenvue's FY2023 10-K rather than the 424B4's own "Selected
    Historical Combined Financial Data" table, for the same reason.
13. **AS (Amer Sports) `prior_year_revenue_growth_pct=22.8` uses a
    preliminary, unaudited FY2023 revenue estimate**, not final audited
    figures -- the 424B4 itself discloses this range ($4,353.4M-$4,363.4M)
    as preliminary because the filing was made before FY2023 audit
    completion; this is what the company itself presented pre-IPO, and no
    later audited comparison was substituted in. `shares_outstanding_post`
    (489,499,607) is arithmetic (pre-offering share count, confirmed by
    direct quote, plus the 105,000,000 primary shares offered) rather than
    a direct read of an explicit "outstanding after offering" sentence,
    though the resulting figure was confirmed present in the filing via
    full-text search.
14. **ALAB (Astera Labs) `filing_range_low=32.00` is derived, not a direct
    cover-page quote.** The S-1/A's price-range cover text rendered as
    blank placeholders on fetch (a tool rendering artifact on this specific
    table); the range was reconstructed from two other numbers stated
    directly in the same filing (a disclosed $33.00 offering-price midpoint
    and a $34.00 Rule 457 registration-fee basis), giving $32.00-$34.00.
    `vc_backed=True` (Sutter Hill Ventures) is confirmed present in this
    exact filing via full-text search rather than a direct ownership-table
    read.
15. **VG (Venture Global) `vc_backed=False`** reflects that the company is
    founder-controlled (VG Partners II, LLC holds 100% of Class B stock =
    97.8% of voting power, confirmed by direct quote); Stonepeak
    Infrastructure Partners does appear in the filing (confirmed via
    full-text search) but as a preferred-equity holder at the
    project/subsidiary level (Calcasieu Pass Funding/Holdings, LLC), not as
    a common-equity venture investor in the parent -- infrastructure PE,
    coded consistently with how this file treats CRBG/TPG/MBLY (carve-out
    or strategic/PE backing = False, not True).
16. **CRWV (CoreWeave) `vc_backed=True`** (Magnetar Capital, Fidelity,
    Coatue, Nvidia) is confirmed present in the exact 424B4 filing via
    full-text search; exact ownership percentages were not read directly
    off the "Principal and Selling Stockholders" table (same truncation
    issue as several filings above). Its `filing_range` ($47.00-$55.00) and
    the fact that the deal priced below range with a cut deal size
    (49,000,000 shares in the S-1/A down to 37,500,000 in the final 424B4)
    are both direct reads, not estimates.
17. **`day1_close` (added v21) is the hand-entered first-day closing price,
    and it now defines the target variable.** It replaces downloaded daily
    prices because the free price history (Yahoo Finance, used when Stooq
    blocked automated requests) does not start on the IPO day for many of
    these tickers, and the old code silently took a later day as "day 1"
    (Airbnb $157.30 instead of $144.71; Robinhood +45% instead of -8%).
    v23 verification pass: each close was checked against news sources
    (see `day1_close_verification.csv`, one row per ticker with status,
    quote and URL). Result: 15 match a source's stated close exactly, 7
    are consistent with a reported close-based % move (to rounding), 2
    were corrected (CRBG 20.45 -> 20.73; ONON now 35.00, from a downloaded
    36.02 that disagreed with several outlets' +46%), and DUOL was fixed by
    one cent (139.00 -> 139.01). Still open: TPG and VG (sources give only
    the open or intraday moves), UBER (one source says 41.52, entered
    41.57; 0.1% apart), and AS, where the downloaded bar (14.94) conflicts
    with two sources (17.25 and 13.4). **Re-check TPG, VG, UBER and AS
    against Nasdaq/NYSE historical prices.** Note the CRBG row in
    `ipo_list.csv` carries the pricing date (2022-09-14); trading began
    2022-09-15.
