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
