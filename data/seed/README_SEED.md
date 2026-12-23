# Seed data provenance -- READ BEFORE USING NUMBERS FROM THIS FOLDER

Everything in `data/seed/` was typed from general knowledge of widely
reported IPO outcomes at the time this pipeline was built (training-data
recall, not a live data pull -- this sandbox cannot reach EDGAR, FRED, or
market data APIs; see top-level README). It exists ONLY so the feature
engineering and modeling code can be exercised end-to-end and produce
directionally sane, inspectable output right now.

Two different provenances now exist side by side in these files, and it's
worth knowing which is which:
- The original 18 tickers (ABNB through RDDT) are hand-typed-from-memory,
  as described below.
- The 10 tickers added later (UBER, CHWY, PTON, DUOL, ONON, KVUE, AS,
  ALAB, VG, CRWV) closed a real gap: `ipo_list.csv` had grown to n=28 over
  several iterations of this project, but this seed folder was never
  grown alongside it, so `python -m src.model` with no arguments (default
  `--mode seed`) crashed on a NaN `vc_backed` for those 10 rows. Their
  `market_data_seed.csv` and `deal_characteristics_seed.csv` fields for
  offer price, day-1 close/return, VIX, gross proceeds, share overhang,
  insider retention, price revision, and secondary-share percentage are
  NOT hand-typed guesses -- they are pulled directly from this project's
  own real, previously-verified live-mode dataset (the actual Colab run
  against SEC EDGAR / FRED / Stooq), so they are more reliable than the
  original 18 rows' numbers. Only `lead_underwriters` (best real-world
  recollection of each deal's lead banks, used only to derive an
  illustrative `underwriter_rank`) and the risk-factors text snippets
  below are still illustrative for these 10, same as the original 18.

Every numeric field here is `NEEDS_VERIFICATION` before you cite it
anywhere:

- `market_data_seed.csv`: offer prices, day-1 closes, and VIX levels are
  rounded, approximate figures. Recompute `day1_return` for real from
  Stooq/Yahoo OHLC and the actual offer price on the S-1/424B4 cover page.
  Refresh VIX from FRED's `VIXCLS` series for the exact pricing date.
- `deal_characteristics_seed.csv`: gross proceeds are approximate;
  `shares_outstanding_post` and therefore `share_overhang` /
  `insider_retention_pct` are rough illustrative estimates, NOT read off
  an actual capitalization table. Pull the real numbers from each
  company's S-1 cover page and beneficial-ownership table.
- `risk_factors_seed/*.txt`: short, hand-written illustrative snippets
  in the STYLE of S-1 risk-factor language for each company -- these are
  NOT excerpts of the real filings. They exist purely so
  `text_features.py` has non-trivial text to run its sentiment/
  readability/similarity/embedding code against. Replace with real
  extracted text from `edgar_fetch.py` before treating any text-derived
  feature as meaningful.

The pipeline is built so that swapping in real data means re-running
`src/edgar_fetch.py` and `src/market_features.py` on a machine with
internet access and pointing `build_dataset.py --mode live` at the
resulting files -- no code changes needed.
