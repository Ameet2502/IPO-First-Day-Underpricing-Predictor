# Changes

## v28, 25 December 2026

- **India page.** Forecasts the listing gain of a main-board IPO from how many
  times it was subscribed, or from the grey-market premium. On 285 to 290
  listings from 2024 to 2026: average miss 17.3 points from subscription, 8.8 from
  the premium, 20.4 for the market average. It relearns after every listing.
- **Second opinion on US deals.** A gated neural network trained on 1,699 IPOs,
  shown beside version 3.2 and on trial against it.
- Both have a locked test on the first 40 deals from 28 December 2026.
- New form, "add an India listing". The US form can also take shares offered and
  venture backing.
- Version 3.2's own forecasts have not changed.
- India is the front page; the US desk moved to `us.html`.
- Added the 38 main-board listings of 21 October to 24 December 2026, and a scorecard for listings added after the model was built.
- New form "add India listings" takes a whole week of listings at once: all are saved or none. The same company under two spellings is refused.

## v27, 24 December 2026 (model 3.2)

- **Fixed a real fault in the range.** Every deal had the same range, plus or
  minus 40 points. It claimed to hold nine times in ten, but on deals forecast
  to jump more than 30% it held 22 of 29 times. The range now grows with the
  forecast: 26 of 29 there, 109 of 123 overall, and 42% narrower on deals
  forecast under 12%. The single-figure forecast has not changed.
- Known cost: the chance of closing below the offer scores slightly worse
  (Brier 0.155 vs 0.149), inside the noise.
- Tried and rejected: using the last 10, 20 or 40 IPOs as the market level. All
  six versions missed by more.
- Added `pilot`: a bank can test its own order-book data on its own computer.
- Locked the next test: the first 40 qualifying IPOs from 28 December 2026.

## v26, 24 December 2026

- Version 3 passed a frozen test on 67 IPOs it had never seen (August 2025 to
  May 2026): R2 +0.16, interval -0.11 to +0.34. The edge is small.
- Those deals joined the training data: 156 deals in all. Version 3 now passes
  6 of 9 stress tests, up from 5.
- The page shows its links on two lines on small screens instead of a scrollbar.

## v25, 23 December 2026

- Stress-tested version 1: it failed 6 of 9 tests.
- Version 2: frozen before any 2026 deal was collected, passed on 41 deals.
- Version 3: average of four forecasts, refitted after every deal. Passes 5 of 9.
- Public page: pricing, worked calculation, other years, IPO vs direct listing
  vs SPAC, eleven listing venues, track record, stress tests, sources.
- API with keys, rate limits, audit log, health checks and a container.
- Automatic tests, page releases, weekly model health check, security scans, and
  a form for adding a finished deal.
- Fixed: huge, infinite or missing numbers could crash the v1 input check;
  outcomes accepted a zero or negative close.

Earlier versions are described in the research record in `README.md`.
