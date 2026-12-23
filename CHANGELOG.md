# Changes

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
