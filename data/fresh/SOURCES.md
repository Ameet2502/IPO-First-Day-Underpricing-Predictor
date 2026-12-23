# Fresh test: US IPOs, 3 June to 19 November 2026

Collected on 2026-12-23, AFTER `configs/frozen_spec_v2_allyears.json` was
frozen and committed (caccba2, 14:33 UTC).

- Offer price and first close: IPOScoop, "Last 12 Months" (iposcoop.com/last-12-months/).
- Price versus midpoint and range position: Renaissance Capital weekly recaps
  (renaissancecapital.com), one per week; streetalpha.app for the ranges from
  September on. The two sources' first-day returns agree to within about 2
  points on every deal (Doncasters: +42% and, in one Renaissance post, +44%).
- CTY, IAM and LYCA closes are the offer price times the published first-day
  return (+24.4%, +18.2%, +66.7%).
- RCBC: Renaissance gives +4% but no price here, so it is not scored.

Rule: every operating-company IPO on the IPOScoop list for those weeks with
base proceeds of at least $100M. Left out: SPACs, closed-end funds, direct
listings, uplistings (SK hynix), deals under $100M, and OPay, which priced on
30 October but was pulled before it ever traded.

The frozen v2 rule asks for deals after 2025-08-14. That run covers June to
November 2026 only. The earlier deals are in the next section.
The deals were public before the freeze, so this is "never used", not "could
not have been known".


# Gap test: US IPOs, 15 August 2025 to 2 June 2026

File: `ipos_2025_aug_2026_jun.csv`, 67 deals. Collected on 2026-12-23 (UTC),
after `configs/frozen_test_v3_gap.json` was committed.

- Offer price and first close: IPOScoop, "2025 Pricings" and "Last 12 Months".
  IPOScoop leaves out Figure (FIGR); its $31.11 close is from Bloomberg and
  Yahoo Finance.
- Price against midpoint, position and `recap_return`: Renaissance Capital's
  weekly recaps. The two sources' first-day returns agree within 1 point on
  every deal, and a test checks that.
- Same rule as above. Left out: SPACs, closed-end funds, direct listings, deals
  under $100M, REITs (Fermi, Janus Living, National Healthcare Properties,
  Blackstone Digital Infrastructure) and companies already listed elsewhere that
  were adding or moving a listing (Central Bancompany, Boyd Group, MDA Space).
- Renaissance measures from the first range filed. Seven deals changed range
  before pricing: Figure, Gemini, Netskope, AGI, GMR Solutions, Cerebras, Fervo.
  Position follows the recap's own words. GMR replaced its range with a single
  $15 price, and is counted as below.
