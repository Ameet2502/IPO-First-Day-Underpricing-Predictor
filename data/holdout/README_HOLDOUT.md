# Holdout deals: the test the model has never seen

Purpose: the 6-feature GP was chosen on the 28 training deals, so scores on
those 28 are somewhat flattering. Scoring on NEW IPOs, with the rules fixed
beforehand, is the clean test. The rules live in `configs/frozen_spec_v1.json`.

## Which deals go in (decide before you look at any first-day return)

Every US-listed IPO whose first trading date is after 2025-03-28 with gross
proceeds of at least $100 million, in order of first trading date. Exclude
SPACs, closed-end funds and trusts, direct listings and uplistings. Do not
skip a deal because of how it traded. If a deal's terms truly cannot be
sourced, log it in `exclusions.csv` with a reason that does not mention its
return.

## Columns in `holdout_template.csv` (one row per deal)

| column | what to enter | where from |
| --- | --- | --- |
| ticker | listing ticker | exchange |
| ipo_date | first trading date, YYYY-MM-DD | exchange |
| is_tech | 1 if enterprise software/cloud or semiconductors/hardware, else 0 | same rule as training |
| offer_price | final offer price | 424B4 cover |
| shares_offered | shares in the base deal (exclude the overallotment) | 424B4 cover |
| shares_outstanding_post | shares outstanding after the IPO | 424B4 "The Offering" |
| lead_underwriters | lead-left and joint bookrunners, separated by `;` | 424B4 cover |
| vc_backed | 1 or 0 | S-1 |
| filing_range_low / high | range on the last S-1/A before pricing | S-1/A cover |
| vix_level | VIX close on ipo_date | FRED series VIXCLS |
| day1_close | closing price on the first trading day | Nasdaq/NYSE historical data (not news) |

Check `day1_close` against the exchange's own historical prices. In the
training set, 21 of 28 downloaded first-day prices turned out to be from the
wrong day.

## Running it

1. `python -m src.holdout verify`  (spec still matches code and training data)
2. `python -m src.holdout score --holdout data/holdout/my_deals.csv`

Needs at least 15 deals for a PASS/FAIL verdict. The result is written to
`reports/holdout_report.json`, which also locks the spec against re-freezing.
Report the verdict whatever it is.
