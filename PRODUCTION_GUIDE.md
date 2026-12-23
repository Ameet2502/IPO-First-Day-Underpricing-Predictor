# Production layer: step-by-step guide

This guide covers the controls around the original **version 1** model. The live
page and API run version 3: see `DEPLOY.md`.

This guide runs the bank-standard layer around the frozen model: the model
registry, the prediction service with its pricing curve, the tamper-evident
logs, the monitor and the validation documents. Follow the steps in order.
Every command goes into a terminal opened inside the `ipo_underpricing`
folder (on Windows: open the folder in File Explorer, click the address bar,
type `cmd` and press Enter).

On Windows type `python`; on Mac or Linux type `python3` if `python` fails.

---

## Step 1: install the packages (once)

```
pip install -r requirements.txt
```

Wait until the prompt comes back. An error about `sentence-transformers` is
fine to ignore: the production layer does not need it.

## Step 2: check the frozen spec still matches

```
python -m src.holdout verify
```

You should see `Spec matches the code and the training data.` If you see
`PROBLEMS`, stop: something changed the code, settings or training data
since the freeze, and nothing below will run until that is fixed.

## Step 3: register the champion model

```
python -m src.production register --note "first registration of frozen spec v1"
```

This trains the frozen GP on the 28 deals, refits the leave-one-out run to
get the interval width, and saves everything under `models/`. You should see
a `model_id` like `gp6-v1-864fa0db-...`, `"status": "SHADOW"` and a
`loocv_q2` of about 0.45. SHADOW means: predictions are logged and scored,
but get no weight at a pricing call.

Check it any time with:

```
python -m src.production status
```

## Step 4: score a deal

Copy `examples/deal_example.json`, change the numbers to your deal, and run:

```
python -m src.production predict --deal examples/deal_example.json
```

What the fields mean:

| Field | Meaning |
| --- | --- |
| `pricing_date` | date of the pricing call |
| `first_trade_date` | date the stock starts trading |
| `exchange` | NASDAQ, NYSE or NYSE_AMERICAN |
| `deal_type` | OPERATING_COMPANY (SPACs, REITs, funds, unit offers, direct listings are refused) |
| `base_offer_price` | the desk's base-case price |
| `filing_range_low` / `high` | the range on the last S-1/A before pricing |
| `shares_offered` | base deal, without the over-allotment |
| `shares_outstanding_post` | shares outstanding after the IPO |
| `is_tech`, `vc_backed` | 1 or 0, same rules as the training set |
| `vix_level` | VIX close on the pricing date |
| `candidate_prices` | optional list of prices for the pricing curve |

Useful options:

- `--prices 29,30,31,32` sets the candidate prices from the command line.
- `--dry-run` scores without writing to the log (use it for practice).
- `--json` prints the full machine-readable output.

Without `--dry-run`, the prediction is written to `logs/predictions.jsonl`.
Only a prediction logged before 13:30 UTC on the first trading day counts
for scoring.

If the deal is refused, the reasons are printed and the exit code is 2.

## Step 5: after the first close, record the outcome

You need the closing price from two different sources:

```
python -m src.production record-outcome --ticker CRCL --first-trade-date 2025-06-05 --final-price 31 --close-a 83.23 --source-a "NYSE historical" --close-b 83.23 --source-b "Bloomberg"
```

If the two closes differ by more than one cent, the command refuses. Check
which source is right, then add `--resolved-close 83.23 --resolution-note "why"`.

## Step 6: run the monitor

```
python -m src.production monitor
```

It checks both logs are intact, scores every outcome against the last
prediction logged before the open, and writes
`reports/production/monitoring_report.md`. From 15 scored deals onward, a
failed check moves the model to REVIEW automatically, and predictions stop.
Add `--no-apply` to see the report without changing the status.

## Step 7: replay the frozen holdout (no logs touched)

```
python -m src.production replay --holdout data/holdout/holdout_primary_20.csv
```

This runs the live monitor over the 20 holdout IPOs as if the model had been
running from April to August 2025. It writes
`reports/production/replay_holdout_report.md`.

## Step 8: generate the model card and validation report

```
python -m src.production report
```

Writes `reports/production/MODEL_CARD.md` and
`reports/production/VALIDATION_REPORT.md`. Every number in them is read from
the saved results, so re-run this after any change. The copies shipped in the
zip were generated on the build machine and name its model id; this step
replaces them with your own.

## Step 9: check the logs are untouched

```
python -m src.production verify-logs
```

Each log should say `intact`. Write down the `head` values somewhere the
model team cannot edit: if anyone rewrites a log later, the head will not
match.

## Step 10: run the tests

```
python -m pytest -q
```

Everything should pass (51 original tests plus the production tests).

---

## Changing a model's status

```
python -m src.production set-status --status SHADOW --by "Your Name" --note "why"
```

- LIMITED and ACTIVE need someone other than the model owner
  (`configs/production.yaml`, `model.owner`): the developer cannot validate
  their own model.
- Every change is written to `logs/governance.jsonl`.

## What lives where

| Path | What it is |
| --- | --- |
| `configs/production.yaml` | every threshold and scope rule |
| `configs/frozen_spec_v1.json` | the frozen model spec (do not edit) |
| `models/registry.json` | which model is champion and its status |
| `models/registry/<id>/` | the trained model and its metadata |
| `logs/*.jsonl` | predictions, outcomes and governance actions, hash-chained |
| `reports/production/` | monitoring, replay, model card, validation report |
| `src/production/` | the code |
