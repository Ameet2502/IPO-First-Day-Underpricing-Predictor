# How to run this with real data — step by step, assuming zero experience

Follow these in order. Don't skip ahead. Each step tells you exactly what
to type and what you should see if it worked. This should take about
30-45 minutes total, most of it waiting for downloads.

You need: a laptop or desktop (Windows, Mac, or Linux all work) with
normal internet access — NOT the sandbox this was built in.

---

## Step 1 — Install Python

Skip this step if you can already open a terminal and type `python3
--version` and see something like `Python 3.11.5`.

**Windows:**
1. Go to https://www.python.org/downloads/
2. Click the big "Download Python" button.
3. Run the installer. **Important:** on the first screen, check the box
   that says "Add python.exe to PATH" before clicking Install.
4. Open the Start menu, type `cmd`, press Enter. This opens a black
   window called Command Prompt — that's your terminal for the rest of
   this guide.
5. Type `python --version` and press Enter. You should see a version
   number. If you see an error, restart your computer and try again.

**Mac:**
1. Open Spotlight (Cmd+Space), type `Terminal`, press Enter.
2. Type `python3 --version` and press Enter.
3. If that fails, install Python from https://www.python.org/downloads/
   (download the macOS installer, run it, keep clicking Continue/Install).

**Linux:** you almost certainly already have Python 3. Open a terminal
and confirm with `python3 --version`.

From here on, "terminal" means Command Prompt (Windows) or Terminal
(Mac/Linux). Every command below goes into that window, one line at a
time, pressing Enter after each.

---

## Step 2 — Unzip the project

1. Find `ipo_underpricing_pipeline.zip` wherever your browser downloaded
   it (usually a folder called Downloads).
2. Right-click it → "Extract All" (Windows) or double-click it (Mac).
   This creates a folder called `ipo_underpricing`.
3. Move that whole folder somewhere easy to find, like your Desktop.

## Step 3 — Open a terminal INSIDE that folder

Windows: in the Command Prompt, type (adjust the path if you put it
somewhere other than Desktop):
```
cd Desktop\ipo_underpricing
```

Mac/Linux:
```
cd ~/Desktop/ipo_underpricing
```

Press Enter. Type `dir` (Windows) or `ls` (Mac/Linux) — you should see
folders named `src`, `data`, `reports`, and a file called `README.md`.
If you see that, you're in the right place.

## Step 4 — Install the required packages

Copy-paste this exact line and press Enter:
```
pip install -r requirements.txt
```
(On Mac, if that says "command not found," use `pip3` instead of `pip`.)

This will print a lot of text and take a minute or two. It's downloading
the code libraries this project depends on (pandas, scikit-learn,
lightgbm, etc.). Wait for it to finish and return you to a normal prompt.

If you see red error text mentioning "sentence-transformers" failing to
install, that's fine — ignore it, the project falls back automatically
when that one's missing. Everything else installing successfully is
what matters.

## Step 5 — Identify yourself to SEC EDGAR (required, takes 30 seconds)

SEC EDGAR blocks requests unless you say who you are. Open the file
`src/edgar_fetch.py` in any text editor (Notepad, TextEdit, VS Code —
whatever you have) and find this line near the top:

```python
USER_AGENT = "IPO-Underpricing-Research contact: replace-with-your-email@example.com"
```

Replace the email with your real email address (SEC just wants a way to
contact you if your requests cause a problem — this is standard practice
for anyone using EDGAR programmatically, not unique to this project).
Save the file.

## Step 6 — Download the real S-1 filings

Back in the terminal, run:
```
python -m src.edgar_fetch --all
```
(Use `python3` instead of `python` on Mac/Linux if needed.)

What happens: it will print one line per company, either `OK ABNB:
risk_factors=... chars, mdna=... chars` or `FAIL TICKER: <reason>`. This
takes a couple of minutes — it deliberately pauses between requests so it
doesn't hammer SEC's servers. (It also extracts each filing's "Use of
Proceeds" section now, used to detect debt-repayment vs. growth-capital
language — that doesn't print its own line but is saved into the same
output file.)

If a few tickers say `FAIL`, that's normal and fixable — it usually means
the automatic "find the risk factors section" logic didn't match that
company's specific filing format. Note which tickers failed; we can fix
those individually once you send me the output.

When it's done, check that a file was created:
```
dir data\raw\s1_text.jsonl        (Windows)
ls -la data/raw/s1_text.jsonl     (Mac/Linux)
```
If you see a file size (not "No such file"), it worked.

## Step 7 — Get the real sentiment dictionary (5 minutes, manual download)

1. In your web browser, go to:
   https://sraf.nd.edu/loughranmcdonald-master-dictionary/
2. Look for a download link for the "Master Dictionary" (it's a free
   CSV file, no signup required as of when this was written — if the
   page has changed and asks for something, tell me and I'll find the
   current link).
3. Save the downloaded file into the `data/raw/` folder inside
   `ipo_underpricing`, and rename it to exactly:
   ```
   loughran_mcdonald_master_dict.csv
   ```

## Step 8 — Deal numbers are already filled in (nothing to do here)

Earlier versions of this guide had you hand-collect every cover-page
number yourself. That's now already done: `data/raw/deal_characteristics.csv`
contains real, hand-verified numbers for all companies in the sample —
offer price, shares offered, shares outstanding, underwriter names, the
preliminary filing-range low/high (for the price-revision feature), and
the primary/secondary share split — each one sourced from the actual SEC
424B4 filing. `data/raw/deal_characteristics_SOURCES.md` lists the exact
filing URL used for every row, plus a set of disclosed caveats (a couple
of Up-C/dual-class structures where the simple share-count proxy
understates true economic retention, one revenue-growth figure that
leans on a third-party aggregator, a real data bug in CPNG's
`shares_offered` that was caught and fixed during review, and — in the
second batch of 10 added when scaling past n=18 — several figures that
could only be cross-verified via SEC full-text search rather than a
direct table read, because those particular 424B4s were too large for a
single fetch; each is flagged explicitly). You don't need to touch this
file to run the pipeline — it's already at
`data/raw/deal_characteristics.csv`, ready for Step 9.

**Sample size as of this update: 28 companies** (the original 18, plus 10
added by hand-verifying Uber, Chewy, Peloton, Duolingo, On Holding,
Kenvue, Amer Sports, Astera Labs, Venture Global, and CoreWeave against
their actual SEC filings). Step 9 below needs to be re-run against this
larger `ipo_list.csv`/`deal_characteristics.csv` to fetch live market
data and S-1 text for the 10 new tickers and produce updated model
results. The `reports/` and `data/processed/` files committed in this
repo come from `--mode seed` (placeholder numbers, watermarked charts);
real results come from your own live run.

If you want to double-check any number yourself, or you're adding new
companies beyond the original 18 (see "Scaling past 18 companies" at the
end of this guide), that's the file to open — just don't overwrite the
existing 18 rows without a reason, since they've already been verified
against the source filings.

## Step 9 — Run the real pipeline

```
python -m src.run_pipeline --mode live
```

This fetches the VIX series and daily stock prices for each ticker,
embeds the S-1 text with FinBERT (the slow part: about 45 minutes on a
laptop or Colab CPU, with a progress line per company), rebuilds the
dataset, refits every model, and then runs the evaluation layer:

- a permutation test (is each model's Q2 better than shuffled noise?),
- a walk-forward test (each IPO predicted only from earlier IPOs),
- an IPO allocation backtest (would subscribing to the model's picks
  have beaten subscribing to everything?),
- and four charts in `reports/figures/`.

The evaluation adds roughly 3-5 minutes. Add `--skip-evaluation` to
leave it out, or `--permutations 999` for a finer p-value.

## Step 10 — Send it back to me

You only need three things, not the whole folder:
`data/processed/ipo_dataset.csv`, everything in `reports/`, and the
console output. Zip those and attach the zip in our conversation.

## Step 11 — Re-analyse in seconds, without re-running anything

Once `data/processed/ipo_dataset.csv` exists from a live run, every model,
test and chart can be re-run on it in about a minute, with no internet
and no FinBERT step:

```
python -m src.run_pipeline --mode model --dataset data/processed/ipo_dataset.csv
```

Use this whenever the modelling code changes. The 45-minute live run only
needs repeating when the underlying data changes (new companies, a fixed
filing parser).

---

## Running in Google Colab instead

1. Upload the project zip in the Colab file panel, then run:
   ```
   !unzip -q ipo_underpricing_repo.zip && cd ipo_underpricing && pip install -q -r requirements.txt
   ```
2. Set your email in `src/edgar_fetch.py` (Step 5), upload the
   Loughran-McDonald CSV to `data/raw/` (Step 7), then:
   ```
   %cd ipo_underpricing
   !python -m src.edgar_fetch --all
   !python -m src.run_pipeline --mode live
   ```
3. Download the results:
   ```
   !zip -qr results.zip data/processed/ipo_dataset.csv reports
   ```
   then right-click `results.zip` in the file panel and choose Download.

## If something breaks

Copy-paste the exact error message you see into our chat along with which
step you were on. Don't try to guess-fix Python errors yourself — just
send me the text and I'll tell you the fix.

---

## Scaling past 18 companies (optional)

The 18-company sample is small by design-of-necessity (every deal number
was hand-verified against its actual filing), but if you want to grow it,
there's a tool for finding candidates:

```
python -m src.discover_ipo_candidates --start 2020-01-01 --end 2024-12-31 --out data/raw/ipo_candidates.csv
```

This searches SEC EDGAR for every IPO prospectus (Form 424B4) filed in
that date range and writes out a candidate list with ticker, company
name, and filing date — open `data/raw/ipo_candidates.csv` afterward in
Excel/Sheets to review it. It flags likely non-IPO filers (SPACs, funds,
trusts) and tickers it couldn't resolve automatically. It also does an
extra check per company (this is the slow part — expect tens of minutes
for 1,000+ companies): some small companies file Form 424B4 many times
over the years for routine follow-on offerings, not just their original
IPO, so the script looks up each company's original S-1 registration and
marks only the one 424B4 that actually priced the IPO as
`is_likely_ipo_pricing = True`. Filter to that column first — everything
else in the file is either a follow-on or a company with no ticker
resolved. It still does NOT fill in offer price, shares offered, or any
other cover-page/cap-table number — that part still needs the same
hand-verification process described in Step 8 above, done once per new
company you decide to add. Once you've added verified rows to
`data/raw/ipo_list.csv` and `data/raw/deal_characteristics.csv`, re-run
Steps 6 and 9 to rebuild the dataset and refit the models on the larger
sample.
