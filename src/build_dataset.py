"""
Orchestrates edgar_fetch + text_features + market_features + deal_features
into one final feature matrix: data/processed/ipo_dataset.csv

Two modes:
  --mode live  : uses src/edgar_fetch.py + src/market_features.py real
                 fetchers (requires internet access; not runnable inside
                 this sandbox). Deal characteristics still need
                 hand-collection into data/raw/deal_characteristics.csv
                 (there is no clean API for cap-table data) -- copy
                 data/seed/deal_characteristics_seed.csv to that path and
                 replace the illustrative numbers with real cover-page /
                 cap-table figures.
  --mode seed  : (default) uses data/seed/* so the full pipeline runs
                 offline right now. Every seed number is flagged
                 NEEDS_VERIFICATION -- see data/seed/README_SEED.md.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from . import market_features as mf
from . import text_features as tf
from . import deal_features as df_

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SEED = ROOT / "data" / "seed"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)


class LookaheadBiasError(Exception):
    """Raised when a feature appears to have been computed using
    information that would not have been available as of a company's own
    IPO pricing date -- an actual leakage bug, not a data-quality
    warning. Distinguishing this from a plain ValueError is deliberate:
    every other "something's wrong with this row" condition in this
    pipeline logs a warning and keeps going (a missing OHLC fetch, a NaN
    revenue-growth figure); this one means a NUMBER IN THE RESULTS TABLE
    IS NOT TRUSTWORTHY, so it is loud and fatal on purpose."""


def assert_point_in_time_integrity(dataset: pd.DataFrame) -> None:
    """Proves, rather than just asserts by convention, that
    `sector_heat_ipo_count_90d` never used information from a company
    priced on or after the row being scored. This recomputes the count
    independently from the dataset's own ipo_date column and requires an
    exact match to what `market_features.hot_issue_heat` actually wrote --
    so it would fail loudly if that function's internal date filter were
    ever changed to something leaky (`<=` instead of `<`, say), the same
    class of bug this project already found and fixed once for embedding
    PCA (see model.py DESIGN DECISIONS point 1). Silently trusting a
    function's docstring instead of checking its output is how that first
    leakage bug shipped in the first place.

    Only checks `sector_heat_ipo_count_90d` (the one feature in this
    pipeline that's computed FROM the sample's own cross-section, and
    therefore the one actually capable of leaking one company's outcome
    into another's features). `vix_level`/`vix_30d_change` and
    `population_ipo_count_90d` are pulled from external time series
    already filtered to `<= pricing_date` inside `market_features.py` and
    have no cross-company leakage surface to check here.
    """
    if "sector_heat_ipo_count_90d" not in dataset.columns:
        return
    ipo_dates = pd.to_datetime(dataset["ipo_date"])
    checked = 0
    for i, row in dataset.iterrows():
        actual_count = row["sector_heat_ipo_count_90d"]
        if pd.isna(actual_count):
            continue  # not computed for this row (e.g. seed mode gaps) -- nothing to check
        d = ipo_dates.iloc[i]
        start = d - pd.Timedelta(days=90)
        expected_count = int(((ipo_dates >= start) & (ipo_dates < d)).sum())
        if int(actual_count) != expected_count:
            raise LookaheadBiasError(
                f"{row['ticker']}: sector_heat_ipo_count_90d={int(actual_count)} but "
                f"recomputing strictly from other companies' ipo_date < {d.date()} "
                f"gives {expected_count}. This means the heat feature used "
                "information from an IPO priced on or after this company's own "
                "pricing date -- a real look-ahead leak, not a rounding "
                "difference. Do not trust results downstream of this dataset "
                "until the discrepancy is found and fixed."
            )
        checked += 1
    logger.info(
        "Point-in-time integrity check passed: sector_heat_ipo_count_90d for all "
        "%d checked rows recomputes to the same value when strictly limited to "
        "other companies with ipo_date < this company's own ipo_date.",
        checked,
    )


def load_ipo_list() -> pd.DataFrame:
    return pd.read_csv(RAW / "ipo_list.csv")


def load_risk_texts_seed() -> dict[str, str]:
    texts = {}
    for path in (SEED / "risk_factors_seed").glob("*.txt"):
        texts[path.stem] = path.read_text(encoding="utf-8")
    return texts


def load_risk_texts_live() -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    s1_jsonl = RAW / "s1_text.jsonl"
    if not s1_jsonl.exists():
        raise FileNotFoundError(
            f"{s1_jsonl} not found. Run `python -m src.edgar_fetch --all` first "
            "(requires internet access)."
        )
    risk, mdna, proceeds = {}, {}, {}
    with open(s1_jsonl) as f:
        for line in f:
            rec = json.loads(line)
            risk[rec["ticker"]] = rec["risk_factors_text"]
            mdna[rec["ticker"]] = rec["mdna_text"]
            # use_of_proceeds_text is a newer field (added for item 4.3 of
            # the institutional-review roadmap) -- an s1_text.jsonl written
            # by an older edgar_fetch.py run won't have it, so default to
            # "" rather than KeyError on stale cached output.
            proceeds[rec["ticker"]] = rec.get("use_of_proceeds_text", "")
    return risk, mdna, proceeds


def build_market_table_seed(ipo_list: pd.DataFrame) -> pd.DataFrame:
    seed = pd.read_csv(SEED / "market_data_seed.csv")
    merged = ipo_list.merge(seed, on=["ticker", "ipo_date"], how="left",
                             suffixes=("", "_seed"))
    merged["day1_return"] = (merged["day1_close"] - merged["offer_price"]) / merged["offer_price"]

    # sector heat computed from the sample's OWN dates as a limited-universe
    # proxy for Ritter's "hot issue market" heat feature. In a production
    # run this should use the full EDGAR/424B4 IPO universe
    # (mf.hot_issue_heat against a broad ipo_universe.csv), not just the
    # 18-name sample -- flagged here, not hidden.
    universe = merged[["ipo_date", "day1_return"]].rename(
        columns={"day1_return": "first_day_return"}
    )
    heat_rows = []
    for _, row in merged.iterrows():
        heat = mf.hot_issue_heat(universe, row["ipo_date"])
        heat["ticker"] = row["ticker"]
        heat_rows.append(heat)
    heat_df = pd.DataFrame(heat_rows)
    merged = merged.merge(heat_df, on="ticker", how="left")
    # population_ipo_count_90d requires a live SEC EDGAR full-text search
    # query (see market_features.population_ipo_count_90d) -- not available
    # in offline seed mode, so it's left NaN (median-imputed downstream)
    # rather than silently substituted with the in-sample proxy.
    merged["population_ipo_count_90d"] = np.nan
    return merged


def build_market_table_live(ipo_list: pd.DataFrame, deal_csv_path: Path) -> pd.DataFrame:
    """Real fetch path. offer_price comes from the hand-collected
    deal_characteristics.csv (there is no free API for the exact IPO offer
    price -- it's read off the S-1/424B4 cover page), everything else
    (VIX, daily OHLC, first-day return, hot-issue heat) is pulled live."""
    deals = pd.read_csv(deal_csv_path)[["ticker", "offer_price"]]
    merged = ipo_list.merge(deals, on="ticker", how="left")

    logger.info("Fetching VIX series from FRED ...")
    vix_series = mf.fetch_vix_series()

    rows = []
    for _, row in merged.iterrows():
        ticker = row["ticker"]
        try:
            logger.info("Fetching daily OHLC for %s (Stooq, falling back to Yahoo) ...", ticker)
            ohlc = mf.fetch_daily_ohlc(ticker)
            fd = mf.first_day_return(row["offer_price"], ohlc, row["ipo_date"])
        except Exception as e:  # noqa: BLE001 - keep going for the rest of the sample
            logger.warning("OHLC fetch failed for %s: %s -- leaving day1_return blank", ticker, e)
            fd = {"day1_open": np.nan, "day1_close": np.nan, "day1_return": np.nan, "day1_open_pop": np.nan}
        vix = mf.vix_features_for_date(vix_series, row["ipo_date"])
        logger.info("Querying SEC EDGAR full-text search for population-level 90-day IPO volume (%s) ...", ticker)
        pop = mf.population_ipo_count_90d(row["ipo_date"])
        rows.append({"ticker": ticker, **fd, **vix, **pop})

    market_df = merged.merge(pd.DataFrame(rows), on="ticker", how="left")
    # Hand-verified day-1 closes fill (and override) downloaded ones before
    # the missing-target checks below, so a ticker whose free price history
    # starts after its IPO date is not reported as missing.
    market_df = apply_verified_day1_closes(market_df, deal_csv_path, recompute_heat=False)

    n_missing = market_df["day1_return"].isna().sum()
    if n_missing > 0:
        missing_tickers = market_df.loc[market_df["day1_return"].isna(), "ticker"].tolist()
        logger.warning(
            "day1_return is missing for %d/%d tickers (%s) -- these rows will "
            "break the model stage (LOOCV can't handle a NaN target). Fix the "
            "underlying OHLC fetch for these tickers, or drop them from "
            "ipo_list.csv, before running the model.",
            n_missing, len(market_df), missing_tickers,
        )
    if n_missing == len(market_df):
        raise RuntimeError(
            "day1_return is missing for ALL tickers -- both Stooq and Yahoo "
            "fetches failed for every ticker. This is a systemic fetch "
            "problem (bad URL, blocked request, no internet), not a "
            "per-ticker data issue. Check the OHLC fetch warnings above "
            "before re-running -- the model stage will otherwise crash with "
            "an opaque 'Input y contains NaN' error."
        )

    return _add_hot_issue_heat(market_df)


def _add_hot_issue_heat(market_df: pd.DataFrame) -> pd.DataFrame:
    market_df = market_df.drop(columns=["sector_heat_ipo_count_90d", "sector_heat_avg_return_90d"],
                               errors="ignore")
    universe = market_df[["ipo_date", "day1_return"]].rename(columns={"day1_return": "first_day_return"})
    heat_rows = []
    for _, row in market_df.iterrows():
        heat = mf.hot_issue_heat(universe, row["ipo_date"])
        heat["ticker"] = row["ticker"]
        heat_rows.append(heat)
    return market_df.merge(pd.DataFrame(heat_rows), on="ticker", how="left")


DAY1_MISMATCH_TOLERANCE = 0.02   # 2%: flag a downloaded close this far from the verified one


def apply_verified_day1_closes(dataset: pd.DataFrame, deal_csv_path: Path,
                               recompute_heat: bool = True) -> pd.DataFrame:
    """Make the hand-verified first-day close in deal_characteristics.csv
    (column `day1_close`) the source of truth for the target variable.

    Downloaded daily prices proved unreliable for exactly this number: for
    many IPOs the free price history does not start on the IPO day (see
    market_features.first_day_return). Where a verified close exists it
    replaces the downloaded one, day1_return is recomputed from it, and any
    downloaded close more than 2% away is logged so the disagreement is
    visible. The day-1 open is kept only if it came from a bar dated on the
    IPO date. Because the in-sample sector-heat feature averages EARLIER
    IPOs' day-1 returns, it is recomputed from the corrected targets.

    Safe to run on an existing live dataset (run_pipeline --mode model does),
    so correcting the target never requires repeating the 45-minute
    embedding step."""
    deals = pd.read_csv(deal_csv_path)
    if "day1_close" not in deals.columns:
        return dataset
    verified = deals.set_index("ticker")["day1_close"]
    out = dataset.copy()
    if "day1_price_source" not in out.columns:
        out["day1_price_source"] = np.where(out["day1_close"].notna(), "downloaded", "missing")
    for i, row in out.iterrows():
        v = verified.get(row["ticker"], np.nan)
        if pd.isna(v):
            continue
        fetched = row.get("day1_close", np.nan)
        if pd.notna(fetched) and abs(fetched - v) / v > DAY1_MISMATCH_TOLERANCE:
            logger.warning("%s: downloaded day-1 close %.2f differs from verified %.2f (%.1f%%); "
                           "using the verified value.", row["ticker"], fetched, v,
                           100 * (fetched - v) / v)
            out.loc[i, ["day1_open", "day1_open_pop"]] = np.nan   # came from the wrong bar
        out.loc[i, "day1_close"] = float(v)
        out.loc[i, "day1_return"] = (float(v) - row["offer_price"]) / row["offer_price"]
        out.loc[i, "day1_price_source"] = "hand_verified"
    return _add_hot_issue_heat(out) if recompute_heat else out


def build_dataset(mode: str = "seed") -> pd.DataFrame:
    ipo_list = load_ipo_list()
    deal_csv = RAW / "deal_characteristics.csv"

    if mode == "seed":
        risk_texts = load_risk_texts_seed()
        mdna_texts = {t: "" for t in risk_texts}  # no seed MD&A text; RF only for demo
        proceeds_texts = {t: "" for t in risk_texts}  # no seed Use of Proceeds text either
        market_df = build_market_table_seed(ipo_list)
        deal_df = df_.build_deal_feature_table(SEED / "deal_characteristics_seed.csv")
    elif mode == "live":
        risk_texts, mdna_texts, proceeds_texts = load_risk_texts_live()
        if not deal_csv.exists():
            raise FileNotFoundError(
                f"{deal_csv} not found. Copy data/seed/deal_characteristics_seed.csv "
                f"to {deal_csv} and replace every field with real, hand-collected "
                "numbers from each S-1 cover page / cap table (see README HOWTO)."
            )
        market_df = build_market_table_live(ipo_list, deal_csv)
        deal_df = df_.build_deal_feature_table(deal_csv)
    else:
        raise ValueError(mode)

    text_df = tf.build_text_feature_table(risk_texts, mdna_texts, proceeds_texts)

    dataset = (
        market_df.merge(text_df, on="ticker", how="left")
                 .merge(deal_df, on="ticker", how="left")
    )

    assert_point_in_time_integrity(dataset)

    out_path = PROCESSED / "ipo_dataset.csv"
    dataset.to_csv(out_path, index=False)
    logger.info("Wrote %d rows x %d cols to %s", *dataset.shape, out_path)
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["seed", "live"], default="seed")
    args = parser.parse_args()
    build_dataset(mode=args.mode)


if __name__ == "__main__":
    main()
