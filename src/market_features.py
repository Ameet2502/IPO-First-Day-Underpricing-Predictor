"""
Market / macro condition features around each IPO's roadshow and pricing.

Three feature families:

1. VIX level and 30-trading-day change as of the pricing date (FRED series
   VIXCLS). Roadshow-period implied vol is a standard control in the
   underpricing literature as a proxy for market-wide risk appetite/
   uncertainty at the moment the deal is priced.

2. "Hot issue market" sector heat -- Ritter's own operationalization:
   trailing 90-calendar-day count of IPOs and their average first-day
   return, computed from a reference universe of all US IPOs (Jay
   Ritter's IPO database / EDGAR full-text search over Form 424B4 filings
   is the real-world source; here we take it as an input table you
   populate from that universe -- ipo_universe.csv).

3. First-day return itself: (close_day1 - offer_price) / offer_price,
   computed from an offer-price table and daily OHLC pulled from a
   market data API (Yahoo Finance / Stooq). This is the TARGET variable
   the model predicts, not a feature, but lives in this module because
   it is fetched the same way.

Data sources used when run with real internet:
  - FRED: https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS
    (no API key needed for the CSV endpoint; api.stlouisfed.org needs a
    free key if you want the JSON API instead)
  - Stooq daily OHLC (no key needed): https://stooq.com/q/d/l/?s={ticker}.us&i=d
  - Yahoo Finance chart API (unofficial but widely used):
    https://query1.finance.yahoo.com/v8/finance/chart/{ticker}
"""
from __future__ import annotations

import io
import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FRED_VIX_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS"
STOOQ_URL = "https://stooq.com/q/d/l/?s={ticker}.us&i=d"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
EDGAR_FULLTEXT_SEARCH_URL = "https://efts.sec.gov/LATEST/search-index"

# Several market-data sites (Stooq confirmed in production -- returned a
# blanket 404 for every single ticker, not a per-ticker data problem)
# return an error page or block the request outright when it looks like a
# bare script (no User-Agent). A normal browser-like header is enough.
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

REQUEST_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = 3  # doubles each retry: 3s, 6s, 12s


def _get_with_retry(url: str, **kwargs) -> requests.Response:
    """A single slow/flaky connection (confirmed in production: a plain
    FRED read-timeout on an otherwise-correct request, from Colab's
    network) shouldn't kill the whole pipeline run. Retries with
    exponential backoff before giving up and raising."""
    kwargs.setdefault("headers", REQUEST_HEADERS)
    kwargs.setdefault("timeout", REQUEST_TIMEOUT)
    last_exc = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, **kwargs)
            resp.raise_for_status()
            return resp
        except requests.exceptions.RequestException as e:
            last_exc = e
            if attempt < MAX_RETRIES:
                wait = RETRY_BACKOFF_SECONDS * (2 ** (attempt - 1))
                logger.warning(
                    "Request to %s failed (attempt %d/%d): %s -- retrying in %ds",
                    url, attempt, MAX_RETRIES, e, wait,
                )
                time.sleep(wait)
    raise last_exc


def _fetch_vix_series_fred() -> pd.Series:
    resp = _get_with_retry(FRED_VIX_URL)
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = ["date", "vix"]
    df["date"] = pd.to_datetime(df["date"])
    df["vix"] = pd.to_numeric(df["vix"], errors="coerce")
    return df.set_index("date")["vix"].dropna()


def _fetch_vix_series_yahoo() -> pd.Series:
    """Fallback when FRED is unreachable. Confirmed in production: FRED
    timed out on 3 straight retries with growing backoff from a Colab
    session that could reach both EDGAR and Yahoo/Stooq fine in the same
    run -- that pattern (one host consistently unreachable, others fine)
    means more retries against FRED won't help; a different data source
    for the same series is what actually fixes it. The CBOE VIX index
    trades on Yahoo's chart API as ticker '^VIX', fetched with the exact
    same helper already used for per-company OHLC."""
    ohlc = _fetch_daily_ohlc_yahoo("^VIX")
    return ohlc["Close"].dropna()


def fetch_vix_series() -> pd.Series:
    """Real fetch of the daily VIX close series, trying FRED first (the
    standard academic source for VIXCLS) and falling back to Yahoo
    Finance's '^VIX' index if FRED is unreachable."""
    try:
        return _fetch_vix_series_fred()
    except Exception as e:  # noqa: BLE001
        logger.warning("FRED VIX fetch failed (%s); falling back to Yahoo Finance ^VIX", e)
        return _fetch_vix_series_yahoo()


def vix_features_for_date(vix_series: pd.Series, pricing_date: str) -> dict:
    d = pd.Timestamp(pricing_date)
    window = vix_series[vix_series.index <= d].tail(30)
    if window.empty:
        return {"vix_level": np.nan, "vix_30d_change": np.nan, "vix_30d_avg": np.nan}
    level = window.iloc[-1]
    change = level - window.iloc[0]
    return {
        "vix_level": float(level),
        "vix_30d_change": float(change),
        "vix_30d_avg": float(window.mean()),
    }


def _fetch_daily_ohlc_stooq(ticker: str) -> pd.DataFrame:
    url = STOOQ_URL.format(ticker=ticker.lower())
    resp = _get_with_retry(url)
    df = pd.read_csv(io.StringIO(resp.text))
    df.columns = [c.strip() for c in df.columns]
    if "Date" not in df.columns or df.empty:
        raise ValueError(f"Stooq returned no usable data for {ticker} (columns: {list(df.columns)})")
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date")


def _fetch_daily_ohlc_yahoo(ticker: str) -> pd.DataFrame:
    """Fallback when Stooq has no data for a ticker (delisted, renamed,
    or simply missing from Stooq's coverage). Yahoo's chart API also
    requires a browser-like User-Agent or it blocks the request."""
    url = YAHOO_CHART_URL.format(ticker=ticker.upper())
    resp = _get_with_retry(url, params={"range": "max", "interval": "1d"})
    data = resp.json()
    result = data.get("chart", {}).get("result")
    if not result:
        raise ValueError(f"Yahoo Finance returned no chart data for {ticker}: {data.get('chart', {}).get('error')}")
    r = result[0]
    timestamps = r["timestamp"]
    quote = r["indicators"]["quote"][0]
    df = pd.DataFrame({
        "Date": pd.to_datetime(timestamps, unit="s").normalize(),
        "Open": quote["open"],
        "High": quote["high"],
        "Low": quote["low"],
        "Close": quote["close"],
        "Volume": quote["volume"],
    }).dropna(subset=["Close"])
    return df.set_index("Date")


def fetch_daily_ohlc(ticker: str) -> pd.DataFrame:
    """Real fetch of daily OHLC, trying Stooq first (no key required) and
    falling back to Yahoo Finance's chart API if Stooq has no data for
    this ticker. Returns a DataFrame indexed by date with columns
    Open/High/Low/Close/Volume."""
    try:
        return _fetch_daily_ohlc_stooq(ticker)
    except Exception as e:  # noqa: BLE001
        logger.warning("Stooq fetch failed for %s (%s); falling back to Yahoo Finance", ticker, e)
        return _fetch_daily_ohlc_yahoo(ticker)


def first_day_return(offer_price: float, ohlc: pd.DataFrame, ipo_date: str) -> dict:
    """First-day return from the price bar dated EXACTLY on the IPO date.

    FIXED BUG (v21), not a stylistic choice: this used to take the first bar
    on or after the IPO date (`ohlc.index >= ipo_date`). Yahoo Finance's
    daily history for many of these tickers does not start on the IPO day,
    so for ~20 of 28 companies that silently returned a LATER day's prices
    as "day 1" (e.g. Airbnb at $157.30 instead of its $144.71 first close;
    Robinhood +45% instead of -8%), corrupting the target variable itself.
    A bar from any other date is now refused: the row gets NaN plus the
    date of the first bar actually available, so the gap is visible and a
    hand-verified close (deal_characteristics.csv `day1_close`) can fill it.
    """
    d = pd.Timestamp(ipo_date).normalize()
    idx = pd.DatetimeIndex(ohlc.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    on_day = ohlc[idx == d]
    first_available = idx[idx >= d].min() if (idx >= d).any() else pd.NaT
    if on_day.empty:
        logger.error(
            "No price bar dated %s (first bar available: %s). Refusing to treat a later "
            "day as day 1; add a hand-verified day1_close for this ticker instead.",
            d.date(), None if pd.isna(first_available) else first_available.date(),
        )
        return {"day1_open": np.nan, "day1_close": np.nan, "day1_return": np.nan,
                "day1_open_pop": np.nan, "day1_bar_date": first_available}
    close = float(on_day["Close"].iloc[0])
    open_px = float(on_day["Open"].iloc[0])
    return {
        "day1_open": open_px,
        "day1_close": close,
        "day1_return": (close - offer_price) / offer_price,
        "day1_open_pop": (open_px - offer_price) / offer_price,
        "day1_bar_date": d,
    }


def population_ipo_count_90d(pricing_date: str, window_days: int = 90) -> dict:
    """TRUE population-level IPO volume, replacing the earlier version's
    in-sample-only proxy (which counted IPOs only within this project's own
    18-deal sample -- a real, disclosed limitation of the first iteration).
    Queries SEC EDGAR's full-text search index for the count of ALL Form
    424B4 filings (the final prospectus filed once an offering prices) in
    the trailing `window_days` before `pricing_date`, across every US
    issuer, not just this sample. No search query term is needed -- forms
    + a date range alone returns hits.total.value as a clean count (SEC's
    full-text search API also matches non-IPO follow-on offerings that use
    424B4; this is a directionally-correct volume proxy, not an exact IPO-
    only count, and is disclosed as such).

    Requires live internet (SEC EDGAR full-text search is not reachable
    from a fully offline environment). Falls back to NaN with a warning if
    unreachable, exactly like the other real-data fetchers in this module,
    rather than silently returning a fabricated number."""
    d = pd.Timestamp(pricing_date)
    start = d - timedelta(days=window_days)
    params = {
        "forms": "424B4",
        "startdt": start.strftime("%Y-%m-%d"),
        "enddt": d.strftime("%Y-%m-%d"),
    }
    try:
        resp = _get_with_retry(EDGAR_FULLTEXT_SEARCH_URL, params=params)
        data = resp.json()
        total = data.get("hits", {}).get("total", {}).get("value")
        return {"population_ipo_count_90d": float(total) if total is not None else np.nan}
    except Exception as e:  # noqa: BLE001
        logger.warning(
            "SEC EDGAR full-text search unreachable for population_ipo_count_90d "
            "(pricing_date=%s): %s -- leaving this feature as NaN (median-imputed "
            "downstream) rather than falling back to the in-sample proxy silently.",
            pricing_date, e,
        )
        return {"population_ipo_count_90d": np.nan}


def hot_issue_heat(ipo_universe: pd.DataFrame, pricing_date: str, window_days: int = 90) -> dict:
    """ipo_universe: DataFrame with columns ['ipo_date', 'first_day_return']
    covering as broad a set of US IPOs as you can assemble (ideally: all of
    them for the sample period, from Jay Ritter's founder/IPO datasets or
    an EDGAR 424B4 crawl). Returns count and average first-day return of
    IPOs priced in the trailing `window_days` before `pricing_date` --
    Ritter's own definition of a "hot" vs "cold" issue market."""
    d = pd.Timestamp(pricing_date)
    start = d - timedelta(days=window_days)
    window = ipo_universe[
        (pd.to_datetime(ipo_universe["ipo_date"]) >= start)
        & (pd.to_datetime(ipo_universe["ipo_date"]) < d)
    ]
    return {
        "sector_heat_ipo_count_90d": int(len(window)),
        "sector_heat_avg_return_90d": float(window["first_day_return"].mean()) if len(window) else np.nan,
    }
