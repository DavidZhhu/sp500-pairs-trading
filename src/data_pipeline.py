"""
Phase 0 data pipeline: point-in-time S&P 500 universe + daily prices via yfinance.

Outputs (under ./data):
    raw/sp500_historical_components.csv  cached copy of the fja05680/sp500 file
    universe_monthly.parquet             (month_end, ticker) PIT membership, one row per member per month
    prices/<TICKER>.parquet              per-ticker cache (resume-safe; re-runs skip cached tickers)
    prices.parquet                       all tickers combined, long format
    download_report.csv                  per-ticker status: ok / no_data, rows, first/last date

Price columns:
    close      split-adjusted close (yfinance "Close")
    adj_close  split- AND dividend-adjusted close (use this for returns / cointegration)
    splits     split ratio on the ex-date (0 when none) -> use for split-adjustment checks
    dividends  cash dividend on the ex-date

Usage:
    python src/data_pipeline.py                  # full run
    python src/data_pipeline.py --limit 20       # quick test on 20 tickers
    python src/data_pipeline.py --refresh        # ignore per-ticker cache and re-download
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

# ---------------------------------------------------------------- config
START = "2016-08-01"
END = "2026-08-31"  # inclusive month; yfinance end is exclusive, handled below

COMPONENTS_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RAW_DIR = DATA_DIR / "raw"
PRICE_DIR = DATA_DIR / "prices"

BATCH_SIZE = 50
MAX_RETRIES = 3

# PIT ticker -> ticker Yahoo now files the SAME company's continuous history under.
# Only plain renames / legal successors, each checked against Yahoo (history covers the
# old ticker's index period, price level matches the original company). Prices are stored
# once under the current ticker, so e.g. HCP, PEAK and DOC never appear as three "assets".
# NOT included on purpose: COG->DVN (Devon's history, not Cabot's), CBS/VIAB/VIAC->PSKY
# and CDAY->DAY (Yahoo has no history), CA (ticker reused by a new company in 2026).
TICKER_ALIASES = {
    "ABC": "COR",    # AmerisourceBergen -> Cencora (2023)
    "ADS": "BFH",    # Alliance Data -> Bread Financial (2022)
    "ANTM": "ELV",   # Anthem -> Elevance Health (2022)
    "ARNC": "HWM",   # Arconic Inc -> Howmet Aerospace (2020, after Arconic Corp spinoff)
    "BHGE": "BKR",   # Baker Hughes, a GE company -> Baker Hughes (2019)
    "BK": "BNY",     # Bank of New York Mellon (2026-05-21)
    "BLL": "BALL",   # Ball Corp (2022)
    "CTL": "LUMN",   # CenturyLink -> Lumen (2020)
    "DWDP": "DD",    # DowDuPont -> DuPont (2019; Dow & Corteva spinoffs -> check for breaks)
    "FBHS": "FBIN",  # Fortune Brands Home & Security -> Fortune Brands Innovations (2022)
    "FI": "FISV",    # Fiserv (2025)
    "FLT": "CPAY",   # FleetCor -> Corpay (2024)
    "GPS": "GAP",    # Gap Inc (2024)
    "HCP": "DOC",    # HCP -> Healthpeak (PEAK, 2019) -> DOC (2024)
    "PEAK": "DOC",
    "HFC": "DINO",   # HollyFrontier -> HF Sinclair (2022)
    "HRS": "LHX",    # Harris -> L3Harris (2019)
    "JEC": "J",      # Jacobs Engineering (2019)
    "KORS": "CPRI",  # Michael Kors -> Capri Holdings (2019)
    "MMC": "MRSH",   # Marsh McLennan (2026-01-14)
    "MYL": "VTRS",   # Mylan -> Viatris (2020)
    "SYMC": "GEN",   # Symantec -> NortonLifeLock (NLOK, 2019) -> Gen Digital (2022)
    "NLOK": "GEN",
    "PKI": "RVTY",   # PerkinElmer -> Revvity (2023)
    "PX": "LIN",     # Praxair -> Linde plc (2018)
    "RE": "EG",      # Everest Re -> Everest Group (2023)
    "SATS": "ECHO",  # EchoStar (2026)
    "TMK": "GL",     # Torchmark -> Globe Life (2019)
    "UTX": "RTX",    # United Technologies -> Raytheon Technologies (2020; Carrier/Otis spinoffs -> check)
    "WLTW": "WTW",   # Willis Towers Watson (2022)
    # same company, but the successor's history is only on Tiingo (Yahoo dropped it)
    "COG": "CTRA",   # Cabot Oil & Gas -> Coterra (2021); Coterra acquired by Devon 2026-05-07
    "CDAY": "DAY",   # Ceridian -> Dayforce (2024)
    "CBS": "PARA",   # CBS -> ViacomCBS (VIAC, 2019) -> Paramount Global (PARA, 2022)
    "VIAC": "PARA",
    "WYND": "TNL",   # Wyndham Worldwide -> Wyndham Destinations -> Travel + Leisure
    "DISCA": "WBD",  # Discovery -> Warner Bros. Discovery (2022)
    # renamed companies whose OLD ticker Yahoo has since given to someone else
    "FB": "META",    # Facebook -> Meta (2022); "FB" on Yahoo is now an unrelated security
    "LB": "BBWI",    # L Brands -> Bath & Body Works (2021); "LB" is now LandBridge
}

# Same ticker, different company over time: before `until`, the S&P member with this
# ticker is a different company, so it gets its own price id. "_OLD" ids have no
# free data source and will show up in missing_tickers.csv.
PERIOD_ALIASES = [
    # (pit ticker, until (exclusive), price ticker for months before `until`)
    ("IR", "2020-03-01", "TT"),          # Ingersoll-Rand plc -> Trane Technologies; IR reassigned to Gardner Denver
    ("DOW", "2019-01-01", "DOW_OLD"),    # Dow Chemical (into DowDuPont 2017); DOW reused by Dow Inc. (2019)
    ("FOX", "2019-03-19", "FOX_OLD"),    # Twenty-First Century Fox; FOX reused by Fox Corp. (2019)
    ("FOXA", "2019-03-19", "FOXA_OLD"),
]

# A downloaded series is accepted only if, for every contiguous stretch the ticker was in
# the index, it covers >= MIN_COVERAGE of business days and starts within START_GRACE_DAYS
# of that stretch. Catches reused tickers returning another company's prices.
MIN_COVERAGE = 0.90
START_GRACE_DAYS = 31  # later than this -> accepted, but noted for review

# Price ticker -> symbol to request from Tiingo when Yahoo has no history.
# (EQR merged with AVB into Vivmark, 2026-08-17; Tiingo files EQR's history under VMRK.
#  Bankrupt names continued trading OTC under a Q/B suffix.)
TIINGO_SYMBOLS = {
    "EQR": "VMRK",
    "SIVB": "SIVBQ",
    "FRC": "FRCB",
    "MNK": "MNKKQ",
    "ENDP": "ENDPQ",
    "BBBY": "BBBYQ",
}

# Tiingo free tier: 50 requests/hour, 1000/day -> ~72s between requests.
TIINGO_SLEEP = 75

COLUMN_MAP = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}


# ---------------------------------------------------------------- universe
def load_components(refresh: bool = False) -> pd.DataFrame:
    """Return the change-log of S&P 500 membership: one row per change date, tickers as a list."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / "sp500_historical_components.csv"
    if refresh or not path.exists():
        pd.read_csv(COMPONENTS_URL).to_csv(path, index=False)
    df = pd.read_csv(path, parse_dates=["date"])
    df["tickers"] = df["tickers"].str.split(",").apply(lambda xs: sorted(t.strip() for t in xs))
    return df.sort_values("date").reset_index(drop=True)


def build_monthly_universe(components: pd.DataFrame, start=START, end=END) -> pd.DataFrame:
    """
    Point-in-time membership at each month end: the most recent snapshot dated on or
    before that month end. Returns long format (month_end, ticker).
    """
    month_ends = pd.date_range(start, end, freq="ME")
    snap = components.set_index("date")["tickers"]
    rows = []
    for me in month_ends:
        members = snap.loc[:me]
        if members.empty:
            continue
        rows.extend((me, t) for t in members.iloc[-1])
    df = pd.DataFrame(rows, columns=["month_end", "ticker"])
    # price_ticker = the asset id to use for prices / pair formation (renames collapsed)
    df["price_ticker"] = df["ticker"].map(lambda t: TICKER_ALIASES.get(t, t))
    for t, until, pt in PERIOD_ALIASES:
        df.loc[(df["ticker"] == t) & (df["month_end"] < pd.Timestamp(until)), "price_ticker"] = pt
    return df


def index_stints(universe: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """price_ticker -> list of (start, end) date ranges of contiguous index membership."""
    out = {}
    for pt, months in universe.groupby("price_ticker")["month_end"]:
        ms = sorted(months.unique())
        runs, start, prev = [], ms[0], ms[0]
        for m in ms[1:]:
            if (m.to_period("M") - prev.to_period("M")).n > 1:
                runs.append((start, prev))
                start = m
            prev = m
        runs.append((start, prev))
        out[pt] = [(s - pd.offsets.MonthBegin(1), e) for s, e in runs]
    return out


def validate_series(dates: pd.Series, stints) -> tuple[bool, str]:
    """
    Does this price series plausibly belong to the company that was in the index?
    Reject if any membership stretch is < MIN_COVERAGE covered. A series that starts late
    is accepted but noted ("late start") for manual review: it can be a reused ticker,
    or just a short gap in the vendor's history.
    """
    dates = pd.DatetimeIndex(dates)
    notes = []
    for s, e in stints:
        inside = dates[(dates >= s) & (dates <= e)]
        if not inside.empty and (inside.min() - s).days <= START_GRACE_DAYS:
            s = inside.min()  # e.g. a spinoff that joined the index in its first trading month
        need = pd.bdate_range(s, e)
        cov = dates.isin(need).sum() / len(need)
        if cov < MIN_COVERAGE:
            first = inside.min().date() if not inside.empty else None
            return False, f"{cov:.0%} coverage of {s.date()}..{e.date()} (first in-range row {first})"
        if (inside.min() - s).days > START_GRACE_DAYS:
            notes.append(f"late start: {inside.min().date()} vs index from {s.date()}")
    return True, "; ".join(notes) or "ok"


def to_yahoo(ticker: str) -> str:
    """S&P list uses BRK.B / BF.B; Yahoo uses BRK-B / BF-B."""
    return ticker.replace(".", "-")


# ---------------------------------------------------------------- prices
def _cache_path(ticker: str) -> Path:
    return PRICE_DIR / f"{ticker}.parquet"


REJECTED_DIR = PRICE_DIR / "_rejected"
_rejections: list[dict] = []   # filled during a run, written to data/rejected_series.csv


def _accept_or_reject(df: pd.DataFrame, ticker: str, stints, source: str) -> bool:
    """Save df to the cache if it passes validate_series; otherwise park it in _rejected/."""
    ok, note = validate_series(df["date"], stints)
    if ok:
        df.to_parquet(_cache_path(ticker), index=False)
    else:
        REJECTED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(REJECTED_DIR / f"{ticker}.{source}.parquet", index=False)
        _rejections.append({"price_ticker": ticker, "source": source, "reason": note})
    return ok


def revalidate_cache(tickers: list[str], stints) -> None:
    """Re-check cached series (e.g. after alias changes); move failures to _rejected/."""
    for t in tickers:
        path = _cache_path(t)
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        src = df["source"].iloc[0] if "source" in df.columns else "yahoo"
        ok, note = validate_series(df["date"], stints[t])
        if not ok:
            REJECTED_DIR.mkdir(parents=True, exist_ok=True)
            path.rename(REJECTED_DIR / f"{t}.{src}.parquet")
            _rejections.append({"price_ticker": t, "source": src, "reason": note})
            print(f"  cached {t} ({src}) rejected: {note}")


def _tidy(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    df = raw.rename(columns=COLUMN_MAP)
    df = df[[c for c in COLUMN_MAP.values() if c in df.columns]].dropna(how="all", subset=["close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    df.insert(0, "ticker", ticker)
    df["source"] = "yahoo"
    return df.reset_index()


def _download_batch(yahoo_tickers: list[str], start: str, end: str) -> pd.DataFrame:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return yf.download(
                yahoo_tickers,
                start=start,
                end=end,
                auto_adjust=False,  # keep both Close and Adj Close
                actions=True,       # Dividends + Stock Splits
                group_by="ticker",
                threads=True,
                progress=False,
            )
        except Exception as e:  # network hiccups / rate limits
            wait = 5 * attempt
            print(f"  batch failed ({e!r}), retry {attempt}/{MAX_RETRIES} in {wait}s")
            time.sleep(wait)
    return pd.DataFrame()


def fetch_prices(tickers: list[str], stints, refresh: bool = False, start=START, end=END) -> None:
    """Download daily OHLCV + actions for `tickers` from Yahoo, caching one parquet per ticker."""
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    end_excl = (pd.Timestamp(end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    todo = [t for t in tickers if refresh or not _cache_path(t).exists()]
    print(f"{len(tickers)} tickers, {len(tickers) - len(todo)} cached, {len(todo)} to download")

    for i in range(0, len(todo), BATCH_SIZE):
        batch = todo[i : i + BATCH_SIZE]
        ymap = {to_yahoo(t): t for t in batch}
        print(f"batch {i // BATCH_SIZE + 1}/{-(-len(todo) // BATCH_SIZE)}: {batch[0]} .. {batch[-1]}")
        raw = _download_batch(list(ymap), start, end_excl)

        for ysym, t in ymap.items():
            sub = raw[ysym] if isinstance(raw.columns, pd.MultiIndex) and ysym in raw.columns.get_level_values(0) else pd.DataFrame()
            df = _tidy(sub, t) if not sub.empty else pd.DataFrame()
            if not df.empty:
                _accept_or_reject(df, t, stints[t], "yahoo")
        time.sleep(1)  # be polite to Yahoo



def combine_cache(tickers: list[str]) -> pd.DataFrame:
    frames = []
    for t in tickers:
        if _cache_path(t).exists():
            df = pd.read_parquet(_cache_path(t))
            if "source" not in df.columns:
                df["source"] = "yahoo"
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------- Tiingo fallback
def _tiingo_get(symbol: str, key: str, start=START, end=END) -> pd.DataFrame | None:
    """One Tiingo daily-prices request. Returns None if the symbol is unknown."""
    url = f"https://api.tiingo.com/tiingo/daily/{symbol}/prices"
    headers = {"Authorization": f"Token {key}", "Content-Type": "application/json"}
    for attempt in range(1, MAX_RETRIES + 1):
        r = requests.get(url, params={"startDate": start, "endDate": end}, headers=headers, timeout=60)
        if r.status_code == 200:
            data = r.json()
            return pd.DataFrame(data) if data else None
        if r.status_code == 404:
            return None
        if r.status_code in (401, 403):
            raise RuntimeError(f"Tiingo rejected the API key ({r.status_code}): {r.text[:200]}")
        if r.status_code == 429 or "hourly" in r.text.lower():
            print(f"  Tiingo rate limit hit, sleeping 10 min ({attempt}/{MAX_RETRIES})")
            time.sleep(600)
            continue
        print(f"  Tiingo {symbol}: HTTP {r.status_code} {r.text[:120]}")
        time.sleep(10 * attempt)
    return None


def _tiingo_tidy(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Convert Tiingo's raw prices to the same schema as the Yahoo data (split-adjusted OHLC)."""
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df = df.sort_values("date").reset_index(drop=True)
    split = df["splitFactor"].fillna(1.0).replace(0, 1.0)
    # factor to divide each day's raw price by = product of all LATER split ratios
    later = split[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    out = pd.DataFrame({
        "date": df["date"],
        "ticker": ticker,
        "open": df["open"] / later,
        "high": df["high"] / later,
        "low": df["low"] / later,
        "close": df["close"] / later,
        "adj_close": df["adjClose"],
        "volume": (df["volume"] * later).astype(float),
        "dividends": df["divCash"] / later,
        "splits": split.where(split != 1.0, 0.0),
        "source": "tiingo",
    })
    return out


def fetch_tiingo(stints, price_tickers: list[str], refresh: bool = False) -> None:
    """
    For price tickers Yahoo couldn't supply, try Tiingo (needs TIINGO_API_KEY or .tiingo_key).
    Results go through the same validate_series check as Yahoo data.
    """
    key = os.environ.get("TIINGO_API_KEY")
    key_file = Path(__file__).resolve().parents[1] / ".tiingo_key"
    if not key and key_file.exists():
        key = key_file.read_text().strip()
    if key == "your_token_here":
        key = None
    # tickers Tiingo already answered (not listed / rejected) are not re-requested unless refresh
    log_path = DATA_DIR / "tiingo_log.csv"
    tried = set() if refresh or not log_path.exists() else set(pd.read_csv(log_path)["price_ticker"])
    todo = [t for t in price_tickers if refresh or (not _cache_path(t).exists() and t not in tried)]
    if not todo:
        return
    if not key:
        print(f"\n{len(todo)} tickers missing from Yahoo. Set TIINGO_API_KEY (or write it to .tiingo_key) "
              "to fetch them from Tiingo.")
        return

    print(f"\nTiingo fallback: {len(todo)} tickers (~{len(todo) * TIINGO_SLEEP / 60:.0f} min at the free-tier rate)")
    log = []
    for n, t in enumerate(todo, 1):
        sym = TIINGO_SYMBOLS.get(t, t).replace(".", "-")
        raw = _tiingo_get(sym, key)
        status = "not_on_tiingo"
        if raw is not None and not raw.empty:
            df = _tiingo_tidy(raw, t)
            ok = _accept_or_reject(df, t, stints[t], "tiingo")
            status = ("ok: " + validate_series(df["date"], stints[t])[1]) if ok else \
                     f"rejected: {_rejections[-1]['reason']} (likely another company on a reused ticker)"
        print(f"  [{n}/{len(todo)}] {t}" + (f" via {sym}" if sym != t else "") + f": {status}")
        log.append({"price_ticker": t, "tiingo_symbol": sym, "status": status})
        if n < len(todo):
            time.sleep(TIINGO_SLEEP)
    # append to the log so earlier runs' results are kept
    log_path = DATA_DIR / "tiingo_log.csv"
    new = pd.DataFrame(log)
    if log_path.exists():
        old = pd.read_csv(log_path)
        new = pd.concat([old[~old["price_ticker"].isin(new["price_ticker"])], new])
    new.sort_values("price_ticker").to_csv(log_path, index=False)


def load_prices(field: str = "adj_close") -> pd.DataFrame:
    """Convenience loader: wide date x ticker matrix of one field from data/prices.parquet."""
    df = pd.read_parquet(DATA_DIR / "prices.parquet", columns=["date", "ticker", field])
    return df.pivot(index="date", columns="ticker", values=field).sort_index()


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download everything")
    ap.add_argument("--limit", type=int, help="only the first N tickers (for testing)")
    args = ap.parse_args()

    components = load_components(refresh=args.refresh)
    universe = build_monthly_universe(components)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    universe.to_parquet(DATA_DIR / "universe_monthly.parquet", index=False)

    tickers = sorted(universe["price_ticker"].unique())
    print(f"PIT universe {START} → {END}: {universe['month_end'].nunique()} months, "
          f"{universe['ticker'].nunique()} PIT tickers → {len(tickers)} price tickers after renames")
    if args.limit:
        tickers = tickers[: args.limit]

    stints = index_stints(universe)
    revalidate_cache(tickers, stints)
    fetch_prices(tickers, stints, refresh=args.refresh)
    fetch_tiingo(stints, [t for t in tickers if not _cache_path(t).exists()])
    if _rejections:
        rej = pd.DataFrame(_rejections).drop_duplicates()
        rej.to_csv(DATA_DIR / "rejected_series.csv", index=False)
        print(f"{len(rej)} series rejected (wrong company / too little coverage) → data/rejected_series.csv")
    prices = combine_cache(tickers)
    prices = prices.sort_values(["ticker", "date"]).reset_index(drop=True)
    prices["ticker"] = prices["ticker"].astype("category")
    prices["source"] = prices["source"].astype("category")
    prices.to_parquet(DATA_DIR / "prices.parquet", index=False)

    # per-ticker report
    g = prices.groupby("ticker", observed=True)
    rep = pd.DataFrame({
        "rows": g.size(), "first_date": g["date"].min().dt.date,
        "last_date": g["date"].max().dt.date, "n_splits": g["splits"].apply(lambda s: int((s > 0).sum())),
        "source": g["source"].first(),
    }).reindex(tickers)
    rep.insert(0, "status", rep["rows"].notna().map({True: "ok", False: "no_data"}))
    dates = {t: d for t, d in prices.groupby("ticker", observed=True)["date"]}
    rep["validation"] = [validate_series(dates[t], stints[t])[1] if t in dates else "" for t in rep.index]
    rep.rename_axis("price_ticker").to_csv(DATA_DIR / "download_report.csv")

    # PIT tickers we still have no prices for -> need another data source
    have = set(prices["ticker"].unique())
    miss = universe[~universe["price_ticker"].isin(have) & universe["price_ticker"].isin(tickers)]
    miss = (miss.groupby("ticker").month_end.agg(in_index_from="min", in_index_to="max", months_in_index="count")
                .sort_values("months_in_index", ascending=False))
    miss.to_csv(DATA_DIR / "missing_tickers.csv")

    pit_total = universe.loc[universe["price_ticker"].isin(tickers)]
    cov = pit_total["price_ticker"].isin(have).mean()
    print(f"\nSaved {len(prices):,} rows for {len(have)}/{len(tickers)} price tickers → {DATA_DIR / 'prices.parquet'}")
    print(f"PIT ticker-months covered: {cov:.1%}")
    if len(miss):
        print(f"{len(miss)} PIT tickers still have no price history → data/missing_tickers.csv")


if __name__ == "__main__":
    main()
