"""
Shared data access for Phases 1-3 (adapted from the earlier project).

Everything downstream works on WIDE date x ticker matrices built here:
    log_px      log adjusted close; NaN after a ticker's last traded day (stale vendor rows dropped)
                and on Tiingo rows with zero volume (vendor-padded halt days, e.g. SIVB March 2023)
    ret         simple daily return of adj_close. On the first missing day after a valid price
                (a halt, or the day after the last trade) it is the mark to the next valid price
                within GAP_MARK_DAYS rows, or 0 if there is none (closed at the last traded close).
                Engines force-exit on a missing day, so a held position books the move across
                the gap instead of silently dropping it. NaN on other missing days.
    member      bool, ticker was an S&P 500 member on that day (point-in-time; latest
                change-log snapshot dated on or before the day)

Prices are Yahoo plus the Tiingo fallback for delisted / acquired names Yahoo no longer
carries (data_pipeline.py), so the universe is not survivorship-biased towards today's names.
plus the GICS map and the corporate-events table.

GICS buckets come from gics_at(date): the point-in-time classification in force that month
(data/gics_monthly.parquet, built by gics_mapping.py). Set GICS_MODE=static to use the old
single current-structure table (data/gics.csv from gics.py) instead, e.g. for comparisons.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TRADING_DAYS = 252
GICS_MODE = os.environ.get("GICS_MODE", "pit")   # "pit" (point-in-time) or "static"
GAP_MARK_DAYS = 126                              # how far ahead a stuck position is marked


@dataclass
class Market:
    log_px: pd.DataFrame
    ret: pd.DataFrame
    member: pd.DataFrame
    gics: pd.DataFrame          # static map, index price_ticker (current GICS structure)
    events: pd.DataFrame
    last_traded: pd.Series      # ticker -> last day with volume > 0
    gics_pit: pd.DataFrame | None = None   # index (ym, price_ticker): sector_code, ig_code
    volume: pd.DataFrame | None = None     # daily share volume, same shape as log_px

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.log_px.index

    def gics_at(self, date) -> pd.DataFrame:
        """
        GICS classification (sector_code, ig_code) per price_ticker as of `date`'s month.
        Point-in-time by default. Tickers without a point-in-time row that month are left
        out (callers' reindex gives NaN, and NaN buckets are skipped): falling back to the
        static table would use today's classification, i.e. look-ahead.
        """
        if GICS_MODE == "static" or self.gics_pit is None:
            return self.gics[["sector_code", "ig_code"]]
        ym = pd.Timestamp(date).to_period("M")
        try:
            return self.gics_pit.xs(ym, level="ym")
        except KeyError:
            return self.gics_pit.iloc[:0].droplevel("ym")

    def spinoff_dates(self) -> dict[str, list[pd.Timestamp]]:
        ev = self.events[self.events["action"] == "break_pair"]
        return {t: sorted(g["date"]) for t, g in ev.groupby("ticker")}


def daily_membership(dates: pd.DatetimeIndex, cols) -> pd.DataFrame:
    """Member on day d = in the latest S&P 500 change-log snapshot dated on or before d,
    mapped to price tickers with the same aliases as data_pipeline.build_monthly_universe."""
    from data_pipeline import PERIOD_ALIASES, TICKER_ALIASES
    comp = pd.read_csv(DATA / "raw" / "sp500_historical_components.csv", parse_dates=["date"]).sort_values("date")
    snaps = comp.set_index("date")["tickers"]
    colix = {c: i for i, c in enumerate(cols)}
    M = np.zeros((len(dates), len(cols)), bool)
    pos = snaps.index.searchsorted(dates, side="right") - 1
    rows: dict = {}
    for i, k in enumerate(pos):
        if k < 0:
            continue
        # PERIOD_ALIASES depend on the date, so the cache key includes which aliases apply
        key = (k, tuple(dates[i] < pd.Timestamp(until) for _, until, _ in PERIOD_ALIASES))
        if key not in rows:
            row = np.zeros(len(cols), bool)
            for t in snaps.iloc[k].split(","):
                t = t.strip()
                pt = TICKER_ALIASES.get(t, t)
                for (pa, _, old), before in zip(PERIOD_ALIASES, key[1]):
                    if t == pa and before:
                        pt = old
                if pt in colix:
                    row[colix[pt]] = True
            rows[key] = row
        M[i] = rows[key]
    return pd.DataFrame(M, index=dates, columns=cols)


def gap_marked_returns(px: pd.DataFrame, horizon: int = GAP_MARK_DAYS) -> pd.DataFrame:
    """Daily returns; on the first missing day after a valid price, the mark to the next valid
    price within `horizon` rows (0 if none). See the module docstring."""
    ret = px.pct_change(fill_method=None)
    last = px.ffill().shift(1)                             # last valid price before each day
    nxt = px.bfill(limit=horizon)                          # next valid price on or after each day
    first_gap = px.isna() & px.shift(1).notna()
    mark = (nxt / last - 1).where(first_gap).fillna(0.0).where(first_gap)
    return ret.where(~first_gap, mark)


@lru_cache(maxsize=1)
def load_market() -> Market:
    p = pd.read_parquet(DATA / "prices.parquet", columns=["date", "ticker", "adj_close", "volume", "source"])
    p["ticker"] = p["ticker"].astype(str)
    # a real trading day for an S&P 500 stock has far more than 100 shares; vendors pad delisted
    # names with token-volume rows (e.g. AVB 2026-08-17: volume 1 after its last trade on 08-14)
    last_traded = p[p["volume"] > 100].groupby("ticker")["date"].max()
    # Tiingo pads halted names with flat zero-volume rows: treat them as missing prices
    # (Yahoo's zero-volume rows are real pre-listing / thin days and are kept)
    p.loc[(p["source"].astype(str) == "tiingo") & (p["volume"] <= 100), "adj_close"] = np.nan

    px = p.pivot(index="date", columns="ticker", values="adj_close").sort_index()
    # trading calendar: days on which most tickers have a price (drops vendor-only holidays)
    n = px.notna().sum(axis=1)
    px = px[n >= 0.5 * n.median()]
    # blank out stale rows after the last real trade (acquired names padded with flat prices)
    after = px.index.values[:, None] > last_traded.reindex(px.columns).values[None, :]
    px = px.mask(after)
    px = px.where(px > 0)

    ret = gap_marked_returns(px)
    member = daily_membership(px.index, px.columns)

    gics = pd.read_csv(DATA / "gics.csv").set_index("price_ticker")
    events = pd.read_csv(DATA / "corporate_events.csv", parse_dates=["date"])

    gics_pit = None
    pit_path = DATA / "gics_monthly.parquet"
    if pit_path.exists():
        gp = pd.read_parquet(pit_path).dropna(subset=["gics4"])
        gp["ym"] = gp["month_end"].dt.to_period("M")
        gp = gp.drop_duplicates(["ym", "price_ticker"])
        gics_pit = pd.DataFrame({
            "sector_code": gp["gics2"].astype(int).to_numpy(),
            "ig_code": gp["gics4"].astype(int).to_numpy(),
        }, index=pd.MultiIndex.from_arrays([gp["ym"], gp["price_ticker"]], names=["ym", "price_ticker"]))
    elif GICS_MODE == "pit":
        raise FileNotFoundError("data/gics_monthly.parquet missing: run gics_mapping.py (or set GICS_MODE=static)")
    volume = p.pivot(index="date", columns="ticker", values="volume").reindex(index=px.index, columns=px.columns)
    return Market(np.log(px), ret, member, gics, events, last_traded, gics_pit, volume)


def walk_forward_windows(dates: pd.DatetimeIndex, formation: int = 252, trading: int = 63):
    """Yield (form_start, form_end, trade_start, trade_end) as integer positions into `dates`.
    Formation [form_start, form_end] inclusive; trading (form_end, trade_end] inclusive."""
    t0 = formation - 1
    while t0 + 1 < len(dates):
        yield t0 - formation + 1, t0, t0 + 1, min(t0 + trading, len(dates) - 1)
        t0 += trading


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(np.sqrt(TRADING_DAYS) * r.mean() / r.std()) if r.std() > 0 else 0.0


def perf_stats(r: pd.Series, gross: pd.Series | None = None) -> dict:
    r = r.fillna(0.0)
    eq = (1 + r).cumprod()
    dd = eq / eq.cummax() - 1
    yrs = len(r) / TRADING_DAYS
    out = {
        "total_return": float(eq.iloc[-1] - 1),
        "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1) if yrs > 0 else np.nan,
        "ann_vol": float(r.std() * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(r),
        "max_drawdown": float(dd.min()),
        "hit_rate_days": float((r[r != 0] > 0).mean()) if (r != 0).any() else np.nan,
    }
    if gross is not None:
        out["avg_gross_leverage"] = float(gross.mean())
        out["max_gross_leverage"] = float(gross.max())
    return out
