"""
Phase 0 data checks: split verification, corporate-action anomaly flags, coverage analysis.

Reads  data/prices.parquet, data/universe_monthly.parquet  (from data_pipeline.py)
Writes data/checks/
    split_check.csv        every recorded split: was the price series actually adjusted?
    anomalies.csv          flagged events to validate (web search / manual review)
    coverage_by_ticker.csv share of in-index trading days with a price, per ticker
    coverage_heatmap.png   ticker x month coverage (grey = not in the index that month)
    anomaly_plots.png      price charts of the largest in-window anomalies

"In window" = while the stock was in the index, plus a 1-year formation lookback before it
joined. Anomalies outside the window can't affect pair formation or trading, so they are
kept in the CSV but not counted as action items.

Usage:
    python src/data_checks.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
OUT = DATA / "checks"

JUMP = 0.40            # |daily adj return| above this is flagged (PDF: > 40%)
VOLUME_GAP_DAYS = 15   # >= 3 weeks of no trading (missing row or zero volume)
REAPPEAR_DAYS = 30     # >= ~6 weeks with no rows at all, then data resumes
LOOKBACK_DAYS = 365    # formation lookback before joining the index
SPLIT_FACTORS = [2, 3, 4, 5, 8, 10, 15, 20, 1 / 2, 1 / 3, 1 / 4, 1 / 5, 1 / 8, 1 / 10, 1 / 15, 1 / 20]


# ---------------------------------------------------------------- loading
def load():
    p = pd.read_parquet(DATA / "prices.parquet")
    p["ticker"] = p["ticker"].astype(str)
    p["source"] = p["source"].astype(str)
    p = p.sort_values(["ticker", "date"]).reset_index(drop=True)
    u = pd.read_parquet(DATA / "universe_monthly.parquet")
    return p, u


def market_calendar(p: pd.DataFrame) -> pd.DatetimeIndex:
    """Trading days = dates on which at least half the usual number of tickers have a row."""
    n = p.groupby("date").size()
    return pd.DatetimeIndex(n.index[n >= 0.5 * n.median()])


def membership(u: pd.DataFrame):
    mem = (u[["month_end", "price_ticker"]].drop_duplicates()
           .rename(columns={"price_ticker": "ticker"}))
    mem["ym"] = mem["month_end"].dt.to_period("M")
    span = mem.groupby("ticker")["month_end"].agg(first_month="min", last_month="max")
    span["win_start"] = span["first_month"] - pd.offsets.MonthBegin(1) - pd.Timedelta(days=LOOKBACK_DAYS)
    span["win_end"] = span["last_month"]
    return mem, span


def annotate(df: pd.DataFrame, mem: pd.DataFrame, span: pd.DataFrame) -> pd.DataFrame:
    """Add in_index (member that month) and in_window (index period + lookback) columns."""
    if df.empty:
        return df.assign(in_index=pd.Series(dtype=bool), in_window=pd.Series(dtype=bool))
    members = set(zip(mem["ticker"], mem["ym"]))
    ym = df["date"].dt.to_period("M")
    df["in_index"] = [(t, m) in members for t, m in zip(df["ticker"], ym)]
    s = span.reindex(df["ticker"])
    df["in_window"] = (df["date"].values >= s["win_start"].values) & (df["date"].values <= s["win_end"].values)
    return df


# ---------------------------------------------------------------- 1. splits
def check_splits(p: pd.DataFrame) -> pd.DataFrame:
    """
    For every recorded split, compare the close-to-close move on the split date with the
    split ratio. Adjusted data: normal move. Unadjusted: close drops by ~1/ratio.
    """
    prev_close = p.groupby("ticker")["close"].shift()
    s = p.loc[p["splits"] > 0, ["ticker", "date", "splits", "close", "source"]].copy()
    s["prev_close"] = prev_close[s.index]
    s["close_move"] = s["close"] / s["prev_close"] - 1
    log_ratio = np.log(s["splits"])
    # unadjusted data drops by ~1/ratio on the split date; allow 25% of the split's own size
    unadjusted = (np.log(s["close"] / s["prev_close"]) + log_ratio).abs() < 0.25 * log_ratio.abs()
    s["status"] = np.select(
        [s["prev_close"].isna(),
         log_ratio.abs() < np.log(1.2),   # e.g. 1.065: vendors record spinoffs as fractional "splits"
         unadjusted],
        ["first row", "spinoff-style factor (not a real split; check for spinoff break)", "NOT ADJUSTED"],
        default="ok",
    )
    return s


# ---------------------------------------------------------------- 2. anomalies
def _nearest_split_factor(ratio: float) -> float | None:
    for f in SPLIT_FACTORS:
        if abs(np.log(ratio) - np.log(1 / f)) < 0.05:
            return f
    return None


def flag_jumps(p: pd.DataFrame) -> pd.DataFrame:
    """Daily |adj_close return| > JUMP. Labels moves that look like an unrecorded split."""
    g = p.groupby("ticker")
    ret = g["adj_close"].pct_change()
    close_ratio = p["close"] / g["close"].shift()
    gap_days = g["date"].diff().dt.days
    m = ret.abs() > JUMP
    out = p.loc[m, ["ticker", "date", "source"]].copy()
    out["value"] = ret[m]
    detail = []
    for r, cr, gd, sp in zip(ret[m], close_ratio[m], gap_days[m], p.loc[m, "splits"]):
        f = _nearest_split_factor(cr) if pd.notna(cr) and cr > 0 else None
        if gd > 10:
            detail.append(f"{r:+.0%} across a {gd:.0f}-day data gap")
        elif f and sp == 0:
            detail.append(f"{r:+.0%}; close ratio ~1/{f:g} with no split recorded -> possible unrecorded split")
        else:
            detail.append(f"{r:+.0%} in one day")
    out["detail"] = detail
    out["type"] = np.where(out["detail"].str.contains("unrecorded split"), "possible_unrecorded_split", "price_jump")
    return out


def flag_gaps(p: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Walk each ticker over the market calendar between its first and last row:
      reappear    = run of >= REAPPEAR_DAYS trading days with NO rows, then data resumes
      volume_gap  = run of >= VOLUME_GAP_DAYS days with no row or zero volume
    """
    rows = []
    for t, df in p.groupby("ticker", sort=False):
        days = cal[(cal >= df["date"].iloc[0]) & (cal <= df["date"].iloc[-1])]
        s = df.set_index("date").reindex(days)
        missing = s["close"].isna().to_numpy()
        no_trade = missing | (s["volume"].fillna(0).to_numpy() == 0)
        for flags, min_len, kind in [(missing, REAPPEAR_DAYS, "reappear"), (no_trade, VOLUME_GAP_DAYS, "volume_gap")]:
            # run-length encode the boolean array
            edges = np.flatnonzero(np.diff(np.r_[0, flags.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                n = b - a
                if n < min_len:
                    continue
                if kind == "volume_gap" and missing[a:b].all() and n >= REAPPEAR_DAYS:
                    continue  # already reported as 'reappear'
                rows.append({
                    "ticker": t, "date": days[a], "type": kind, "source": df["source"].iloc[0],
                    "value": n,
                    "detail": f"{n} trading days {'without data' if kind == 'reappear' else 'without trades'} "
                              f"{days[a].date()} -> {days[b - 1].date()}",
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. coverage
def coverage(p: pd.DataFrame, mem: pd.DataFrame, cal: pd.DatetimeIndex):
    cal_ym = pd.Series(cal.to_period("M"))
    days_in_month = cal_ym.value_counts()
    have = p.loc[p["adj_close"].notna() & p["date"].isin(cal), ["ticker", "date"]]
    cnt = have.groupby(["ticker", have["date"].dt.to_period("M")]).size()
    m = mem.copy()
    m["days_with_price"] = cnt.reindex(list(zip(m["ticker"], m["ym"]))).fillna(0).to_numpy()
    m["coverage"] = (m["days_with_price"] / days_in_month.reindex(m["ym"]).to_numpy()).clip(upper=1)
    by_ticker = (m.groupby("ticker")
                   .agg(months_in_index=("ym", "size"), mean_coverage=("coverage", "mean"),
                        months_below_90pct=("coverage", lambda c: int((c < 0.9).sum())))
                   .sort_values("mean_coverage"))
    return m, by_ticker


def plot_heatmap(m: pd.DataFrame, by_ticker: pd.DataFrame, path: Path):
    mat = m.pivot(index="ticker", columns="ym", values="coverage")
    order = m.groupby("ticker")["ym"].min().sort_values(kind="stable").index
    mat = mat.reindex(order)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(16, 12), gridspec_kw={"width_ratios": [3, 1]})
    cmap = plt.get_cmap("RdYlGn").copy()
    cmap.set_bad("#e6e6e6")
    im = ax.imshow(mat.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
    xt = np.arange(0, mat.shape[1], 12)
    ax.set_xticks(xt, [str(mat.columns[i]) for i in xt], rotation=45)
    ax.set_yticks([])
    ax.set_ylabel(f"{mat.shape[0]} tickers (sorted by month joined)")
    ax.set_title("Share of trading days with a price, per month in the index (grey = not in index)")
    fig.colorbar(im, ax=ax, fraction=0.02)

    worst = by_ticker.head(30).iloc[::-1]
    ax2.barh(worst.index, worst["mean_coverage"], color=["#d62728" if c < 0.9 else "#ff7f0e" if c < 0.99 else "#2ca02c"
                                                        for c in worst["mean_coverage"]])
    ax2.set_xlim(0, 1)
    ax2.set_title("30 lowest-coverage tickers")
    ax2.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_anomalies(p: pd.DataFrame, anomalies: pd.DataFrame, span: pd.DataFrame, path: Path, n: int = 12):
    a = anomalies[anomalies["in_window"] & anomalies["type"].isin(["price_jump", "possible_unrecorded_split", "reappear"])]
    a = a.assign(size=a["value"].abs()).sort_values("size", ascending=False).drop_duplicates("ticker").head(n)
    if a.empty:
        return
    cols = 3
    fig, axes = plt.subplots(-(-len(a) // cols), cols, figsize=(15, 3.2 * -(-len(a) // cols)), squeeze=False)
    for ax, (_, r) in zip(axes.flat, a.iterrows()):
        s = p.loc[p["ticker"] == r["ticker"]].set_index("date")["adj_close"]
        ax.plot(s.index, s.values, lw=0.8)
        ax.axvspan(span.loc[r["ticker"], "first_month"] - pd.offsets.MonthBegin(1),
                   span.loc[r["ticker"], "last_month"], color="tab:green", alpha=0.08, label="in index")
        ax.axvline(r["date"], color="tab:red", lw=1, ls="--")
        ax.set_yscale("log")
        ax.set_title(f"{r['ticker']}  {r['date'].date()}  {r['type']}", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(a):]:
        ax.axis("off")
    fig.suptitle("Largest in-window anomalies (adj_close, log scale; green = in index; red = flagged date)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p, u = load()
    mem, span = membership(u)
    cal = market_calendar(p)

    splits = check_splits(p)
    splits.to_csv(OUT / "split_check.csv", index=False)

    anomalies = pd.concat([flag_jumps(p), flag_gaps(p, cal)], ignore_index=True)
    anomalies = annotate(anomalies, mem, span)
    anomalies = anomalies.sort_values(["in_window", "ticker", "date"], ascending=[False, True, True])
    anomalies = anomalies[["ticker", "date", "type", "detail", "value", "in_index", "in_window", "source"]]
    anomalies.to_csv(OUT / "anomalies.csv", index=False)

    m, by_ticker = coverage(p, mem, cal)
    by_ticker.to_csv(OUT / "coverage_by_ticker.csv")
    plot_heatmap(m, by_ticker, OUT / "coverage_heatmap.png")
    plot_anomalies(p, anomalies, span, OUT / "anomaly_plots.png")

    # ---- summary
    print(f"Splits recorded: {len(splits)}  |  " + ", ".join(f"{k}: {v}" for k, v in splits["status"].value_counts().items()))
    print("\nAnomalies (in window = in index or 1y lookback before joining):")
    print(pd.crosstab(anomalies["type"], anomalies["in_window"].map({True: "in_window", False: "outside"})))
    inw = anomalies[anomalies["in_window"]]
    print(f"\n{inw['ticker'].nunique()} tickers with in-window anomalies -> {OUT / 'anomalies.csv'}")
    with_index = m[m["coverage"].notna()]
    print(f"\nCoverage: {with_index['coverage'].mean():.2%} of in-index trading days have a price; "
          f"{(by_ticker['mean_coverage'] < 0.99).sum()} tickers below 99%, "
          f"{(by_ticker['mean_coverage'] < 0.90).sum()} below 90%")
    print(f"Outputs in {OUT}")


if __name__ == "__main__":
    main()
