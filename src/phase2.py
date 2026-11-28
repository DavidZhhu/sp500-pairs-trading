"""
Phase 2 / 2.5: run the backtests (course guide).

  2a  Basic vectorised backtest of single pairs over a continuous timeline: hedge ratio from the
      first year (OLS on prices), enter at |z| > 2, exit when z crosses 0, 8 bps round trip.
      No loops: signals are forward-filled. Also plots the rolling hedge ratio over time.
  2b  Walk-forward: one-year formation, three-month out-of-sample trading blocks.
        Phase 2     every pair with p < 0.05, beta > 0 and surviving the FDR cut; enter +/-2,
                    exit at 0; transaction costs
        Phase 2.5   adds the half-life filter (2-45 days), exit band 0.5, 5-day cooldown and the
                    short-borrow fee

Outputs: results/phase2_single_pairs.csv, results/phase2_books.csv, results/phase2_returns.parquet,
         results/phase2_trades.parquet, results/plots/phase2_*.png
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import COST_BPS, PHASE2, PHASE25, cached_blocks, load_tests, perf, run_book, sharpe
from common import RESULTS, load_market
from selection import FORMATION, ols

PLOTS = RESULTS / "plots"


def single_pair(m, y: str, x: str, entry=2.0, lookback=60, formation=FORMATION, cost_bps=COST_BPS) -> pd.DataFrame:
    """Fully vectorised single-pair backtest; hedge ratio from the first `formation` days."""
    py, px = np.exp(m.log_px[y]), np.exp(m.log_px[x])
    ok = py.notna() & px.notna()
    py, px = py[ok], px[ok]
    a, b, _ = ols(py.iloc[:formation].to_numpy(), px.iloc[:formation].to_numpy())
    spread = py - b * px - a
    z = (spread - spread.rolling(lookback).mean().shift(1)) / spread.rolling(lookback).std().shift(1)
    sig = pd.Series(np.nan, index=z.index)
    sig[z > entry] = -1.0                                         # short the spread
    sig[z < -entry] = 1.0                                         # long the spread
    crossed = np.sign(z) != np.sign(z.shift(1))                   # z crossed zero -> flat
    sig[crossed & sig.isna()] = 0.0
    pos = sig.ffill().fillna(0.0)
    pos.iloc[:formation] = 0.0                                    # trade only after the formation year
    # one share of Y against b shares of X; return on yesterday's gross notional
    pnl = pos.shift(1).fillna(0.0) * (py.diff() - b * px.diff()) / (py.shift(1) + abs(b) * px.shift(1))
    ret = pnl.fillna(0.0) - pos.diff().abs().fillna(0.0) * (cost_bps / 2) / 1e4
    roll_beta = py.rolling(252).cov(px) / px.rolling(252).var()
    return pd.DataFrame({"spread": spread, "z": z, "pos": pos, "ret": ret, "beta_static": b, "beta_rolling": roll_beta})


def plot_single(df: pd.DataFrame, y: str, x: str, path):
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(df["spread"], lw=0.8, color="#2a6fdb")
    ax[0].set_title(f"{y} - {df['beta_static'].iloc[0]:.2f} x {x}: spread in $, hedge ratio from the first year")
    ax[1].plot(df["z"], lw=0.6, color="#444")
    for lvl in (2, -2):
        ax[1].axhline(lvl, color="#c0392b", lw=0.7, ls="--")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].fill_between(df.index, -5, 5, where=df["pos"] != 0, color="#f39c12", alpha=0.18, step="mid")
    ax[1].set_ylim(-5, 5)
    ax[1].set_title("Rolling 60-day z-score (shaded = position open)")
    ax[2].plot(df["beta_rolling"], color="#8e44ad", lw=0.9)
    ax[2].axhline(df["beta_static"].iloc[0], color="k", ls="--", lw=0.6)
    ax[2].set_title("Rolling 252-day hedge ratio vs the first-year one (is the relationship stable?)")
    ax[3].plot((1 + df["ret"]).cumprod(), color="#27ae60")
    ax[3].set_title(f"Equity after 8 bps round trip, Sharpe {sharpe(df['ret'].iloc[FORMATION:]):.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    for old in PLOTS.glob("phase2_single_*.png"):
        old.unlink()
    m = load_market()
    tests = load_tests()

    # ---- 2b / 2.5: walk-forward portfolios
    books, rets, trades = {}, {}, {}
    for name, p in [("Phase 2", PHASE2), ("Phase 2.5", PHASE25)]:
        cache = cached_blocks(m, tests, p.hl_filter)
        out = run_book(m, tests, p, cache=cache, record=True)
        r, tr = out["returns"], out["trades"]
        rets[name] = r
        trades[name] = tr.assign(book=name)
        books[name] = {**perf(r), "gross_sharpe": sharpe(out["gross"]), "trades": len(tr),
                       "win_rate": float((tr["pnl"] > 0).mean()), "avg_hold_days": float(tr["days"].mean()),
                       "pairs_per_quarter": float(np.mean(out["pairs_per_block"])),
                       "quarters_in_cash": int((np.array(out["pairs_per_block"]) == 0).sum()),
                       "avg_open_pairs": float(out["n_open"].mean()), "avg_gross_exposure": float(out["exposure"].mean())}
        if name == "Phase 2.5":
            chosen = pd.concat([b.pairs for _, b, _ in cache if b is not None])
    bk = pd.DataFrame(books).T
    bk.to_csv(RESULTS / "phase2_books.csv")
    pd.DataFrame(rets).to_parquet(RESULTS / "phase2_returns.parquet")
    pd.concat(trades.values(), ignore_index=True).to_parquet(RESULTS / "phase2_trades.parquet", index=False)
    print("Phase 2 / 2.5 walk-forward books:")
    print(bk[["sharpe", "gross_sharpe", "cagr", "max_dd", "trades", "win_rate", "avg_hold_days",
              "pairs_per_quarter", "avg_open_pairs"]].astype(float).round(3).to_string())

    # ---- 2a: single pairs, fully vectorised (the most often selected pairs, plus KO/PEP)
    top = chosen.groupby(["y", "x"]).size().sort_values(ascending=False)
    demo = [tuple(ix) for ix in top.index[:3]] + ([("KO", "PEP")] if ("KO", "PEP") not in top.index[:3] else [])
    rows = []
    for y, x in demo:
        df = single_pair(m, y, x)
        live = df["ret"].iloc[FORMATION:]
        rows.append({"pair": f"{y}/{x}", "times_selected": int(top.get((y, x), 0)), "beta": df["beta_static"].iloc[0],
                     "round_trips": int((df["pos"].diff().abs() > 0).sum() // 2), **perf(live)})
        plot_single(df, y, x, PLOTS / f"phase2_single_{y}_{x}.png")
    single = pd.DataFrame(rows)
    single.to_csv(RESULTS / "phase2_single_pairs.csv", index=False)
    print("\nPhase 2a single pairs (vectorised, hedge ratio from the first year):")
    print(single[["pair", "times_selected", "beta", "round_trips", "sharpe", "cagr", "max_dd"]].round(3).to_string(index=False))

    fig, ax = plt.subplots(figsize=(12, 5))
    for k, r in rets.items():
        ax.plot((1 + r).cumprod(), label=f"{k} (Sharpe {sharpe(r):.2f})", lw=1.2)
    ax.set_title("Walk-forward equity: Phase 2 vs Phase 2.5")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "phase2_walkforward_equity.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
