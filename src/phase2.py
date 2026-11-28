"""
Phase 2 / 2.5: run the backtests.

  2a  Basic vectorised backtest of single pairs over a continuous timeline: static hedge ratio
      from the first formation window, enter at |z| > 2, exit when z crosses 0, 8 bps round trip.
      No loops: signals are forward-filled. Also plots the rolling hedge ratio (stability check).
  2b  Walk-forward portfolio: 2-year formation, 3-month out-of-sample trading blocks, three
      rule sets on the same pairs:
        Phase 2 raw          enter +/-2, exit 0, no stop, no cooldown, no costs
        Phase 2 + costs      the same with 8 bps round trip and 50 bps/yr borrow
        Phase 2.5            exit deadband 0.5, 5-day cooldown, stop at |z| 4, costs, half-life filter

Outputs: results/phase2_single_pairs.csv, results/phase2_books.csv, results/phase2_returns.parquet,
         results/phase2_trades.parquet, results/plots/phase2_*.png
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest import (COST_BPS, HOLDOUT_START, PHASE2_COSTS, PHASE2_RAW, PHASE25, Design, cached_blocks, load_tests,
                      perf, run_book, sharpe)
from common import RESULTS, load_market
from selection import ols

PLOTS = RESULTS / "plots"


def single_pair(m, y: str, x: str, entry=2.0, lookback=60, formation=504, cost_bps=COST_BPS) -> pd.DataFrame:
    """Fully vectorised single-pair backtest with a STATIC hedge ratio from the first `formation` days."""
    ly, lx = m.log_px[y], m.log_px[x]
    ok = ly.notna() & lx.notna()
    ly, lx = ly[ok], lx[ok]
    a, b, _ = ols(ly.iloc[:formation].to_numpy(), lx.iloc[:formation].to_numpy())
    spread = ly - b * lx - a
    z = (spread - spread.rolling(lookback).mean().shift(1)) / spread.rolling(lookback).std().shift(1)
    sig = pd.Series(np.nan, index=z.index)
    sig[z > entry] = -1.0                                         # short the spread
    sig[z < -entry] = 1.0                                         # long the spread
    crossed = np.sign(z) != np.sign(z.shift(1))                   # z crossed zero -> flat
    sig[crossed & sig.isna()] = 0.0
    pos = sig.ffill().fillna(0.0)
    pos.iloc[:formation] = 0.0                                    # trade only after the formation window
    wY, wX = 1 / (1 + b), b / (1 + b)
    leg = (wY * m.ret[y].reindex(pos.index) - wX * m.ret[x].reindex(pos.index)).fillna(0.0)
    ret = pos.shift(1).fillna(0.0) * leg - pos.diff().abs().fillna(0.0) * (cost_bps / 2) / 1e4
    roll_beta = ly.rolling(252).cov(lx) / lx.rolling(252).var()
    return pd.DataFrame({"spread": spread, "z": z, "pos": pos, "ret": ret, "beta_static": b, "beta_rolling": roll_beta})


def plot_single(df: pd.DataFrame, y: str, x: str, path):
    fig, ax = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    ax[0].plot(df["spread"], lw=0.8, color="#2a6fdb")
    ax[0].set_title(f"{y} / {x}: log spread, static hedge ratio {df['beta_static'].iloc[0]:.2f} from the first 2 years")
    ax[1].plot(df["z"], lw=0.6, color="#444")
    for lvl in (2, -2):
        ax[1].axhline(lvl, color="#c0392b", lw=0.7, ls="--")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].fill_between(df.index, -5, 5, where=df["pos"] != 0, color="#f39c12", alpha=0.18, step="mid")
    ax[1].set_ylim(-5, 5)
    ax[1].set_title("Rolling 60-day z-score (shaded = position open)")
    ax[2].plot(df["beta_rolling"], color="#8e44ad", lw=0.9)
    ax[2].axhline(df["beta_static"].iloc[0], color="k", ls="--", lw=0.6)
    ax[2].set_title("Rolling 252-day hedge ratio vs the static one (is the relationship stable?)")
    ax[3].plot((1 + df["ret"]).cumprod(), color="#27ae60")
    ax[3].set_title(f"Equity after 8 bps round trip, Sharpe {sharpe(df['ret'].iloc[504:]):.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    PLOTS.mkdir(parents=True, exist_ok=True)
    m = load_market()
    d = Design()
    tests = load_tests(d.formation)

    # ---- 2a: single pairs, fully vectorised
    cache = cached_blocks(m, tests, d)
    chosen = pd.concat([b.pairs for _, b, _ in cache if b is not None])
    top = chosen.groupby(["y", "x"]).size().sort_values(ascending=False)
    demo, frames = [], {}
    for y, x in list(top.index) + [("KO", "PEP")]:            # most-selected pairs with a sensible static beta
        df = single_pair(m, y, x)
        if df["beta_static"].iloc[0] > 0.2 and (len(demo) < 3 or (y, x) == ("KO", "PEP")):
            demo.append((y, x))
            frames[(y, x)] = df
        if len(demo) == 4:
            break
    rows = []
    for y, x in demo:
        df = frames[(y, x)]
        live = df["ret"].iloc[d.formation :]
        rows.append({"pair": f"{y}/{x}", "times_selected": int(top.get((y, x), 0)), "beta": df["beta_static"].iloc[0],
                     "round_trips": int((df["pos"].diff().abs() > 0).sum() // 2), **perf(live)})
        plot_single(df, y, x, PLOTS / f"phase2_single_{y}_{x}.png")
    single = pd.DataFrame(rows)
    single.to_csv(RESULTS / "phase2_single_pairs.csv", index=False)
    print("Phase 2a single pairs (static hedge ratio, vectorised):")
    print(single[["pair", "times_selected", "beta", "round_trips", "sharpe", "cagr", "max_dd"]].round(3).to_string(index=False))

    # ---- 2b / 2.5: walk-forward portfolio
    books, rets, trades = {}, {}, {}
    for name, p in [("Phase 2 raw", PHASE2_RAW), ("Phase 2 + costs", PHASE2_COSTS), ("Phase 2.5", PHASE25)]:
        out = run_book(m, tests, d, p, record=True, cache=cache)
        r = out["returns"]
        tr = out["trades"]
        rets[name] = r
        trades[name] = tr.assign(book=name)
        books[name] = {**perf(r), "sharpe_dev": sharpe(r[r.index < HOLDOUT_START]),
                       "sharpe_holdout": sharpe(r[r.index >= HOLDOUT_START]),
                       "gross_sharpe": sharpe(out["gross"]), "trades": len(tr), "win_rate": float((tr["pnl"] > 0).mean()),
                       "avg_hold_days": float(tr["days"].mean()), "avg_open_pairs": float(out["n_open"].mean()),
                       "avg_gross_exposure": float(out["exposure"].mean()),
                       "stop_exits": int((tr["exit"] == "stop").sum()), "forced_exits": int(tr["exit"].isin(
                           ["spinoff", "delisting", "left_index"]).sum())}
    bk = pd.DataFrame(books).T
    bk.to_csv(RESULTS / "phase2_books.csv")
    pd.DataFrame(rets).to_parquet(RESULTS / "phase2_returns.parquet")
    pd.concat(trades.values(), ignore_index=True).to_parquet(RESULTS / "phase2_trades.parquet", index=False)
    print("\nPhase 2b / 2.5 walk-forward books:")
    print(bk[["sharpe", "sharpe_dev", "sharpe_holdout", "gross_sharpe", "cagr", "max_dd", "trades", "win_rate",
              "avg_hold_days", "avg_open_pairs"]].astype(float).round(3).to_string())

    fig, ax = plt.subplots(figsize=(12, 5))
    for k, r in rets.items():
        ax.plot((1 + r).cumprod(), label=f"{k} (Sharpe {sharpe(r):.2f})", lw=1.2)
    ax.axvline(HOLDOUT_START, color="k", ls=":", lw=1)
    ax.set_title("Walk-forward equity: Phase 2 vs Phase 2.5")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "phase2_walkforward_equity.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
