"""
Phase 3: hyperparameter grid search, fitted in sample only.

Grid (the guide's): entry z {1.5, 2.0, 2.5} x exit z {0, 0.25, 0.5} x stop-loss z {3.5, 4.0, 4.5}
x rolling lookback {20, 40, 60} days = 81 combinations. Never fitted: the cointegration p-value
limit (0.05), the half-life band, costs (8 bps round trip + 50 bps/yr borrow), the cooldown.

Three ways of using the grid, all strictly in sample at the time of each decision:

  A. Walk-forward re-tuning (primary). Before each 3-month block, every combination is scored by
     its Sharpe over ALL earlier out-of-sample blocks (expanding window, at least 4 blocks = 1 year;
     before that the Phase 2.5 defaults trade). The best combination trades the next block.
  B. Walk-forward re-tuning on the formation window. Each combination is scored by back-testing the
     block's own pairs over their 2-year formation window (the guide's literal "in-sample"). Biased
     upwards, because the pairs were picked for mean-reverting in exactly that window.
  C. Single split (overfitting diagnostic). In sample = development blocks (Aug 2018 - Oct 2023),
     out of sample = holdout (Nov 2023 - Aug 2026). Rank correlation of in-sample vs out-of-sample
     Sharpe across the 81 combinations shows whether in-sample ranking carries over.

Outputs: results/phase3_grid.csv (per-combination Sharpe: full, dev, holdout), results/phase3_choices.csv,
         results/phase3_returns.parquet (books), results/phase3_grid_returns.parquet, results/phase3_summary.json
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from backtest import (HOLDOUT_START, PHASE25, Design, Params, build_block, cached_blocks, load_tests, perf, run_book,
                      sharpe, simulate)
from common import RESULTS, load_market, walk_forward_windows
from selection import STEP

ENTRY = [1.5, 2.0, 2.5]
EXIT = [0.0, 0.25, 0.5]
STOP = [3.5, 4.0, 4.5]
LOOKBACK = [20, 40, 60]
GRID = [Params(entry=e, exit=x, stop=s, lookback=L) for e, x, s, L in itertools.product(ENTRY, EXIT, STOP, LOOKBACK)]
MIN_HISTORY_BLOCKS = 4


def label(p: Params) -> str:
    return f"{p.entry}/{p.exit}/{p.stop}/{p.lookback}"


def grid_block_returns(m, tests, d: Design, cache) -> tuple[pd.DataFrame, list]:
    """Daily out-of-sample returns of every combination (columns) on the stitched calendar, plus
    the list of (window, dates) blocks."""
    cols = {}
    for p in GRID:
        cols[label(p)] = run_book(m, tests, d, p, cache=cache)["returns"]
    return pd.DataFrame(cols), [(w, dates) for w, _, dates in cache]


def choose_trailing(R: pd.DataFrame, blocks_: list) -> dict:
    """A: before each block, pick the combination with the best Sharpe over all earlier blocks."""
    choice = {}
    for i, (w, dates) in enumerate(blocks_):
        if i < MIN_HISTORY_BLOCKS:
            choice[w] = PHASE25
            continue
        hist = R.loc[R.index < dates[0]]
        s = np.sqrt(252) * hist.mean() / hist.std().replace(0, np.nan)
        choice[w] = GRID[int(np.nanargmax(s.to_numpy()))]
    return choice


def choose_formation(m, tests, d: Design, cache) -> dict:
    """B: score each combination by back-testing the block's pairs over their own formation window."""
    spinoffs = m.spinoff_dates()
    wins = list(walk_forward_windows(m.dates, d.formation, STEP))
    choice = {}
    for w, b, dates in cache:
        if b is None:
            choice[w] = PHASE25
            continue
        fs, fe, _, _ = wins[w]
        start = fs + 100                                                       # 100-day warm-up inside formation
        fb = build_block(m, b.pairs, start, fe, {}, hard_end=False)
        # pairs whose formation was truncated by a spinoff only trade after their own start
        valid_from = (fe - fs + 1) - b.pairs["n_obs"].to_numpy() + fs - start
        for j, v in enumerate(valid_from):
            if v > 0:
                fb.tradable[: int(v) + 60, j] = False                          # + max lookback for a clean z
        scores = []
        for p in GRID:
            net = simulate(fb, p)["net"].sum(1)
            scores.append(np.sqrt(252) * net.mean() / net.std() if net.std() > 0 else -np.inf)
        choice[w] = GRID[int(np.argmax(scores))]
    return choice


def main():
    m = load_market()
    d = Design()
    tests = load_tests(d.formation)
    cache = cached_blocks(m, tests, d)

    R, blocks_ = grid_block_returns(m, tests, d, cache)
    R.to_parquet(RESULTS / "phase3_grid_returns.parquet")
    dev, hold = R.index < HOLDOUT_START, R.index >= HOLDOUT_START
    grid = pd.DataFrame({"entry": [p.entry for p in GRID], "exit": [p.exit for p in GRID], "stop": [p.stop for p in GRID],
                         "lookback": [p.lookback for p in GRID],
                         "sharpe_full": [sharpe(R[c]) for c in R], "sharpe_dev": [sharpe(R.loc[dev, c]) for c in R],
                         "sharpe_holdout": [sharpe(R.loc[hold, c]) for c in R]}, index=R.columns)
    grid.to_csv(RESULTS / "phase3_grid.csv", index_label="combo")

    # A and B: walk-forward re-tuned books
    ch_a = choose_trailing(R, blocks_)
    ch_b = choose_formation(m, tests, d, cache)
    books = {
        "Phase 3 walk-forward (trailing in-sample)": run_book(m, tests, d, ch_a, cache=cache, record=True),
        "Phase 3 walk-forward (formation in-sample)": run_book(m, tests, d, ch_b, cache=cache, record=True),
        "Phase 2.5 defaults (fixed)": run_book(m, tests, d, PHASE25, cache=cache, record=True),
    }
    # C: single split
    best_dev = grid["sharpe_dev"].idxmax()
    p_c = GRID[list(R.columns).index(best_dev)]
    books["Single split: dev winner"] = run_book(m, tests, d, p_c, cache=cache, record=True)
    rho = spearmanr(grid["sharpe_dev"], grid["sharpe_holdout"]).statistic
    rank_oos = int(grid["sharpe_holdout"].rank(ascending=False)[best_dev])

    rets = pd.DataFrame({k: v["returns"] for k, v in books.items()})
    rets.to_parquet(RESULTS / "phase3_returns.parquet")
    for k, v in books.items():
        v["trades"].assign(book=k).to_parquet(RESULTS / f"phase3_trades_{k.split(' (')[0].split(':')[0].replace(' ', '_').lower()}"
                                                          f"{'_formation' if 'formation' in k else ''}.parquet", index=False)
    choices = pd.DataFrame([{"window": w, "trade_start": dates[0].date(), "trailing": label(ch_a[w]),
                             "formation": label(ch_b[w])} for w, dates in blocks_])
    choices.to_csv(RESULTS / "phase3_choices.csv", index=False)

    summ = {k: {**perf(r), "sharpe_dev": sharpe(r[r.index < HOLDOUT_START]), "sharpe_holdout": sharpe(r[r.index >= HOLDOUT_START])}
            for k, r in rets.items()}
    summ_df = pd.DataFrame(summ).T
    print(summ_df[["sharpe", "sharpe_dev", "sharpe_holdout", "cagr", "ann_vol", "max_dd"]].round(3).to_string())
    print(f"\nGrid: median full-period Sharpe {grid['sharpe_full'].median():.2f}, "
          f"{(grid['sharpe_full'] > 0).mean():.0%} of combinations positive")
    print(f"Single split: dev winner {best_dev} (dev {grid.loc[best_dev, 'sharpe_dev']:.2f}, holdout "
          f"{grid.loc[best_dev, 'sharpe_holdout']:.2f}, holdout rank {rank_oos}/81); Spearman dev vs holdout {rho:.2f}")
    json.dump({"books": summ, "single_split": {"dev_winner": best_dev, "rank_in_holdout": rank_oos, "spearman": rho},
               "grid_median_sharpe": float(grid["sharpe_full"].median())},
              open(RESULTS / "phase3_summary.json", "w"), indent=2, default=float)


if __name__ == "__main__":
    main()
