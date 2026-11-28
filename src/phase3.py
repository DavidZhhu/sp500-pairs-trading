"""
Phase 3: hyperparameter tuning by grid search, fitted in sample only (course guide).

Grid: entry z {1.5, 2.0, 2.5} x exit z {0, 0.25, 0.5} x stop-loss z {3.5, 4.0, 4.5}
x rolling lookback {20, 40, 60} days = 81 combinations, on top of the Phase 2.5 rules
(half-life filter, 5-day cooldown, costs and borrow fee) and the FDR-cut pairs. Never fitted: the cointegration
p-value limit (0.05) and the transaction costs.

Walk-forward: for each quarter, every combination is back-tested on that quarter's pairs over
their one-year formation window (in sample). The combination with the best Sharpe ratio then
trades the next three months (out of sample). The stitched out-of-sample quarters are the result.

Outputs: results/phase3_grid.csv (each combination's Sharpe if held fixed, and how often it was
         chosen), results/phase3_choices.csv, results/phase3_returns.parquet, results/phase3_summary.json
"""

from __future__ import annotations

import itertools
import json
from dataclasses import replace

import numpy as np
import pandas as pd

from backtest import PHASE25, Params, build_block, cached_blocks, load_tests, perf, run_book, sharpe, simulate
from common import RESULTS, load_market, walk_forward_windows
from selection import FORMATION, STEP

ENTRY = [1.5, 2.0, 2.5]
EXIT = [0.0, 0.25, 0.5]
STOP = [3.5, 4.0, 4.5]
LOOKBACK = [20, 40, 60]
GRID = [replace(PHASE25, entry=e, exit=x, stop=s, lookback=L) for e, x, s, L in itertools.product(ENTRY, EXIT, STOP, LOOKBACK)]
WARM = 80                    # formation days used only to warm up the z-score


def label(p: Params) -> str:
    return f"{p.entry}/{p.exit}/{p.stop}/{p.lookback}"


def fit_in_sample(m, cache) -> tuple[dict, pd.DataFrame]:
    """For each quarter, the combination with the best Sharpe on its own formation year."""
    wins = list(walk_forward_windows(m.dates, FORMATION, STEP))
    choice, scores = {}, []
    for w, b, dates in cache:
        if b is None:
            continue
        fs, fe, _, _ = wins[w]
        fb = build_block(m, b.pairs, fs + WARM, fe, {}, hard_end=False)
        # a pair whose formation was cut short by a spinoff starts `skip` rows late: trade it only
        # once its z-score window holds post-spinoff data alone
        skip = (fe - fs + 1) - b.pairs["n_obs"].to_numpy()
        for j, s in enumerate(skip):
            n = int(s) + max(LOOKBACK) - WARM
            if s > 0 and n > 0:
                fb.tradable[:n, j] = False
        s = []
        for p in GRID:
            net = simulate(fb, p)["net"].mean(1)
            s.append(np.sqrt(252) * net.mean() / net.std() if net.std() > 0 else -np.inf)
        best = int(np.argmax(s))
        choice[w] = GRID[best]
        scores.append({"window": w, "trade_start": dates[0].date(), "chosen": label(GRID[best]),
                       "in_sample_sharpe": float(s[best])})
    return choice, pd.DataFrame(scores)


def main():
    m = load_market()
    tests = load_tests()
    cache = cached_blocks(m, tests, hl_filter=True)

    choice, choices = fit_in_sample(m, cache)
    book = run_book(m, tests, choice, cache=cache, record=True)
    r = book["returns"]

    fixed = {label(p): run_book(m, tests, p, cache=cache)["returns"] for p in GRID}
    counts = choices["chosen"].value_counts()
    grid = pd.DataFrame([{"combo": label(p), "entry": p.entry, "exit": p.exit, "stop": p.stop, "lookback": p.lookback,
                          "sharpe_fixed": sharpe(fixed[label(p)]), "times_chosen": int(counts.get(label(p), 0))}
                         for p in GRID])
    grid.to_csv(RESULTS / "phase3_grid.csv", index=False)
    choices.to_csv(RESULTS / "phase3_choices.csv", index=False)
    pd.DataFrame({"Phase 3": r}).to_parquet(RESULTS / "phase3_returns.parquet")
    book["trades"].to_parquet(RESULTS / "phase3_trades.parquet", index=False)

    best = grid.sort_values("sharpe_fixed", ascending=False).iloc[0]
    summ = {"phase3": {**perf(r), "gross_sharpe": sharpe(book["gross"]), "trades": len(book["trades"])},
            "grid_median_sharpe": float(grid["sharpe_fixed"].median()),
            "grid_share_positive": float((grid["sharpe_fixed"] > 0).mean()),
            "best_fixed_in_hindsight": {"combo": best["combo"], "sharpe": float(best["sharpe_fixed"])},
            "mean_in_sample_sharpe_of_choice": float(choices["in_sample_sharpe"].mean())}
    json.dump(summ, open(RESULTS / "phase3_summary.json", "w"), indent=2, default=float)
    print(f"Phase 3 (fitted on each formation year): Sharpe {summ['phase3']['sharpe']:.3f}, "
          f"CAGR {summ['phase3']['cagr']:.2%}, max DD {summ['phase3']['max_dd']:.1%}")
    print(f"Average in-sample Sharpe of the chosen setting: {summ['mean_in_sample_sharpe_of_choice']:.2f}")
    print(f"Grid held fixed: median Sharpe {summ['grid_median_sharpe']:.3f}, {summ['grid_share_positive']:.0%} positive; "
          f"best in hindsight {best['combo']} {best['sharpe_fixed']:.3f}")
    print("Most chosen:", counts.head(5).to_dict())


if __name__ == "__main__":
    main()
