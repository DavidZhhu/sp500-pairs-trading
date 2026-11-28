"""
Comparison books with a false-discovery-rate cut (NOT part of the course guide).

The guide trades every pair with p < 0.05. With about 4,500-6,000 pairs tested per quarter, chance
alone puts about 270 of them below 0.05, so most traded pairs are noise. Here the same Phase 2,
2.5 and 3 books are rerun on only the pairs that also survive a Benjamini-Hochberg cut at a 5%
false discovery rate within each quarter. Everything else is unchanged. Quarters where no pair
survives sit in cash.

Outputs: results/fdr_books.csv, results/fdr_returns.parquet, results/fdr_phase3_choices.csv
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from backtest import PHASE2, PHASE25, cached_blocks, load_tests, perf, run_book, sharpe
from common import RESULTS, load_market
from phase3 import fit_in_sample


def stats(out: dict) -> dict:
    r, tr = out["returns"], out["trades"]
    n = np.array(out["pairs_per_block"])
    return {**perf(r), "gross_sharpe": sharpe(out["gross"]), "trades": len(tr),
            "win_rate": float((tr["pnl"] > 0).mean()) if len(tr) else np.nan,
            "avg_hold_days": float(tr["days"].mean()) if len(tr) else np.nan,
            "pairs_per_quarter": float(n.mean()), "quarters_in_cash": int((n == 0).sum()), "quarters": len(n)}


def main():
    m = load_market()
    tests = load_tests()
    books, rets = {}, {}
    for name, p in [("Phase 2 + FDR", replace(PHASE2, fdr=True)), ("Phase 2.5 + FDR", replace(PHASE25, fdr=True))]:
        cache = cached_blocks(m, tests, p.hl_filter, fdr=True)
        out = run_book(m, tests, p, cache=cache, record=True)
        books[name], rets[name] = stats(out), out["returns"]

    cache = cached_blocks(m, tests, hl_filter=True, fdr=True)
    choice, choices = fit_in_sample(m, cache)
    out = run_book(m, tests, choice or replace(PHASE25, fdr=True), cache=cache, record=True)
    books["Phase 3 + FDR"], rets["Phase 3 + FDR"] = stats(out), out["returns"]
    choices.to_csv(RESULTS / "fdr_phase3_choices.csv", index=False)

    bk = pd.DataFrame(books).T
    bk.to_csv(RESULTS / "fdr_books.csv")
    pd.DataFrame(rets).to_parquet(RESULTS / "fdr_returns.parquet")
    print(bk[["sharpe", "gross_sharpe", "cagr", "ann_vol", "max_dd", "trades", "win_rate", "pairs_per_quarter",
              "quarters_in_cash"]].astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
