"""
Comparison books without the false-discovery-rate cut: the course guide's plain p < 0.05 rule.

The main pipeline trades pairs with p < 0.05, beta > 0 that also survive a Benjamini-Hochberg cut
at a 5% false discovery rate. Here the same Phase 2, 2.5 and 3 books are rerun on every pair with
p < 0.05 and beta > 0 (about 300 a quarter, most of them chance). Everything else is unchanged.

Outputs: results/nofdr_books.csv, results/nofdr_returns.parquet, results/nofdr_phase3_choices.csv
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
    for name, p in [("Phase 2 without FDR", replace(PHASE2, fdr=False)), ("Phase 2.5 without FDR", replace(PHASE25, fdr=False))]:
        cache = cached_blocks(m, tests, p.hl_filter, fdr=False)
        out = run_book(m, tests, p, cache=cache, record=True)
        books[name], rets[name] = stats(out), out["returns"]

    cache = cached_blocks(m, tests, hl_filter=True, fdr=False)
    choice, choices = fit_in_sample(m, cache)
    out = run_book(m, tests, choice, cache=cache, record=True)
    books["Phase 3 without FDR"], rets["Phase 3 without FDR"] = stats(out), out["returns"]
    choices.to_csv(RESULTS / "nofdr_phase3_choices.csv", index=False)

    bk = pd.DataFrame(books).T
    bk.to_csv(RESULTS / "nofdr_books.csv")
    pd.DataFrame(rets).to_parquet(RESULTS / "nofdr_returns.parquet")
    print(bk[["sharpe", "gross_sharpe", "cagr", "ann_vol", "max_dd", "trades", "win_rate", "pairs_per_quarter",
              "quarters_in_cash"]].astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
