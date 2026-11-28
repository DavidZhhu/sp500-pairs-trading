# Results summary

**Scope:** Phases 0–3 of the course guide on the point-in-time S&P 500, Aug 2016 – Aug 2026, using Yahoo prices.
- **Added step:** a false-discovery-rate (FDR) cut on the cointegration tests, which the guide doesn't have.
- **Trading period:** Aug 2017 – Aug 2026 out of sample (37 quarters, 9.1 years).

**Where to look:**
- The interactive version is the [S&P 500 Pairs Backtest](https://claude.ai/artifact/X7H4U7amPHq6A8QsADJcNV) page. It is private until you share it.
- [README.md](../README.md) explains how to run the pipeline.

**Regenerate** from the repository root:

```bash
venv/bin/python src/selection.py && venv/bin/python src/phase2.py && venv/bin/python src/phase3.py
venv/bin/python src/validation.py && venv/bin/python src/nofdr_comparison.py && venv/bin/python src/summary_data.py
```

## Headline

| Book | Sharpe | Before costs | Return a year | Volatility | Worst drawdown |
|---|---|---|---|---|---|
| **Phase 3** (grid setting fitted on each formation year) | **0.36** | 0.43 | 2.3% | 7.1% | −14.5% |
| Phase 2.5 (guide's rules, costs, borrow fee) | 0.16 | 0.22 | 0.8% | 6.5% | −17.1% |
| Phase 2 (enter ±2, exit at 0, costs) | 0.20 | 0.25 | 1.1% | 6.8% | −20.4% |
| Best grid setting held fixed, picked with hindsight (1.5/0.25/4.5/20) | 0.43 | | | | |
| *Comparison:* Phase 3 without the FDR cut | −0.37 | −0.09 | −1.0% | 2.6% | −10.8% |

- **The target:** Phase 3 clears 0.35, just.
- **How far to trust it:**
  - It trades about 5 pairs a quarter, and 13 of the 37 quarters hold none.
  - 0.36 over nine years is 1.1 standard errors from zero.
  - The FDR cut was added after the plain p < 0.05 results were seen.
- **Why the cut matters:** without it the guide's rule trades about 300 pairs a quarter, of which chance alone supplies about 270, and every book loses money.
- **Returns are unlevered:** each pair gets an equal share of capital. Leverage would scale return and risk together and leave the Sharpe ratio unchanged.

## Phase 0 · Data

| Item | Value |
|---|---|
| Companies in the S&P 500 at some point, 2016–26 | 694 |
| Of those, with no Yahoo price history | 105, mostly acquired since 2016, e.g. Hess, Discover, Juniper Networks, Walgreens |
| Member-months with a Yahoo price | 91.8% |
| Split records checked against the price series | 161 |
| Spinoffs that close a pair and restart its hedge ratio | 63 |
| Price anomalies (> 40% jumps, volume gaps) reviewed, no action needed | 24 |
| GICS4 industry groups used as pair buckets (one code per ticker) | 25 |

Yahoo no longer carries most delisted companies, so some survivorship bias remains.

## Phase 1 · Pair selection

| Item | Value |
|---|---|
| Pair tests, all quarters (same GICS4 group, one-year window) | 199,105 |
| Passing p < 0.05 with a positive hedge ratio | 11,195 (about 300 a quarter) |
| Expected below p = 0.05 by chance alone | 9,956 (about 270 a quarter) |
| Surviving the Benjamini–Hochberg 5% FDR cut (traded) | 202 (about 5 a quarter; 13 quarters with none) |

Each test is one Engle–Granger regression on price levels, with the first ticker alphabetically as Y. It uses `statsmodels.coint` with a constant and AIC lag choice. The FDR cut is applied within each quarter, over every pair tested.

## Phase 2 and 2.5 · Backtests

**Walk-forward books:** pairs that survive the FDR cut are traded for three months, with their hedge ratio from the year before.

| Rules | Sharpe | Before costs | Trades | Winners | Days held | Pairs a quarter | Quarters in cash |
|---|---|---|---|---|---|---|---|
| Phase 2: enter at abs(z) 2, exit at 0, 8 bps per round trip | 0.20 | 0.25 | 280 | 58% | 24.6 | 5.5 | 13 |
| Phase 2.5: exit band 0.5, 5-day cooldown, half-life filter, borrow fee | 0.16 | 0.22 | 295 | 59% | 18.8 | 5.4 | 13 |

**Vectorised single-pair backtests:** one pair over the whole sample, with the hedge ratio fixed from its first year. The table shows the most often selected FDR pairs, plus KO/PEP.

| Pair | Quarters selected | Hedge ratio | Round trips | Sharpe | Worst drawdown |
|---|---|---|---|---|---|
| NWS/NWSA | 2 | 1.03 | 36 | 0.30 | −6.5% |
| IR/PWR | 2 | 1.12 | 30 | −0.23 | −65.3% |
| A/INCY | 2 | 0.19 | 26 | −0.36 | −63.6% |
| KO/PEP | 0 | 0.28 | 35 | −0.33 | −25.1% |

Few FDR pairs come back quarter after quarter, and holding one hedge ratio for nine years fails for most of them. The two News Corp share classes are the exception.

## Phase 3 · Grid search

The grid is entry {1.5, 2, 2.5} × exit {0, 0.25, 0.5} × stop-loss {3.5, 4, 4.5} × lookback {20, 40, 60} days, giving 81 settings. The p-value limit and the costs are never tuned.

- **In sample vs out of sample:** the setting picked on each formation year scores a Sharpe of 4.4 there on average, then 0.36 out of sample. In-sample scores are flattering because the formation year is the one in which the pairs were found to be cointegrated.
- **The most-picked settings** use entry 1.5 and exit 0, with lookbacks of 40 or 60 days.
- **Held fixed,** 79 of the 81 settings are positive. The median Sharpe is 0.20 and the best is 0.43 (1.5/0.25/4.5/20), which only hindsight could pick.
- **Phase 3 by calendar year:**

| 2017* | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* |
|---|---|---|---|---|---|---|---|---|---|
| −0.04 | 0.82 | −1.01 | 0.01 | −1.69 | 0.52 | 0.45 | 0.96 | 1.20 | 1.25 |

\*2017 starts in August and 2026 ends in August. The best quarters were Oct 2018 – Jan 2019 (+13.2%) and May – Aug 2023 (+10.8%); the worst were Nov 2021 – Jan 2022 (−4.1%) and Aug – Oct 2018 (−3.4%).

## Comparison · Without the FDR cut (the guide's plain p < 0.05)

`src/nofdr_comparison.py` reruns the same books on every pair with p < 0.05 and beta > 0, about 300 a quarter.

| Book | With the FDR cut | Without | Before costs (without) | Worst drawdown (without) | Trades (without) |
|---|---|---|---|---|---|
| Phase 3 | 0.36 | **−0.37** | −0.09 | −10.8% | 19,569 |
| Phase 2.5 | 0.16 | −0.51 | −0.27 | −13.6% | 16,580 |
| Phase 2 | 0.20 | −0.38 | −0.22 | −11.7% | 15,683 |

Every book loses money without the cut, even before costs: the chance pairs don't mean-revert.

## Validation checklist (the guide's three checks)

| Check | Result | Verdict |
|---|---|---|
| Look-ahead: rolling z-score uses only past data (`.shift(1)`) | Changing tomorrow's spread leaves today's z unchanged | Pass |
| Look-ahead: no same-day return | A trade opened at the close of day t earns nothing on day t | Pass |
| Hedge-ratio stability between quarters | Only 2% of FDR pairs are selected again next quarter; their hedge ratio moves 11% (median), and 40% move more than 25% | Caution |
| `coint()` defaults: AIC vs BIC | Same decision on 97% of 1,500 tests; both pick lag 0 (median); default maximum lag 16 on 252 days | Pass |

## Index of figures and tables

### Visual summary page

| Section | What it shows |
|---|---|
| Headline tiles | Phase 3, 2.5 and 2 Sharpe ratios, Phase 3 return and risk, pairs a quarter, best setting in hindsight |
| Cumulative return of each phase | Weekly equity of the Phase 2, 2.5 and 3 books |
| Phase 3 return in each three-month block | Per-quarter return, with the setting traded and its in-sample score on hover |
| Phase 3 Sharpe ratio by calendar year | Yearly Sharpe against the 0.35 target |
| All books | Sharpe, return, volatility and drawdown of each book |
| Phase 0 · Data | Coverage counts, and members vs members with Yahoo prices each month |
| Phase 1 · Pair selection | Pairs passing p < 0.05 each quarter against chance; histogram of p-values below 0.1 |
| Phase 2 and 2.5 | Book comparison table; single-pair backtests |
| Phase 3 · Grid search | All 81 settings held fixed, sorted, coloured by lookback |
| Comparison · Without the FDR cut | The same books on every p < 0.05 pair, with their equity curves |
| Validation checklist | The guide's three checks |

### Static figures

| File | What it shows |
|---|---|
| [results/plots/phase2_walkforward_equity.png](../results/plots/phase2_walkforward_equity.png) | Walk-forward equity, Phase 2 vs Phase 2.5 |
| [results/plots/phase2_single_NWS_NWSA.png](../results/plots/phase2_single_NWS_NWSA.png) | NWS/NWSA: spread, z-score with trades, rolling hedge ratio, equity |
| [results/plots/phase2_single_IR_PWR.png](../results/plots/phase2_single_IR_PWR.png) | IR/PWR, same panels |
| [results/plots/phase2_single_A_INCY.png](../results/plots/phase2_single_A_INCY.png) | A/INCY, same panels |
| [results/plots/phase2_single_KO_PEP.png](../results/plots/phase2_single_KO_PEP.png) | KO/PEP, same panels |
| `data/checks/coverage_heatmap.png` | Ticker × month price coverage (Phase 0). Not in git, because `data/` is ignored |
| `data/checks/anomaly_plots.png` | The largest flagged price anomalies (Phase 0). Not in git |

### Data tables behind the page (`results/summary/`)

| File | Contents |
|---|---|
| `headline.csv` | The headline figures |
| `books.csv`, `equity.csv`, `blocks.csv`, `yearly.csv` | Book statistics, weekly equity, per-quarter and per-year Phase 3 returns |
| `universe.csv`, `phase0.csv` | Monthly membership and price coverage; Phase 0 counts |
| `selection.csv`, `pvalues.csv` | Phase 1 counts per quarter (incl. FDR survivors); p-value histogram |
| `phase2.csv`, `single_pairs.csv` | Phase 2 / 2.5 books; single-pair backtests |
| `grid.csv` | The 81 settings held fixed, and how often Phase 3 picked each |
| `nofdr.csv`, `nofdr_equity.csv` | The comparison books without the FDR cut, and their weekly equity |
| `checks.csv` | The validation checklist |
| `index.html` | Source of the visual summary page |
