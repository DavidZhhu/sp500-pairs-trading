# Results summary

**Scope:** Phases 0–3 of the course guide on the point-in-time S&P 500. It uses Yahoo prices, Aug 2016 – Aug 2026. The out-of-sample trading period runs Aug 2017 – Aug 2026, which is 37 quarters, or 9.1 years.

**Where to look:**
- The interactive version is the [S&P 500 Pairs Backtest](https://claude.ai/artifact/X7H4U7amPHq6A8QsADJcNV) page. It is private until you share it.
- [README.md](../README.md) explains how to run the pipeline.

**Regenerate** from the repository root:

```bash
venv/bin/python src/selection.py && venv/bin/python src/phase2.py && venv/bin/python src/phase3.py
venv/bin/python src/validation.py && venv/bin/python src/fdr_comparison.py && venv/bin/python src/summary_data.py
```

## Headline

The target was a Sharpe ratio above 0.35. Built exactly as the guide describes, every phase loses money.

| Book | Sharpe | Before costs | Return a year | Volatility | Worst drawdown |
|---|---|---|---|---|---|
| **Phase 3** (grid setting fitted on each formation year) | **−0.37** | −0.09 | −1.0% | 2.6% | −10.8% |
| Phase 2.5 (guide's rules, costs, borrow fee) | −0.51 | −0.27 | −1.3% | 2.6% | −13.6% |
| Phase 2 (enter ±2, exit at 0, costs) | −0.38 | −0.22 | −1.1% | 2.8% | −11.7% |
| Best grid setting held fixed, picked with hindsight (2.5/0.5/4.5/20) | −0.17 | | | | |
| *Comparison, not in the guide:* Phase 3 + FDR cut | 0.36 | 0.43 | 2.3% | 7.1% | −14.5% |

- **The cause:** most traded pairs are chance. About 300 pairs pass p < 0.05 each quarter, and chance alone would produce about 270, so the books lose even before costs.
- **The FDR comparison:** a false-discovery-rate cut keeps about 5 genuine-looking pairs a quarter, and Phase 3 then reaches 0.36. It isn't statistically significant (1.1 standard errors from zero), and 13 of the 37 quarters sit in cash. See the comparison section below.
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

Yahoo no longer carries most delisted companies, so some survivorship bias remains. This is the case the guide warns about, and yfinance alone can't avoid it.

## Phase 1 · Pair selection

| Item | Value |
|---|---|
| Pair tests, all quarters (same GICS4 group, one-year window) | 199,105 |
| Passing p < 0.05 with a positive hedge ratio | 11,195 (about 300 a quarter) |
| Expected below p = 0.05 by chance alone | 9,956 (about 270 a quarter) |
| Also passing the Phase 2.5 half-life filter (2–45 days) | 11,192 |
| Passing a Benjamini–Hochberg 5% FDR cut (comparison only) | 202 (about 5 a quarter; 13 quarters with none) |

Each test is one Engle–Granger regression on price levels, with the first ticker alphabetically as Y. It uses `statsmodels.coint` with a constant and AIC lag choice.

## Phase 2 and 2.5 · Backtests

**Walk-forward books:** every passing pair is traded for three months, with its hedge ratio from the year before.

| Rules | Sharpe | Before costs | Trades | Winners | Days held | Pairs a quarter | Open pairs (avg) |
|---|---|---|---|---|---|---|---|
| Phase 2: enter at abs(z) 2, exit at 0, 8 bps per round trip | −0.38 | −0.22 | 15,683 | 60% | 24.4 | 303 | 167 |
| Phase 2.5: exit band 0.5, 5-day cooldown, half-life filter, borrow fee | −0.51 | −0.27 | 16,580 | 61% | 19.3 | 302 | 140 |

**Vectorised single-pair backtests:** one pair over the whole sample, with the hedge ratio fixed from its first year.

| Pair | Quarters selected | Hedge ratio | Round trips | Sharpe | Worst drawdown |
|---|---|---|---|---|---|
| CMS/D | 11 | 0.89 | 45 | 0.59 | −11.0% |
| CMS/DUK | 11 | 0.67 | 38 | 0.35 | −8.5% |
| NWS/NWSA | 12 | 1.03 | 36 | 0.30 | −6.5% |
| KO/PEP | 0 | 0.28 | 35 | −0.33 | −25.1% |

Single stable pairs, such as utilities and the two News Corp share classes, do make money. The portfolio of every passing pair doesn't, because most of those pairs are noise.

## Phase 3 · Grid search

The grid is entry {1.5, 2, 2.5} × exit {0, 0.25, 0.5} × stop-loss {3.5, 4, 4.5} × lookback {20, 40, 60} days, giving 81 settings. The p-value limit and the costs are never tuned.

- **In-sample fitting is badly misleading:** the setting picked on each formation year scores a Sharpe of 10.3 there on average, then loses out of sample (−0.37). The formation year is the one in which the pairs were found to be cointegrated, so it flatters every setting.
- **The most-picked settings** are entry 1.5, exit 0 and a 60-day lookback (14 of 37 quarters with a stop of 3.5 or 4.5). These trade the most.
- **Held fixed, all 81 settings lose money.** The median Sharpe is −0.41 and the best is −0.17.
- **Phase 3 by calendar year:**
  - only 2020 (0.08) and 2022 (1.44) are positive;
  - the worst years are 2023 (−2.16) and 2019 (−1.68);
  - the worst quarters are Aug–Nov 2023 (−2.6%) and Feb–May 2019 (−2.4%).

## Comparison · False-discovery-rate cut (not in the guide)

`src/fdr_comparison.py` reruns the same books, keeping only pairs that also pass a Benjamini–Hochberg cut at a 5% false discovery rate within each quarter. Nothing else changes.

| Book | Strict guide | + FDR cut | Before costs (FDR) | Worst drawdown (FDR) | Trades (FDR) |
|---|---|---|---|---|---|
| Phase 3 | −0.37 | **0.36** | 0.43 | −14.5% | 403 |
| Phase 2.5 | −0.51 | 0.16 | 0.22 | −17.1% | 295 |
| Phase 2 | −0.38 | 0.20 | 0.25 | −20.4% | 280 |

Phase 3 + FDR Sharpe by year:

| 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|
| −0.04 | 0.82 | −1.01 | 0.01 | −1.69 | 0.52 | 0.45 | 0.96 | 1.20 | 1.25 |

- **What it shows:** with only the strongest pairs, every phase turns positive before and after costs.
- **How far to trust it:**
  - Only about 5 pairs a quarter are traded, and 13 of the 37 quarters have none.
  - 0.36 over nine years is 1.1 standard errors from zero.
  - Most of the gain is in 2024–26.
  - It is also the best of several designs run on this same period.

## Validation checklist (the guide's three checks)

| Check | Result | Verdict |
|---|---|---|
| Look-ahead: rolling z-score uses only past data (`.shift(1)`) | Changing tomorrow's spread leaves today's z unchanged | Pass |
| Look-ahead: no same-day return | A trade opened at the close of day t earns nothing on day t | Pass |
| Hedge-ratio stability between quarters | 22% of pairs are selected again next quarter; their hedge ratio moves 12% (median), and 28% move more than 25% | Caution |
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
| Phase 1 · Pair selection | Pairs passing each quarter against chance; histogram of p-values below 0.1 |
| Phase 2 and 2.5 | Book comparison table; single-pair backtests |
| Phase 3 · Grid search | All 81 settings held fixed, sorted, coloured by lookback |
| Comparison · FDR cut | FDR books table and their equity curves |
| Validation checklist | The guide's three checks |

### Static figures

| File | What it shows |
|---|---|
| [results/plots/phase2_walkforward_equity.png](../results/plots/phase2_walkforward_equity.png) | Walk-forward equity, Phase 2 vs Phase 2.5 |
| [results/plots/phase2_single_CMS_D.png](../results/plots/phase2_single_CMS_D.png) | CMS/D: spread, z-score with trades, rolling hedge ratio, equity |
| [results/plots/phase2_single_CMS_DUK.png](../results/plots/phase2_single_CMS_DUK.png) | CMS/DUK, same panels |
| [results/plots/phase2_single_NWS_NWSA.png](../results/plots/phase2_single_NWS_NWSA.png) | NWS/NWSA, same panels |
| [results/plots/phase2_single_KO_PEP.png](../results/plots/phase2_single_KO_PEP.png) | KO/PEP, same panels |
| `data/checks/coverage_heatmap.png` | Ticker × month price coverage (Phase 0). Not in git, because `data/` is ignored |
| `data/checks/anomaly_plots.png` | The largest flagged price anomalies (Phase 0). Not in git |

### Data tables behind the page (`results/summary/`)

| File | Contents |
|---|---|
| `headline.csv` | The headline figures |
| `books.csv`, `equity.csv`, `blocks.csv`, `yearly.csv` | Book statistics, weekly equity, per-quarter and per-year Phase 3 returns |
| `universe.csv`, `phase0.csv` | Monthly membership and price coverage; Phase 0 counts |
| `selection.csv`, `pvalues.csv` | Phase 1 counts per quarter; p-value histogram |
| `phase2.csv`, `single_pairs.csv` | Phase 2 / 2.5 books; single-pair backtests |
| `grid.csv` | The 81 settings held fixed, and how often Phase 3 picked each |
| `fdr.csv`, `fdr_equity.csv` | The FDR comparison books and their weekly equity |
| `checks.csv` | The validation checklist |
| `index.html` | Source of the visual summary page |
