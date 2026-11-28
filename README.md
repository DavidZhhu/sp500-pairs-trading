# Pairs Trading on the Point-in-Time S&P 500 (Aug 2016 – Aug 2026)

Phases 0–3 of the course guide ([docs/Pairs_Trading.pdf](docs/Pairs_Trading.pdf)) and its validation checklist, built as the guide describes. The guide's own numbers are used throughout:
- Yahoo prices;
- one-year formation and three-month trading windows;
- Engle–Granger with p < 0.05;
- a half-life filter of 2–45 days;
- entry ±2, exit ±0.5 and a 5-day cooldown;
- 8 bps per round trip;
- the 81-setting Phase 3 grid.

**Visual summary:** [S&P 500 Pairs Backtest](https://claude.ai/artifact/X7H4U7amPHq6A8QsADJcNV) (private until you share it).
**Results summary:** [docs/SUMMARY.md](docs/SUMMARY.md) has the numbers for every phase and an index of figures and tables.

## Bottom line

Out of sample (Aug 2017 – Aug 2026), every phase loses money. The 0.35 Sharpe target is not met.

| Book | Sharpe | Before costs | Return a year | Worst drawdown |
|---|---|---|---|---|
| **Phase 3** (grid setting fitted on each formation year) | **−0.37** | | −1.0% | −10.8% |
| Phase 2.5 (guide's rules, costs, borrow fee) | −0.51 | −0.27 | −1.3% | −13.6% |
| Phase 2 (enter ±2, exit 0, costs) | −0.38 | −0.22 | −1.1% | −11.7% |
| Best grid setting held fixed, picked with hindsight | −0.17 | | | |

Why it loses:
- **Most traded pairs are chance.** About 300 pairs pass p < 0.05 each quarter, and chance alone would produce about 270. Those false pairs don't mean-revert, so the book loses even before costs.
- **In-sample fitting misleads.** The setting Phase 3 picks scores a Sharpe of about 10 on its own formation year, because that year is the one in which the pairs were found to be cointegrated. The setting then loses money in the next quarter.
- **Grid search can't rescue it.** All 81 grid settings lose money when held fixed.

## What the build adds where the guide is silent

| Choice | Value |
|---|---|
| Hedge-ratio sign | Pairs need beta > 0 (both legs hedge each other) |
| Regression direction | One Engle–Granger regression per pair, first ticker alphabetically as Y |
| z-score lookback for Phase 2 / 2.5 | 60 days (the guide only gives the Phase 3 grid) |
| Borrow fee | 50 bps a year on the short leg |
| Capital | Equal share for every pair in a quarter; share counts held fixed during a trade |
| End of a trading block | Open positions are closed; hedge ratios are re-estimated next quarter |
| After a spinoff | At least 75% of the formation year must remain to re-estimate the hedge ratio |
| Prices | Yahoo split- and dividend-adjusted close |

## Comparison: a false-discovery-rate cut (not in the guide)

`src/fdr_comparison.py` reruns the same three books, keeping only pairs that also pass a Benjamini–Hochberg cut at a 5% false discovery rate within each quarter. Nothing else changes.

| Book | Strict guide | + FDR cut | Before costs (FDR) | Worst drawdown (FDR) |
|---|---|---|---|---|
| Phase 3 | −0.37 | **0.36** | 0.43 | −14.5% |
| Phase 2.5 | −0.51 | 0.16 | 0.22 | −17.1% |
| Phase 2 | −0.38 | 0.20 | 0.25 | −20.4% |

- **Why it helps:** removing the chance pairs turns every book positive. Phase 3 + FDR clears the 0.35 target, just.
- **How far to trust it:**
  - It trades about 5 pairs a quarter, and 13 of the 37 quarters hold none, so a handful of trades drive the result.
  - A Sharpe of 0.36 over nine years is 1.1 standard errors from zero, so it isn't statistically significant.
  - Most of the gain comes from 2024–26 (Sharpe about 1 to 1.25 a year), with 2019 and 2021 negative.

## Data: Yahoo only

Yahoo no longer carries most companies that left the market. 105 of the 694 companies in the index between 2016 and 2026 have no Yahoo history, mostly acquisitions such as Hess, Discover, Juniper Networks and Walgreens. Prices exist for 91.8% of member-months.

- **Survivorship bias:** delisted companies are absent, so the test leans towards survivors, which the guide warns about. With yfinance alone this can't be fully avoided.
- **Excluded data:** the 86 Tiingo series from the earlier download sit unused in `data/_excluded_tiingo/`.

## Layout

```
src/            pipeline (Phases 0-3), validation, summary tables
data/           point-in-time universe, Yahoo prices, corporate events, GICS (not in git)
results/        Phase 1 tests, books, grid, validation, summary/ (dashboard tables + page source), plots/
docs/           course guide, SUMMARY.md (results and figure index)
```

## How to run

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
```

Run every step from the repository root. `data/` is pre-filled, so Phase 0 runs from the cache.

| Step | Command | Phase | Time |
|---|---|---|---|
| 1 | `venv/bin/python src/data_pipeline.py` | 0: point-in-time universe and Yahoo prices | cached |
| 2 | `venv/bin/python src/data_checks.py` | 0: split check, anomaly flags, coverage heatmap | 10 s |
| 3 | `venv/bin/python src/corporate_events.py` | 0: spinoffs and reviewed anomalies | 2 s |
| 4 | `venv/bin/python src/gics.py` | 0: one GICS2 / GICS4 code per ticker | cached |
| 5 | `venv/bin/python src/selection.py` | 1: Engle–Granger within GICS4 groups, every quarter | ~4 min |
| 6 | `venv/bin/python src/phase2.py` | 2 / 2.5: single-pair vectorised tests, walk-forward books | 1 min |
| 7 | `venv/bin/python src/phase3.py` | 3: 81-setting grid fitted on each formation year | 3 min |
| 8 | `venv/bin/python src/validation.py` | the guide's validation checklist | 1 min |
| 9 | `venv/bin/python src/fdr_comparison.py` | comparison only: the same books with an FDR cut | 30 s |
| 10 | `venv/bin/python src/summary_data.py` | tables behind the visual summary | 20 s |

## Results by phase

- **Phase 0:**
  - 589 of 694 companies have Yahoo prices.
  - 161 split records were checked, 63 spinoffs close pairs, and 24 flagged anomalies were reviewed (`data/checks/` has the coverage heatmap and anomaly plots).
  - Pairs are bucketed into 25 GICS4 industry groups.
- **Phase 1:**
  - 199,105 pair-quarter tests; 11,195 pass p < 0.05 with beta > 0, about 300 a quarter.
  - Chance alone would put about 270 a quarter below p = 0.05.
- **Phase 2:**
  - A few single pairs work on their own, with the hedge ratio fixed from their first year: CMS/D 0.59, CMS/DUK 0.35, NWS/NWSA 0.30.
  - KO/PEP loses (−0.33).
  - The walk-forward books lose because most of the 300 pairs a quarter are noise.
- **Phase 3:**
  - The setting chosen most often is entry 1.5, exit 0 and a 60-day lookback, the one that trades most.
  - It looks best in sample and fails out of sample.

## Validation checklist (the guide's three checks)

| Check | Result |
|---|---|
| Look-ahead: z-score uses only past data (`.shift(1)`) | Passed: changing tomorrow's spread leaves today's z unchanged |
| Look-ahead: no same-day return | Passed: a trade opened at the close of day t earns nothing on day t |
| Hedge-ratio stability | 22% of pairs are selected again next quarter; their hedge ratio moves 12% (median), and 28% move more than 25%. Rolling hedge-ratio plots: `results/plots/` |
| `coint()` defaults | AIC and BIC lag choice agree on 97% of 1,500 tests; both pick lag 0 (median); default maximum lag 16 on 252 days |

## Limitations

- Yahoo-only data leaves out 105 companies, mostly acquired ones.
- Fills are at the close, with no market-impact model beyond the flat 8 bps.
