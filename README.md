# Pairs Trading on the Point-in-Time S&P 500 (Aug 2016 – Aug 2026)

Phases 0–3 of the course guide ([docs/Pairs_Trading.pdf](docs/Pairs_Trading.pdf)) and its validation checklist. The build follows the guide's numbers:
- Yahoo prices;
- one-year formation and three-month trading windows;
- Engle–Granger with p < 0.05;
- a half-life filter of 2–45 days;
- entry ±2, exit ±0.5 and a 5-day cooldown;
- 8 bps per round trip;
- the 81-setting Phase 3 grid.

It adds one step the guide doesn't have: a **false-discovery-rate (FDR) cut** on the cointegration tests.

**Visual summary:** [S&P 500 Pairs Backtest](https://claude.ai/artifact/X7H4U7amPHq6A8QsADJcNV) (private until you share it).
**Results summary:** [docs/SUMMARY.md](docs/SUMMARY.md) has the numbers for every phase and an index of figures and tables.

## Bottom line

Out of sample (Aug 2017 – Aug 2026), the Phase 3 strategy earns a Sharpe ratio of **0.36**, just above the 0.35 target. The edge is not statistically proven.

| Book | Sharpe | Before costs | Return a year | Volatility | Worst drawdown |
|---|---|---|---|---|---|
| **Phase 3** (grid setting fitted on each formation year) | **0.36** | 0.43 | 2.3% | 7.1% | −14.5% |
| Phase 2.5 (guide's rules, costs, borrow fee) | 0.16 | 0.22 | 0.8% | 6.5% | −17.1% |
| Phase 2 (enter ±2, exit at 0, costs) | 0.20 | 0.25 | 1.1% | 6.8% | −20.4% |
| Best grid setting held fixed, picked with hindsight (1.5/0.25/4.5/20) | 0.43 | | | | |
| *Comparison:* Phase 3 without the FDR cut (the guide's plain p < 0.05) | −0.37 | −0.09 | −1.0% | 2.6% | −10.8% |

How far to trust the 0.36:
- **Few pairs:** it trades about 5 pairs a quarter, and 13 of the 37 quarters hold none.
- **Not significant:** 0.36 over nine years is 1.1 standard errors from zero.
- **Uneven over time:** 2024–26 are strong (Sharpe 1.0–1.25 a year), while 2019 and 2021 lost.
- **Chosen after seeing results:** the FDR cut was added after the plain p < 0.05 results were known, so it wasn't chosen blind.

## Why the FDR cut

Each quarter about 5,400 pairs are tested.
- **Without the cut:** p < 0.05 passes about 300, while chance alone would pass about 270. Those chance pairs don't mean-revert, so trading all of them loses money, even before costs.
- **With the cut:** a Benjamini–Hochberg cut at a 5% false discovery rate, applied within each quarter, keeps only the pairs that stand out from that noise. That is about 5 a quarter.

## Choices where the guide is silent

| Choice | Value |
|---|---|
| False discoveries | Benjamini–Hochberg 5% cut on top of p < 0.05 (added; not in the guide) |
| Hedge-ratio sign | Pairs need beta > 0 (the two legs hedge each other) |
| Regression direction | One Engle–Granger regression per pair, first ticker alphabetically as Y |
| z-score lookback for Phase 2 / 2.5 | 60 days (the guide only gives the Phase 3 grid) |
| Borrow fee | 50 bps a year on the short leg |
| Capital | Equal share for every pair in a quarter; share counts held fixed during a trade |
| End of a trading block | Open positions are closed; hedge ratios are re-estimated next quarter |
| After a spinoff | At least 75% of the formation year must remain to re-estimate the hedge ratio |
| Prices | Yahoo split- and dividend-adjusted close |

## Data: Yahoo only

Yahoo no longer carries most companies that left the market. 105 of the 694 companies in the index between 2016 and 2026 have no Yahoo history, mostly acquisitions such as Hess, Discover, Juniper Networks and Walgreens. Prices exist for 91.8% of member-months.

- **Survivorship bias:** delisted companies are absent, so the test leans towards survivors, which the guide warns about. With yfinance alone this can't be fully avoided.
- **Excluded data:** the 86 Tiingo series from the earlier download sit unused in `data/_excluded_tiingo/`.

## Layout

```
src/            pipeline (Phases 0-3), validation, comparison, summary tables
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
| 6 | `venv/bin/python src/phase2.py` | 2 / 2.5: single-pair vectorised tests, walk-forward books | 30 s |
| 7 | `venv/bin/python src/phase3.py` | 3: 81-setting grid fitted on each formation year | 1 min |
| 8 | `venv/bin/python src/validation.py` | the guide's validation checklist | 1 min |
| 9 | `venv/bin/python src/nofdr_comparison.py` | comparison: the same books without the FDR cut | 2 min |
| 10 | `venv/bin/python src/summary_data.py` | tables behind the visual summary | 20 s |

## Results by phase

- **Phase 0:**
  - 589 of 694 companies have Yahoo prices.
  - 161 split records were checked, 63 spinoffs close pairs, and 24 flagged anomalies were reviewed (`data/checks/` has the coverage heatmap and anomaly plots).
  - Pairs are bucketed into 25 GICS4 industry groups.
- **Phase 1:**
  - 199,105 pair-quarter tests; 11,195 pass p < 0.05 with beta > 0, against 9,956 expected by chance.
  - 202 survive the FDR cut: about 5 a quarter, with none in 13 quarters.
- **Phase 2:** both books make money before and after costs on the FDR pairs (Phase 2 0.20, Phase 2.5 0.16), but swing widely with so few pairs.
- **Phase 3:**
  - Settings fitted on the formation year score a Sharpe of 4.4 there on average and 0.36 out of sample.
  - Held fixed, 79 of the 81 settings are positive (median 0.20).

## Validation checklist (the guide's three checks)

| Check | Result |
|---|---|
| Look-ahead: z-score uses only past data (`.shift(1)`) | Passed: changing tomorrow's spread leaves today's z unchanged |
| Look-ahead: no same-day return | Passed: a trade opened at the close of day t earns nothing on day t |
| Hedge-ratio stability | Caution: only 2% of FDR pairs are selected again next quarter; their hedge ratio moves 11% (median), and 40% move more than 25%. Rolling hedge-ratio plots: `results/plots/` |
| `coint()` defaults | AIC and BIC lag choice agree on 97% of 1,500 tests; both pick lag 0 (median); default maximum lag 16 on 252 days |

## Limitations

- Yahoo-only data leaves out 105 companies, mostly acquired ones.
- About 5 pairs a quarter is a thin, concentrated book: single trades move the result.
- Fills are at the close, with no market-impact model beyond the flat 8 bps.
