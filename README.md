# Pairs Trading on the Point-in-Time S&P 500 (Aug 2016 – Aug 2026)

Phases 0–3 of the course guide ([docs/Pairs_Trading.pdf](docs/Pairs_Trading.pdf)), plus its validation checklist.

**Visual summary:** [S&P 500 Pairs Backtest](https://claude.ai/artifact/X7H4U7amPHq6A8QsADJcNV) (private until you share it).

## Bottom line

The target was a Sharpe ratio above **0.35**. Traded strictly out of sample, the strategy reaches **0.18** (Aug 2018 – Aug 2026), so the target is **not met**.

| Book | Sharpe | Dev 2018–23 | Holdout 2023–26 |
|---|---|---|---|
| **Phase 3 walk-forward** (primary; parameters re-chosen each quarter from earlier quarters only) | **0.18** | 0.28 | −0.10 |
| Phase 2.5 fixed rules | 0.03 | 0.26 | −0.46 |
| Phase 2 + costs | 0.07 | 0.13 | −0.08 |
| Phase 2 raw, no costs | 0.27 | 0.32 | 0.15 |
| Best grid setting, picked with hindsight (not achievable) | 0.44 | 0.55 | 0.19 |

- **Design and holdout:** the design was chosen on Aug 2018 – Oct 2023 and frozen ([docs/PROTOCOL.md](docs/PROTOCOL.md)). The Nov 2023 – Aug 2026 holdout was run once, afterwards.
  - The strategy earns money in 7 of 9 calendar years.
  - The holdout is lost almost entirely in two quarters, Nov 2025 – May 2026, which returned −1.1% and −2.4%. AI-driven moves then split stocks inside the same industry (STX +66% vs TEL −7%, WDAY −27%, INTU −20% in a day), and trades bled until each quarter ended.
- **Statistical strength:** the deflated Sharpe ratio is 11%, i.e. the chance the edge beats what luck gives across the 81 grid trials. The 0.18 is not statistically distinguishable from zero.
- **Earlier project:** this improves on its walk-forward Sharpe (−0.21). Three changes contributed:
  - a 2-year formation window instead of 1 year;
  - the 40 lowest-p-value pairs instead of a strict FDR cut, which left many quarters empty;
  - each stock used in at most one pair.
- **Why no higher number is reported:** values above 0.35 exist only with hindsight. The 0.44 setting and the single-split "dev winner" (0.40 over the whole period) were chosen on data they are then scored on.

## Layout

```
src/            pipeline (Phases 0-3), validation, summary tables
data/           point-in-time universe, prices, corporate events, GICS (not for redistribution)
results/        Phase 1 tests, books, grid, validation, summary/ (dashboard tables + page source), plots/
docs/           course guide, PROTOCOL.md (frozen design, what was tried)
```

## How to run

```bash
python3 -m venv venv && venv/bin/pip install -r requirements.txt
```

Run every step from the repository root. `data/` is pre-filled (copied from the earlier project's download), so Phase 0 runs from the cache. Delisted names need a Tiingo key to re-download.

| Step | Command | Phase | Time |
|---|---|---|---|
| 1 | `venv/bin/python src/data_pipeline.py` | 0: point-in-time universe, Yahoo prices, Tiingo for delisted names | cached |
| 2 | `venv/bin/python src/data_checks.py` | 0: split check, anomaly flags, coverage heatmap | 10 s |
| 3 | `venv/bin/python src/corporate_events.py` | 0: delistings, spinoffs, reviewed anomalies | 2 s |
| 4 | `venv/bin/python src/gics.py` then `venv/bin/python src/gics_mapping.py` | 0: current GICS table, then point-in-time GICS industry groups | cached |
| 5 | `venv/bin/python src/selection.py` | 1: Engle–Granger within industry groups, every quarter | ~12 min |
| 6 | `venv/bin/python src/phase2.py` | 2 / 2.5: single-pair vectorised tests, walk-forward books | 30 s |
| 7 | `venv/bin/python src/phase3.py` | 3: 81-setting grid, walk-forward re-tuning, single split | 2 min |
| 8 | `venv/bin/python src/validation.py` | checklist | 2 min |
| 9 | `venv/bin/python src/summary_data.py` | tables behind the visual summary | 20 s |

## Design

| Piece | Choice |
|---|---|
| Universe | S&P 500 member on the last formation day, point in time (fja05680/sp500 change log). 694 companies, 99.1% of member-months priced. |
| Corporate actions | 79 delistings liquidated at the last real trade; 64 spinoffs close the pair the day before and restart formation after; 32 anomalies reviewed. All 2026 events were checked by web search. |
| Buckets | GICS 4-digit industry group in force on the last formation day (point in time) |
| Formation | 504 trading days, re-run every 63 days (33 quarterly blocks, Aug 2018 – Aug 2026) |
| Test | Engle–Granger on log prices (`statsmodels.coint`, constant, AIC lags). Both orderings are tested, the more negative ADF statistic is kept, and its p-value is doubled. |
| Fixed filters | p < 0.05, beta > 0, OU half-life 2–45 days (never tuned) |
| Portfolio | Top 40 pairs by p-value, each stock in at most one pair, 1/40 of capital each |
| Signal | Rolling z-score of the spread, with mean and std shifted one day. A decision at close t earns returns from t+1. Share counts are fixed while a trade is open. |
| Phase 2.5 rules | Exit band 0.5, 5-day cooldown, stop at abs(z) 4. Forced exits at block end, before spinoffs, at delisting, and on leaving the index. |
| Costs | 8 bps per round trip on gross notional + 50 bps a year on the short leg |
| Phase 3 | Grid of entry {1.5, 2, 2.5} × exit {0, 0.25, 0.5} × stop {3.5, 4, 4.5} × lookback {20, 40, 60}. Primary rule: before each block, use the setting with the best Sharpe over all earlier blocks. |

## Results by phase

- **Phase 0:**
  - Coverage heatmap and anomaly plots: `data/checks/`.
  - Split check: 164 vendor split records, 123 real splits and 41 spinoff-style factors.
- **Phase 1:**
  - 200,030 pair-quarter tests; 12,390 pass p < 0.05, against 10,002 expected by chance.
  - At p < 0.001: 639 against 200.
  - The strongest pairs carry real signal, but chance still supplies many of the 40 traded each quarter.
- **Phase 2:** the guide's Phase 2.5 rules beat raw Phase 2 + costs on the development period (0.26 vs 0.13), but collapse in the holdout.
- **Phase 3:**
  - Settings rank consistently: Spearman 0.60 between dev and holdout Sharpe across the 81 settings, with 40-day lookbacks best in both.
  - Re-tuning on the formation window itself does worse (0.08), because those pairs were picked for mean-reverting in exactly that window.

## Validation checklist

| Check | Result |
|---|---|
| `.shift(1)` unit test | Passed: changing tomorrow's spread never changes today's z |
| One extra day of execution delay | 0.18 → 0.07 |
| Deciding on tomorrow's z (look-ahead) | 0.18 → −4.97. A contrarian rule with look-ahead enters just before each divergence. |
| Synthetic mean-reverting spreads / random walks | Sharpe 9.7 / −0.81 |
| Hedge-ratio stability | 17% of pairs re-selected next quarter; median beta change 6% |
| `coint()` AIC vs BIC lags | Same decision on 98% of 1,500 tests (default maxlag 18) |
| Multiple testing | The 40th traded pair's p-value is about 0.013; chance alone gives ~80 pairs that low per quarter |
| Probabilistic / deflated Sharpe | 69% chance the true Sharpe > 0; 11% after deflating for 81 trials |

## Limitations

- 21 point-in-time tickers have no free price history (e.g. WestRock, SunTrust, Anadarko, Monsanto): 0.9% of member-months.
- Positions are closed at the last traded close before a delisting. That is realistic for announced acquisitions and optimistic for sudden failures.
- Point-in-time GICS comes from Wikipedia's edit history, which lags official changes by weeks.
- Fills are at the close, with no market-impact model beyond the flat 8 bps.
- The holdout has now been seen. Any further change has to be judged on new data (e.g. pre-2016 or after Aug 2026), not on this period.
