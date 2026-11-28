# Research protocol (frozen 2026-11-28, before the holdout was run)

This is the design as it was fixed before any holdout result had been computed. The holdout
blocks were never simulated while choosing it.

## Periods

| Period | Dates | Blocks | Use |
|---|---|---|---|
| Development | 2018-08-01 – 2023-11-01 | 21 three-month blocks | All design choices |
| Holdout | 2023-11-02 – 2026-08-31 | 12 blocks | Run once, after this file was written |

Every block is out of sample relative to its own formation window. "Development" only means the
design choices below were compared on it.

## Frozen design

| Piece | Choice |
|---|---|
| Universe | Point-in-time S&P 500 (member on the last formation day), Yahoo + Tiingo prices, corporate-action exits |
| Buckets | GICS 4-digit industry group, point in time |
| Formation | 504 trading days (2 years), re-selected every 63 days |
| Test | Engle–Granger on log prices (`statsmodels.coint`, constant, AIC lags), better of two orderings, p-value doubled |
| Fixed filters | p < 0.05, beta > 0, OU half-life 2–45 days |
| Portfolio | Top 40 pairs by p-value, each stock in at most one pair, 1/40 of capital per pair |
| Phase 2.5 rules | Exit deadband 0.5, 5-day cooldown, stop-loss at abs(z) 4, z lookback 60 |
| Costs (never tuned) | 8 bps per round trip on gross notional + 50 bps a year on the short leg |
| Phase 3 grid | Entry {1.5, 2, 2.5} × exit {0, 0.25, 0.5} × stop {3.5, 4, 4.5} × lookback {20, 40, 60} |
| Phase 3 (primary) | Before each block, choose the combination with the best Sharpe over all earlier blocks (at least 4; Phase 2.5 defaults before that) |

## What was tried on the development period

About 20 structural variants were compared, each across all 81 grid combinations. The table gives
the median Sharpe over the 81 combinations.

| Variant | Grid median Sharpe (dev) | Kept? |
|---|---|---|
| 504-day formation, 40 pairs, one pair per stock, p-value rank | 0.11 | **Yes** |
| Same, 10 / 20 / 60 / 80 pairs | 0.06 / −0.04 / 0.09 / −0.03 | No |
| Same, up to 3 pairs per stock (10 / 20 / 40 pairs) | −0.30 / −0.13 / −0.12 | No |
| Same, ranked by half-life instead of p-value | −0.60 to 0.24 | No |
| 252-day formation (40 / 60 / 80 pairs) | −0.07 / 0.09 / 0.04 | No |
| Inverse-volatility pair sizing | 0.00 | No |
| Enter only when z turns back inside the entry band | −0.10 | No |

Diagnostics that ruled out other ideas (development period only):
- **Abnormal-volume ("news") filter:** entries on high-volume days did not lose money, so no filter was added.
- **Time stop:** P&L earned on days 20+ of a trade is roughly flat, so a time stop would not help.
- **Industry cap:** the 40 pairs span about 16 industry groups and the largest holds about 15%, so a cap would change little.

Development-period Sharpe of the frozen design: Phase 2.5 defaults 0.26; Phase 3 walk-forward
0.28 (formation-window re-tuning: 0.16).

Because about 20 variants × 81 combinations were looked at, the full-period Sharpe is reported
together with a deflated Sharpe ratio that accounts for the number of trials.

## After the holdout (added once it had been run)

| Book | Whole period | Dev | Holdout |
|---|---|---|---|
| Phase 3 walk-forward (primary) | 0.18 | 0.28 | −0.10 |
| Phase 3 re-tuned on the formation window | 0.08 | 0.16 | −0.10 |
| Phase 2.5 fixed rules | 0.03 | 0.26 | −0.46 |
| Single split: dev-period winner (2.0/0.5/3.5/40) | 0.40 (partly in sample) | 0.56 | 0.04 |

- **Where the loss came from:** two blocks, Nov 2025 – May 2026, returned −1.1% and −2.4% for the Phase 3 book (about −2% each under the fixed Phase 2.5 rules). AI-driven moves split stocks inside the same industry, for example STX +66% while TEL fell 7%.
- **Why the stop-loss didn't fire:** the rolling z-score follows a steady drift, so the stop at abs(z) 4 rarely triggered.
- **Data check:** the large moves were confirmed as real, not data errors.

Two fixes were tried after the holdout. Both are in-sample by construction and both were rejected:
- **Stop-loss on z frozen at entry:** Phase 3 book −0.11 over the whole period (dev −0.15, holdout −0.02). The median over the 81 settings fell in both periods.
- **Average of all 81 settings:** 0.03; the settings' returns are 0.78 correlated, so averaging adds little.

No other change was made after the holdout.
