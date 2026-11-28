"""
Phase 1: pair selection with the Engle-Granger test inside GICS buckets (as in the course guide).

For every walk-forward formation window (one year of trading days, rolled every quarter):

  1. Eligible stocks: S&P 500 member on the last formation day (point in time) with a complete
     price history over the window. After a spinoff inside the window only the post-spinoff part
     is used (the guide: "recalculate a new hedge ratio starting the day after the spinoff"),
     provided at least MIN_OBS_FRAC of the window is left.
  2. Candidate pairs: both stocks in the same GICS4 bucket (one code per ticker, data/gics.csv).
  3. Engle-Granger: OLS of one price series on the other, then an ADF test on the residuals
     (statsmodels.coint: constant, AIC lag choice, MacKinnon p-values). One regression per pair:
     Y is the first ticker alphabetically, X the second.
  4. Statistics kept for the backtest: hedge ratio, intercept and the OU half-life of the spread.

Fixed limits, never tuned: p < 0.05 and a positive hedge ratio (Phase 1; a negative beta would
mean holding both stocks long or both short, not a hedged pair), and a half-life of 2-45 days
(Phase 2.5 filter, applied by the backtest).

Output:
    results/phase1_tests_F{formation}.parquet   one row per window x tested pair
    results/phase1_summary_F{formation}.csv     per-window counts

Usage:
    python src/selection.py
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint

from common import RESULTS, load_market, walk_forward_windows

FORMATION = 252          # one year of daily data per formation window (the guide's example)
STEP = 63                # re-select every quarter (= length of a trading block)
P_MAX = 0.05             # strict, never tuned
HL_MIN, HL_MAX = 2.0, 45.0
MIN_OBS_FRAC = 0.75


# ---------------------------------------------------------------- statistics
def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    X = np.column_stack([np.ones_like(x), x])
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(a), float(b), y - a - b * x


def half_life(spread: np.ndarray) -> float:
    """OU half-life from  ds_t = c + lam * s_{t-1} + u_t :  HL = -ln 2 / lam (inf if lam >= 0)."""
    _, lam, _ = ols(np.diff(spread), spread[:-1])
    return float(-np.log(2) / lam) if lam < 0 else np.inf


def engle_granger(py: np.ndarray, px: np.ndarray) -> dict:
    """Engle-Granger on price levels: regress Y on X, ADF on the residuals."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, _ = coint(py, px, trend="c", autolag="aic")
    a, b, e = ols(py, px)
    return {"adf": float(stat), "pvalue": float(p), "alpha": a, "beta": b,
            "half_life": half_life(e), "spread_std": float(e.std(ddof=1))}


# ---------------------------------------------------------------- selection
def eligible(m, fs: int, fe: int, spinoffs: dict) -> dict[str, int]:
    """ticker -> first usable row (integer position) inside the formation window [fs, fe]."""
    d = m.dates
    lp = m.log_px.iloc[fs : fe + 1]
    mem = m.member.iloc[fe].reindex(lp.columns).fillna(False).to_numpy(bool)
    min_obs = int(MIN_OBS_FRAC * (fe - fs + 1))
    out = {}
    for t in lp.columns[mem]:
        start = fs
        for sd in spinoffs.get(t, []):
            if d[fs] < sd <= d[fe]:
                start = max(start, int(d.searchsorted(sd)))
        if fe - start + 1 < min_obs or lp[t].iloc[start - fs :].isna().any():
            continue
        out[t] = start
    return out


def _test_chunk(pairs, arr, col_ix, starts, fs):
    res = []
    for y, x in pairs:
        s = max(starts[y], starts[x]) - fs
        r = engle_granger(arr[s:, col_ix[y]], arr[s:, col_ix[x]])
        res.append({"y": y, "x": x, "n_obs": arr.shape[0] - s, **r})
    return res


def select_window(m, fs: int, fe: int, spinoffs: dict, n_jobs: int = -1) -> pd.DataFrame:
    starts = eligible(m, fs, fe, spinoffs)
    tick = sorted(starts)
    gics = m.gics_at(m.dates[fe])
    g = gics.reindex(tick)["ig_code"].dropna()
    # within each GICS4 bucket, every pair once: Y = first ticker alphabetically
    pairs = [(a, b) for _, grp in g.groupby(g) for i, a in enumerate(sorted(grp.index)) for b in sorted(grp.index)[i + 1 :]]
    if not pairs:
        return pd.DataFrame()
    arr = np.exp(m.log_px[tick].iloc[fs : fe + 1].to_numpy())        # price levels
    col_ix = {t: i for i, t in enumerate(tick)}
    chunks = [pairs[i : i + 250] for i in range(0, len(pairs), 250)]
    out = Parallel(n_jobs=n_jobs)(delayed(_test_chunk)(c, arr, col_ix, starts, fs) for c in chunks)
    df = pd.DataFrame([r for chunk in out for r in chunk])
    df["bucket"] = g.reindex(df["y"]).to_numpy().astype(int)
    df["sector"] = gics.reindex(df["y"])["sector_code"].to_numpy().astype(int)
    return df


def passes(df: pd.DataFrame, hl_filter: bool = True) -> pd.Series:
    """Phase 1: p < 0.05 and beta > 0. Phase 2.5 adds the OU half-life filter of 2-45 days."""
    ok = (df["pvalue"] < P_MAX) & (df["beta"] > 0)
    if hl_filter:
        ok &= df["half_life"].between(HL_MIN, HL_MAX)
    return ok


def bh_keep(df: pd.DataFrame) -> pd.Series:
    """Benjamini-Hochberg at a 5% false discovery rate over every pair tested in one window.
    Applied by the backtest on top of the guide's p < 0.05 (backtest.choose_pairs)."""
    return pd.Series(multipletests(df["pvalue"], alpha=P_MAX, method="fdr_bh")[0], index=df.index)


def summarize(tests: pd.DataFrame) -> pd.DataFrame:
    """Per-window counts: tests, p < 0.05 with beta > 0, the chance level, and the pairs that also
    survive the Benjamini-Hochberg cut (the ones traded, before the half-life filter)."""
    rows = []
    for w, df in tests.groupby("window"):
        bh = bh_keep(df) & (df["beta"] > 0)
        rows.append({"window": int(w), "form_end": df["form_end"].iloc[0].date(),
                     "trade_start": df["trade_start"].iloc[0].date(), "trade_end": df["trade_end"].iloc[0].date(),
                     "stocks": int(pd.concat([df["y"], df["x"]]).nunique()), "pairs_tested": len(df),
                     "p<0.05_beta>0": int(passes(df, hl_filter=False).sum()),
                     "expected_by_chance": round(P_MAX * len(df), 1),
                     "with_half_life_filter": int(passes(df).sum()), "bh_fdr_5pct": int(bh.sum())})
    return pd.DataFrame(rows)


def run(formation: int = FORMATION) -> pd.DataFrame:
    m = load_market()
    spinoffs = m.spinoff_dates()
    tests = []
    for w, (fs, fe, ts, te) in enumerate(walk_forward_windows(m.dates, formation, STEP)):
        t0 = time.time()
        df = select_window(m, fs, fe, spinoffs)
        if df.empty:
            continue
        df = df.assign(window=w, form_start=m.dates[fs], form_end=m.dates[fe],
                       trade_start=m.dates[ts], trade_end=m.dates[te])
        tests.append(df)
        print(f"window {w:2d} form_end {m.dates[fe].date()}  tested {len(df):5d}  "
              f"pass {int(passes(df, hl_filter=False).sum()):4d}  [{time.time() - t0:.0f}s]", flush=True)
    return pd.concat(tests, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formation", type=int, default=FORMATION)
    ap.add_argument("--summary-only", action="store_true", help="recount from the saved tests")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"phase1_tests_F{args.formation}.parquet"
    if args.summary_only:
        tests = pd.read_parquet(path)
    else:
        tests = run(args.formation)
        tests.to_parquet(path, index=False)
    summ = summarize(tests)
    summ.to_csv(RESULTS / f"phase1_summary_F{args.formation}.csv", index=False)
    print(f"\nTested {summ['pairs_tested'].sum():,} pair-windows; p<0.05 and beta>0: {summ['p<0.05_beta>0'].sum():,} "
          f"(p<0.05 by chance: {summ['expected_by_chance'].sum():,.0f}); with the half-life filter: "
          f"{summ['with_half_life_filter'].sum():,}; after the BH FDR 5% cut: {summ['bh_fdr_5pct'].sum():,}")


if __name__ == "__main__":
    main()
