"""
Phase 1: pair selection with the Engle-Granger two-step test inside GICS buckets.

For every walk-forward formation window (FORMATION trading days, rolled every STEP days):

  1. Eligible stocks: S&P 500 member on the last formation day (point in time) with a complete
     price history over the window. After a spinoff inside the window only the post-spinoff
     part is used (the guide: "recalculate a new hedge ratio starting the day after the
     spinoff"), provided at least MIN_OBS_FRAC of the window is left.
  2. Candidate pairs: both stocks in the same GICS bucket, using the point-in-time
     classification in force on the last formation day (4-digit industry group by default).
  3. Engle-Granger on log prices: OLS  log Y = a + b log X + e, then an ADF test on e with
     MacKinnon cointegration critical values (statsmodels.coint: constant, AIC lag choice).
     Both orderings are tested and the one with the more negative ADF statistic is kept. Its
     p-value is doubled (Bonferroni for having picked the better of two orderings).
  4. Descriptive statistics for the fixed filters and the ranking used by the backtest:
     hedge ratio, OU half-life, spread std, zero crossings and daily-return correlation.

Nothing here is tuned. The p-value limit (0.05) and half-life band (2-45 days) are fixed.

Output:
    results/phase1_tests_F{formation}.parquet   one row per window x tested pair
    results/phase1_summary_F{formation}.csv     per-window counts

Usage:
    python src/selection.py                 # 504-day formation (the design used by the backtest)
    python src/selection.py --formation 252
"""

from __future__ import annotations

import argparse
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.stattools import coint

from common import RESULTS, load_market, walk_forward_windows

FORMATION = 504          # 2 years of daily data per formation window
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


def engle_granger(ly: np.ndarray, lx: np.ndarray) -> dict:
    """Engle-Granger in the better of the two orderings (inputs are log prices)."""
    best = None
    for dep, ind, flip in ((ly, lx, False), (lx, ly, True)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p, _ = coint(dep, ind, trend="c", autolag="aic")
        if best is None or stat < best["adf"]:
            best = {"adf": float(stat), "p_raw": float(p), "flip": flip}
    dep, ind = (lx, ly) if best["flip"] else (ly, lx)
    a, b, e = ols(dep, ind)
    rd, ri = np.diff(dep), np.diff(ind)
    best.update(
        pvalue=min(1.0, 2.0 * best["p_raw"]),
        alpha=a, beta=b, half_life=half_life(e), spread_std=float(e.std(ddof=1)),
        zero_cross=int((np.diff(np.sign(e - e.mean())) != 0).sum()),
        ret_corr=float(np.corrcoef(rd, ri)[0, 1]),
    )
    return best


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
    for a, b in pairs:
        s = max(starts[a], starts[b]) - fs
        r = engle_granger(arr[s:, col_ix[a]], arr[s:, col_ix[b]])
        y, x = (b, a) if r.pop("flip") else (a, b)
        res.append({"y": y, "x": x, "n_obs": arr.shape[0] - s, **r})
    return res


def select_window(m, fs: int, fe: int, bucket: str, spinoffs: dict, n_jobs: int = -1) -> pd.DataFrame:
    starts = eligible(m, fs, fe, spinoffs)
    tick = sorted(starts)
    gics = m.gics_at(m.dates[fe])                       # classification in force at formation end
    g = gics.reindex(tick)[bucket].dropna()
    pairs = [(a, b) for _, grp in g.groupby(g) for i, a in enumerate(grp.index) for b in grp.index[i + 1 :]]
    if not pairs:
        return pd.DataFrame()
    arr = m.log_px[tick].iloc[fs : fe + 1].to_numpy()
    col_ix = {t: i for i, t in enumerate(tick)}
    chunks = [pairs[i : i + 250] for i in range(0, len(pairs), 250)]
    out = Parallel(n_jobs=n_jobs)(delayed(_test_chunk)(c, arr, col_ix, starts, fs) for c in chunks)
    df = pd.DataFrame([r for chunk in out for r in chunk])
    df["bucket"] = g.reindex(df["y"]).to_numpy().astype(int)
    df["sector"] = gics.reindex(df["y"])["sector_code"].to_numpy().astype(int)
    return df


def passes(df: pd.DataFrame) -> pd.Series:
    """The fixed Phase 1 + 2.5 filters: p < 0.05 (two-ordering adjusted), beta > 0, HL in [2, 45]."""
    return (df["pvalue"] < P_MAX) & (df["beta"] > 0) & df["half_life"].between(HL_MIN, HL_MAX)


def run(formation: int = FORMATION, bucket: str = "ig_code") -> tuple[pd.DataFrame, pd.DataFrame]:
    m = load_market()
    spinoffs = m.spinoff_dates()
    tests, summ = [], []
    for w, (fs, fe, ts, te) in enumerate(walk_forward_windows(m.dates, formation, STEP)):
        t0 = time.time()
        df = select_window(m, fs, fe, bucket, spinoffs)
        if df.empty:
            continue
        df = df.assign(window=w, form_start=m.dates[fs], form_end=m.dates[fe],
                       trade_start=m.dates[ts], trade_end=m.dates[te])
        tests.append(df)
        ok = passes(df)
        summ.append({"window": w, "form_end": m.dates[fe].date(), "trade_start": m.dates[ts].date(),
                     "trade_end": m.dates[te].date(), "stocks": int(pd.concat([df["y"], df["x"]]).nunique()),
                     "pairs_tested": len(df), "p<0.05": int((df["pvalue"] < P_MAX).sum()),
                     "expected_by_chance": round(P_MAX * len(df), 1), "pass_all_filters": int(ok.sum())})
        print(f"window {w:2d} form_end {m.dates[fe].date()}  tested {len(df):5d}  "
              f"p<0.05 {summ[-1]['p<0.05']:4d} (chance {P_MAX * len(df):5.0f})  "
              f"pass {int(ok.sum()):4d}  [{time.time() - t0:.0f}s]", flush=True)
    return pd.concat(tests, ignore_index=True), pd.DataFrame(summ)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formation", type=int, default=FORMATION)
    ap.add_argument("--bucket", default="ig_code", choices=["ig_code", "sector_code"])
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    tests, summ = run(args.formation, args.bucket)
    tag = f"F{args.formation}" + ("" if args.bucket == "ig_code" else "_sector")
    tests.to_parquet(RESULTS / f"phase1_tests_{tag}.parquet", index=False)
    summ.to_csv(RESULTS / f"phase1_summary_{tag}.csv", index=False)
    print(f"\nTested {summ['pairs_tested'].sum():,} pair-windows; p<0.05: {summ['p<0.05'].sum():,} "
          f"(chance: {summ['expected_by_chance'].sum():,.0f}); pass all filters: {summ['pass_all_filters'].sum():,}")


if __name__ == "__main__":
    main()
