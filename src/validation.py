"""
The course guide's independent validation checklist.

  1. Look-ahead bias: rolling z-scores must use only past data (.shift(1)), and a position
     decided at the close of day t must earn nothing on day t.
  2. Hedge-ratio stability: how much the hedge ratio moves between consecutive quarters for
     pairs selected in both (the rolling hedge-ratio plots are made by phase2.py).
  3. statsmodels coint() defaults: lag choice by AIC (used) vs BIC on a random sample of the
     Phase 1 tests, the lags each picks, and the default maximum lag.

Output: results/validation.json, results/validation_hedge.csv
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from statsmodels.tsa.stattools import adfuller, coint

from backtest import PHASE25, WARMUP, Block, cached_blocks, load_tests, simulate
from common import RESULTS, load_market
from selection import FORMATION, P_MAX, ols


# ---------------------------------------------------------------- 1. look-ahead
def shift_test(cache) -> bool:
    """Changing tomorrow's spread must not change today's z-score."""
    _, b, _ = next(c for c in cache if c[1] is not None)
    z0 = b.z(40).copy()
    t = 30
    sp = b.spread.copy()
    sp[b.k + t + 1 :] += 5.0
    b2 = Block(b.dates, b.pairs, sp, b.k, b.PY, b.PX, b.rY, b.rX, b.tradable, b.force, b.force_reason)
    return bool(np.allclose(z0[: t + 1], b2.z(40)[: t + 1], equal_nan=True))


def entry_day_test() -> bool:
    """A trade entered at the close of day t earns nothing from day t's own return."""
    T = 10
    spread = np.r_[np.zeros(WARMUP), np.zeros(T)].reshape(-1, 1) + np.r_[np.random.default_rng(0).normal(0, 0.01, WARMUP), np.zeros(T)].reshape(-1, 1)
    spread[WARMUP + 5, 0] = 5.0                        # big divergence on day 5 -> entry at its close
    rY = np.zeros((T, 1)); rY[5, 0] = 0.30            # huge same-day move in Y
    pairs = pd.DataFrame({"y": ["Y"], "x": ["X"], "beta": [1.0], "alpha": [0.0]})
    ones = np.ones((T, 1))
    b = Block(pd.bdate_range("2020-01-01", periods=T), pairs, spread, WARMUP, ones, ones, rY, np.zeros((T, 1)),
              np.ones((T, 1), bool), np.zeros((T, 1), bool), np.zeros((T, 1), np.int8))
    out = simulate(b, PHASE25)
    return bool(out["expo"][5, 0] > 0 and out["gross"][5, 0] == 0.0)


# ---------------------------------------------------------------- 2. hedge-ratio stability
def hedge_stability(cache) -> pd.DataFrame:
    sel = {w: b.pairs.set_index(["y", "x"])["beta"] for w, b, _ in cache if b is not None}
    rows = []
    ws = sorted(sel)
    for w0, w1 in zip(ws[:-1], ws[1:]):
        for k in sel[w0].index.intersection(sel[w1].index):
            rows.append({"window": w1, "y": k[0], "x": k[1], "beta_prev": sel[w0][k], "beta": sel[w1][k]})
    df = pd.DataFrame(rows)
    df["rel_change"] = (df["beta"] - df["beta_prev"]).abs() / df["beta_prev"].abs()
    return df


# ---------------------------------------------------------------- 3. coint() defaults
def _one(py, px):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p_aic = coint(py, px, trend="c", autolag="aic")[1]
        p_bic = coint(py, px, trend="c", autolag="bic")[1]
        _, _, e = ols(py, px)
        lag_aic = adfuller(e, regression="n", autolag="AIC")[2]
        lag_bic = adfuller(e, regression="n", autolag="BIC")[2]
    return p_aic, p_bic, lag_aic, lag_bic


def coint_defaults(m, tests, n=1500, seed=0) -> dict:
    smp = tests.sample(n, random_state=seed)
    lp = m.log_px
    idx = lp.index

    def one(r):
        b = idx.searchsorted(r.form_end)
        sl = slice(b + 1 - int(r.n_obs), b + 1)
        return _one(np.exp(lp[r.y].to_numpy()[sl]), np.exp(lp[r.x].to_numpy()[sl]))

    res = np.array(Parallel(n_jobs=-1)(delayed(one)(r) for r in smp.itertuples()))
    pa, pb, la, lb = res.T
    return {"sample": n, "agree_at_0.05": float(((pa < P_MAX) == (pb < P_MAX)).mean()),
            "pass_rate_aic": float((pa < P_MAX).mean()), "pass_rate_bic": float((pb < P_MAX).mean()),
            "aic_matches_stored": float(np.isclose(pa, smp["pvalue"].to_numpy(), atol=1e-6).mean()),
            "median_lag_aic": float(np.median(la)), "median_lag_bic": float(np.median(lb)),
            "maxlag_default": int(np.ceil(12 * (FORMATION / 100) ** 0.25)), "observations": FORMATION}


def main():
    m = load_market()
    tests = load_tests()
    cache = cached_blocks(m, tests, hl_filter=True)
    hs = hedge_stability(cache)
    hs.to_csv(RESULTS / "validation_hedge.csv", index=False)
    n_sel = sum(len(b.pairs) for _, b, _ in cache if b is not None)
    out = {
        "lookahead": {"zscore_uses_only_past_data": shift_test(cache), "no_same_day_return": entry_day_test()},
        "hedge_ratio": {"pairs_reselected_next_quarter": len(hs), "share_reselected": len(hs) / n_sel,
                        "median_abs_rel_change": float(hs["rel_change"].median()),
                        "share_change_over_25pct": float((hs["rel_change"] > 0.25).mean())},
        "coint_defaults": coint_defaults(m, tests),
    }
    json.dump(out, open(RESULTS / "validation.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
