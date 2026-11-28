"""
The guide's independent validation checklist, plus engine sanity tests.

  1. Timing: the primary book as built, with a deliberate one-day look-ahead (today's decision uses
     tomorrow's z-score) and with one extra day of execution delay. For a contrarian rule the
     look-ahead does not flatter the result, it wrecks it: the rule enters just before each
     divergence instead of just after. Either way, a one-day shift must change the result a lot,
     which shows the timing is doing real work.
  2. .shift(1) unit test: changing tomorrow's spread must not change today's z-score.
  3. Hedge-ratio stability: how much beta moves for pairs selected in consecutive windows.
  4. statsmodels coint() defaults: lag selection by AIC (used) vs BIC on a random sample of tests.
  5. Multiple testing: how many "cointegrated" pairs chance alone would produce, overall and
     among the 40 traded pairs per window.
  6. Synthetic data: the engine must make money on truly mean-reverting (OU) spreads and lose
     roughly the costs on random-walk spreads.
  7. Probabilistic and deflated Sharpe ratio of the primary book (Bailey & Lopez de Prado).

Output: results/validation.json, results/validation_lookahead.csv, results/validation_hedge.csv,
        results/validation_synthetic.csv
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import kurtosis, norm, skew
from statsmodels.tsa.stattools import coint

from backtest import (HOLDOUT_START, PHASE25, WARMUP, Block, Design, Params, cached_blocks, load_tests, run_book,
                      sharpe, simulate)
from common import RESULTS, TRADING_DAYS, load_market
from selection import P_MAX, passes


def parse(label: str) -> Params:
    e, x, s, L = label.split("/")
    return Params(entry=float(e), exit=float(x), stop=float(s), lookback=int(L))


def primary_params() -> dict:
    ch = pd.read_csv(RESULTS / "phase3_choices.csv")
    return {int(w): parse(c) for w, c in zip(ch["window"], ch["trailing"])}


# ---------------------------------------------------------------- 1-2. look-ahead
def lookahead(m, tests, d, cache) -> pd.DataFrame:
    rows = []
    for book, params in [("Phase 3 walk-forward", primary_params()), ("Phase 2.5 defaults", PHASE25)]:
        for name, delay in [("as built (decide at close t, earn from t+1)", 0),
                            ("decide on tomorrow's z (look-ahead)", -1), ("one extra day of delay", 1)]:
            r = run_book(m, tests, d, params, cache=cache, delay=delay)["returns"]
            rows.append({"book": book, "variant": name, "sharpe": sharpe(r),
                         "ann_return": float(r.mean() * TRADING_DAYS)})
    return pd.DataFrame(rows)


def shift_unit_test(cache) -> bool:
    _, b, _ = next(c for c in cache if c[1] is not None)
    z0 = b.z(40).copy()
    t = 30
    sp = b.spread.copy()
    sp[b.k + t + 1 :] += 5.0                     # change everything after day t
    b2 = Block(b.dates, b.pairs, sp, b.k, b.rY, b.rX, b.tradable, b.force, b.force_reason)
    return bool(np.allclose(z0[: t + 1], b2.z(40)[: t + 1], equal_nan=True))


# ---------------------------------------------------------------- 3. hedge-ratio stability
def hedge_stability(cache) -> pd.DataFrame:
    sel = {w: b.pairs.set_index(["y", "x"])["beta"] for w, b, _ in cache if b is not None}
    rows = []
    ws = sorted(sel)
    for w0, w1 in zip(ws[:-1], ws[1:]):
        both = sel[w0].index.intersection(sel[w1].index)
        for k in both:
            rows.append({"window": w1, "y": k[0], "x": k[1], "beta_prev": sel[w0][k], "beta": sel[w1][k]})
    df = pd.DataFrame(rows)
    df["rel_change"] = (df["beta"] - df["beta_prev"]).abs() / df["beta_prev"].abs()
    return df


# ---------------------------------------------------------------- 4. AIC vs BIC
def _eg_p(ly, lx, autolag):
    best = None
    for dep, ind in ((ly, lx), (lx, ly)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p, _ = coint(dep, ind, trend="c", autolag=autolag)
        if best is None or stat < best[0]:
            best = (stat, p)
    return min(1.0, 2 * best[1])


def aic_vs_bic(m, tests, n=1500, seed=0) -> dict:
    smp = tests.sample(n, random_state=seed)
    lp = m.log_px

    def one(r):
        idx = lp.index
        a, b = idx.searchsorted(r.form_start), idx.searchsorted(r.form_end)
        sl = slice(b + 1 - int(r.n_obs), b + 1)
        ly, lx = lp[r.y].to_numpy()[sl], lp[r.x].to_numpy()[sl]
        return _eg_p(ly, lx, "aic"), _eg_p(ly, lx, "bic")

    res = Parallel(n_jobs=-1)(delayed(one)(r) for r in smp.itertuples())
    pa, pb = np.array(res).T
    return {"sample": n, "agree_at_0.05": float(((pa < P_MAX) == (pb < P_MAX)).mean()),
            "pass_rate_aic": float((pa < P_MAX).mean()), "pass_rate_bic": float((pb < P_MAX).mean()),
            "aic_matches_stored": float(np.isclose(pa, smp["pvalue"].to_numpy(), atol=1e-6).mean()),
            "maxlag_default_504": int(np.ceil(12 * (504 / 100) ** 0.25))}


# ---------------------------------------------------------------- 5. multiple testing
def multiple_testing(tests, cache) -> dict:
    n = tests.groupby("window").size()
    p40 = {w: b.pairs["pvalue"].max() for w, b, _ in cache if b is not None}
    exp_false = {w: float(n[w] * p40[w]) for w in p40}          # nulls expected below the 40th p-value
    return {"tests": int(len(tests)), "p_below_0.05": int((tests["pvalue"] < P_MAX).sum()),
            "expected_by_chance": float(P_MAX * len(tests)),
            "p_below_0.001": int((tests["pvalue"] < 0.001).sum()), "expected_0.001": float(0.001 * len(tests)),
            "pass_all_filters": int(passes(tests).sum()),
            "median_p_of_40th_pair": float(np.median(list(p40.values()))),
            "median_expected_false_among_40": float(np.median(list(exp_false.values())))}


# ---------------------------------------------------------------- 6. synthetic data
def synthetic(kind: str, n_pairs=40, T=63, blocks=40, hl=10.0, seed=1) -> float:
    rng = np.random.default_rng(seed)
    lam = np.log(2) / hl
    out = []
    for _ in range(blocks):
        n = WARMUP + T
        lx = np.cumsum(rng.normal(0, 0.015, (n + 1, n_pairs)), axis=0)
        e = np.zeros((n + 1, n_pairs))
        for t in range(1, n + 1):
            drift = -lam * e[t - 1] if kind == "ou" else 0.0
            e[t] = e[t - 1] + drift + rng.normal(0, 0.01, n_pairs)
        beta = np.ones(n_pairs)
        ly = beta * lx + e
        rY, rX = np.expm1(np.diff(ly, axis=0)), np.expm1(np.diff(lx, axis=0))
        spread = (ly - beta * lx)[1:]
        pairs = pd.DataFrame({"y": [f"Y{i}" for i in range(n_pairs)], "x": [f"X{i}" for i in range(n_pairs)], "beta": beta})
        trad = np.ones((T, n_pairs), bool)
        force = np.zeros((T, n_pairs), bool)
        force[-1] = True
        b = Block(pd.bdate_range("2020-01-01", periods=T), pairs, spread, WARMUP, rY[WARMUP:], rX[WARMUP:],
                  trad, force, force.astype(np.int8))
        out.append(simulate(b, PHASE25)["net"].mean(1))
    return sharpe(pd.Series(np.concatenate(out)))


# ---------------------------------------------------------------- 7. PSR / DSR
def psr(r: pd.Series, sr_bench: float = 0.0) -> float:
    """Probability that the true (daily) Sharpe exceeds sr_bench, allowing for skew and fat tails."""
    r = r.dropna()
    sr = r.mean() / r.std()
    g3, g4 = skew(r), kurtosis(r, fisher=False)
    return float(norm.cdf((sr - sr_bench) * np.sqrt(len(r) - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)))


def deflated(r: pd.Series, trial_sharpes_annual: np.ndarray, n: int | None = None) -> dict:
    """DSR: PSR against the Sharpe the best of n trials would reach by luck alone, with the spread of
    trial Sharpes estimated from `trial_sharpes_annual` (n defaults to their number)."""
    n = n or len(trial_sharpes_annual)
    v = np.var(trial_sharpes_annual / np.sqrt(TRADING_DAYS), ddof=1)
    g = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - g) * norm.ppf(1 - 1 / n) + g * norm.ppf(1 - 1 / (n * np.e)))
    return {"trials": n, "luck_benchmark_sharpe_annual": float(sr0 * np.sqrt(TRADING_DAYS)), "dsr": psr(r, sr0)}


def main():
    m = load_market()
    d = Design()
    tests = load_tests(d.formation)
    cache = cached_blocks(m, tests, d)
    out = {}

    la = lookahead(m, tests, d, cache)
    la.to_csv(RESULTS / "validation_lookahead.csv", index=False)
    print(la.round(3).to_string(index=False))
    out["shift_unit_test_passed"] = shift_unit_test(cache)

    hs = hedge_stability(cache)
    hs.to_csv(RESULTS / "validation_hedge.csv", index=False)
    n_sel = sum(len(b.pairs) for _, b, _ in cache if b is not None)
    out["hedge_ratio"] = {"pairs_reselected_next_window": len(hs), "share_reselected": len(hs) / n_sel,
                          "median_abs_rel_change": float(hs["rel_change"].median()),
                          "share_change_over_25pct": float((hs["rel_change"] > 0.25).mean())}
    out["aic_vs_bic"] = aic_vs_bic(m, tests)
    out["multiple_testing"] = multiple_testing(tests, cache)

    syn = pd.DataFrame([{"spread": "mean-reverting OU (half-life 10d)", "sharpe": synthetic("ou")},
                        {"spread": "random walk (no cointegration)", "sharpe": synthetic("rw")}])
    syn.to_csv(RESULTS / "validation_synthetic.csv", index=False)
    out["synthetic"] = dict(zip(syn["spread"], syn["sharpe"]))

    r = pd.read_parquet(RESULTS / "phase3_returns.parquet")["Phase 3 walk-forward (trailing in-sample)"]
    grid = pd.read_csv(RESULTS / "phase3_grid.csv")
    out["primary_book"] = {"sharpe": sharpe(r), "psr_vs_0": psr(r),
                           "deflated_81_grid": deflated(r, grid["sharpe_dev"].to_numpy()),
                           "deflated_1620_dev_trials": deflated(r, grid["sharpe_dev"].to_numpy(), n=20 * 81)}
    json.dump(out, open(RESULTS / "validation.json", "w"), indent=2, default=float)
    print(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
