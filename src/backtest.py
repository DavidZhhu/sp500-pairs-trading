"""
Phase 2 / 2.5: backtest engine and walk-forward validation, following the course guide.

Timing (look-ahead safe):
    spread_t = P^Y_t - beta * P^X_t - alpha          price levels; alpha, beta from the formation year
    z_t      = (spread_t - mean(spread_{t-L..t-1})) / std(spread_{t-L..t-1})   rolling stats .shift(1)
    A decision taken at the close of day t uses z_t and earns returns from day t+1 onwards.

Positions: long the spread = long 1 share of Y and short beta shares of X (short the spread is
the reverse), scaled at entry to a gross notional of 1. Share counts are then held fixed.

Rules:
    Phase 2    enter when |z| > 2, exit when z crosses 0; transaction costs.
    Phase 2.5  exit band at |z| 0.5, 5-day cooldown after a pair closes, OU half-life filter
               (2-45 days), the four-ticket cost model and a short-borrow fee.
    Phase 3    adds a z stop-loss and fits entry / exit / stop / lookback (phase3.py).

Costs (fixed, never tuned):
    COST_BPS = 8 per round trip on gross notional: 4 bps on entry + 4 bps on exit (four tickets)
    BORROW_BPS = 50 a year on the short leg's notional, charged every day it is open (Phase 2.5)

Forced exits: end of the trading block (the hedge ratio is re-estimated every quarter), the day
before a spinoff, the last traded day before a delisting (closed at that final price), and a
missing price.

Pairs traded: p < 0.05 and beta > 0 (Phase 1), surviving a Benjamini-Hochberg cut at a 5% false
discovery rate within the quarter (with ~5,000 tests a quarter, p < 0.05 alone lets ~250 chance
pairs through), plus the half-life filter in Phase 2.5 and 3.

Portfolio: every pair that passes the filters in a window gets an equal share of capital for
that block (committed capital); idle capital earns zero. Days in blocks with no pairs count.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from common import RESULTS, TRADING_DAYS, walk_forward_windows
from selection import FORMATION, STEP, bh_keep, passes

COST_BPS = 8.0
BORROW_BPS = 50.0
WARMUP = 80                   # spread history used to warm up the rolling z-score (> max lookback)


@dataclass(frozen=True)
class Params:
    entry: float = 2.0
    exit: float = 0.5
    stop: float = np.inf
    lookback: int = 60
    cooldown: int = 5
    cost_bps: float = COST_BPS
    borrow_bps: float = BORROW_BPS
    hl_filter: bool = True    # Phase 2.5 half-life filter on the pairs traded
    fdr: bool = True          # Benjamini-Hochberg 5% false-discovery-rate cut on top of p < 0.05


PHASE2 = Params(entry=2.0, exit=0.0, stop=np.inf, cooldown=0, borrow_bps=0.0, hl_filter=False)
PHASE25 = Params()


# ---------------------------------------------------------------- block data
@dataclass
class Block:
    dates: pd.DatetimeIndex
    pairs: pd.DataFrame
    spread: np.ndarray            # (WARMUP + T, P) spread in price units; rows before `k` are warm-up
    k: int                        # first traded row inside `spread`
    PY: np.ndarray                # prices on the traded rows (for sizing at entry)
    PX: np.ndarray
    rY: np.ndarray
    rX: np.ndarray
    tradable: np.ndarray
    force: np.ndarray             # forced flat at the close of that day
    force_reason: np.ndarray      # 0 none, 1 block end, 2 spinoff, 3 delisting, 4 no price
    _z: dict = field(default_factory=dict)

    def z(self, lookback: int) -> np.ndarray:
        if lookback not in self._z:
            s = pd.DataFrame(self.spread)
            mu = s.rolling(lookback).mean().shift(1)
            sd = s.rolling(lookback).std().shift(1)
            self._z[lookback] = ((s - mu) / sd).to_numpy()[self.k :]
        return self._z[lookback]


def build_block(m, pairs: pd.DataFrame, start: int, end: int, spinoffs: dict, hard_end: bool = True) -> Block:
    """Arrays for trading `pairs` on rows [start, end] of the market calendar."""
    ys, xs = pairs["y"].to_numpy(), pairs["x"].to_numpy()
    w0 = max(0, start - WARMUP)
    lp = m.log_px.iloc[w0 : end + 1]
    PY, PX = np.exp(lp[ys].to_numpy()), np.exp(lp[xs].to_numpy())
    spread = PY - pairs["beta"].to_numpy() * PX - pairs["alpha"].to_numpy()
    k = start - w0
    dates = m.dates[start : end + 1]
    rY = np.nan_to_num(m.ret[ys].iloc[start : end + 1].to_numpy())
    rX = np.nan_to_num(m.ret[xs].iloc[start : end + 1].to_numpy())
    tradable = ~np.isnan(PY[k:]) & ~np.isnan(PX[k:])
    reason = np.zeros(tradable.shape, dtype=np.int8)
    reason[~tradable] = 4
    if hard_end:
        reason[-1] = np.where(reason[-1] == 0, 1, reason[-1])
    for j, (y, x) in enumerate(zip(ys, xs)):
        for t in (y, x):
            for sd in spinoffs.get(t, []):                     # flat the day before a spinoff
                if dates[0] < sd <= dates[-1]:
                    i = dates.searchsorted(sd) - 1
                    reason[i, j] = 2
                    tradable[i:, j] = False
            lt = m.last_traded.get(t)                           # liquidate on the last traded day
            if lt is not None and dates[0] <= lt <= dates[-1]:
                i = dates.searchsorted(lt)
                reason[i, j] = 3
                tradable[i:, j] = False
    return Block(dates, pairs.reset_index(drop=True), spread, k, PY[k:], PX[k:], rY, rX, tradable,
                 reason > 0, reason)


# ---------------------------------------------------------------- simulation
def simulate(b: Block, p: Params, record: bool = False):
    """Day loop, vectorised across pairs. Returns per-pair daily P&L (T, P) on each pair's notional
    and, if record=True, a list of trades."""
    z = b.z(p.lookback)
    T, P = z.shape
    beta = b.pairs["beta"].to_numpy()
    side = np.zeros(P)                 # +1 long spread, -1 short spread
    LY = np.zeros(P)                   # signed dollar value of each leg
    LX = np.zeros(P)
    cool = np.zeros(P, dtype=int)
    entry_t = np.full(P, -1)
    entry_z = np.zeros(P)
    tpnl = np.zeros(P)
    net = np.zeros((T, P))
    gross = np.zeros((T, P))
    costs = np.zeros((T, P))
    expo = np.zeros((T, P))
    c_rate = p.cost_bps / 2 / 1e4
    b_rate = p.borrow_bps / 1e4 / TRADING_DAYS
    trades = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(T):
            # 1) P&L of positions held over (t-1, t]
            g = LY * b.rY[t] + LX * b.rX[t]
            bor = (np.abs(np.minimum(LY, 0)) + np.abs(np.minimum(LX, 0))) * b_rate
            LY = LY * (1 + b.rY[t])
            LX = LX * (1 + b.rX[t])
            gross[t] = g
            costs[t] = bor
            tpnl += g - bor
            # 2) decisions at the close of day t
            zt = z[t]
            ok = b.tradable[t] & ~np.isnan(zt)
            is_open = side != 0
            forced = is_open & (b.force[t] | ~ok)
            stop_hit = is_open & ~forced & (np.abs(zt) >= p.stop)
            revert = is_open & ~forced & ~stop_hit & (((side > 0) & (zt >= -p.exit)) | ((side < 0) & (zt <= p.exit)))
            close = forced | stop_hit | revert
            if close.any():
                c = c_rate * (np.abs(LY) + np.abs(LX)) * close
                costs[t] += c
                tpnl -= c
                if record:
                    for j in np.flatnonzero(close):
                        why = ("stop" if stop_hit[j] else "signal" if revert[j] else
                               {1: "block_end", 2: "spinoff", 3: "delisting", 4: "no_price"}.get(int(b.force_reason[t, j]), "no_price"))
                        trades.append((j, entry_t[j], t, side[j], entry_z[j], zt[j], tpnl[j], why))
                side[close] = 0
                LY[close] = 0.0
                LX[close] = 0.0
                tpnl[close] = 0.0
                cool[close] = p.cooldown + 1
            cool = np.maximum(cool - 1, 0)
            can = (side == 0) & (cool == 0) & ok & ~b.force[t] & (np.abs(zt) < p.stop)
            new_short = can & (zt > p.entry)
            new_long = can & (zt < -p.entry)
            new = new_short | new_long
            if new.any():
                s = np.where(new_long, 1.0, -1.0)
                G = b.PY[t] + np.abs(beta) * b.PX[t]          # gross notional of 1 share Y + beta shares X
                LY = np.where(new, s * b.PY[t] / G, LY)
                LX = np.where(new, -s * beta * b.PX[t] / G, LX)
                side[new] = s[new]
                costs[t] += c_rate * new
                tpnl[new] = -c_rate
                entry_t[new] = t
                entry_z[new] = zt[new]
            expo[t] = np.abs(LY) + np.abs(LX)
            net[t] = gross[t] - costs[t]
    out = {"net": net, "gross": gross, "costs": costs, "expo": expo}
    if record:
        tr = pd.DataFrame(trades, columns=["col", "t_in", "t_out", "side", "z_in", "z_out", "pnl", "exit"])
        tr["y"] = b.pairs["y"].to_numpy()[tr["col"]]
        tr["x"] = b.pairs["x"].to_numpy()[tr["col"]]
        tr["entry"] = b.dates[tr["t_in"].clip(lower=0)]
        tr["exit_date"] = b.dates[tr["t_out"]]
        tr["days"] = tr["t_out"] - tr["t_in"]
        out["trades"] = tr.drop(columns=["t_in", "t_out"])
    return out


# ---------------------------------------------------------------- walk-forward
def load_tests(formation: int = FORMATION) -> pd.DataFrame:
    return pd.read_parquet(RESULTS / f"phase1_tests_F{formation}.parquet")


def choose_pairs(tests_w: pd.DataFrame, hl_filter: bool, fdr: bool = True) -> pd.DataFrame:
    """Every pair that passes: p < 0.05 and beta > 0, plus the half-life filter in Phase 2.5.
    fdr=True (the default) also requires the Benjamini-Hochberg 5% cut within the window;
    fdr=False is the guide's plain p < 0.05 rule (comparison books)."""
    ok = passes(tests_w, hl_filter)
    if fdr:
        ok &= bh_keep(tests_w)
    return tests_w[ok].sort_values("pvalue").reset_index(drop=True)


def blocks(m, tests: pd.DataFrame, hl_filter: bool, fdr: bool = True, formation: int = FORMATION):
    """Yield (window, Block or None, trading dates) for every walk-forward trading block."""
    spinoffs = m.spinoff_dates()
    for w, (fs, fe, ts, te) in enumerate(walk_forward_windows(m.dates, formation, STEP)):
        pairs = choose_pairs(tests[tests["window"] == w], hl_filter, fdr)
        yield w, (build_block(m, pairs, ts, te, spinoffs) if len(pairs) else None), m.dates[ts : te + 1]


def cached_blocks(m, tests, hl_filter: bool, fdr: bool = True) -> list:
    return list(blocks(m, tests, hl_filter, fdr))


def run_book(m, tests: pd.DataFrame, params, cache=None, record: bool = False) -> dict:
    """
    Walk-forward book. `params` is one Params for every block, or a dict window -> Params
    (the Phase 3 book). Each pair in a block gets 1 / (number of pairs) of capital.
    """
    base = params if isinstance(params, Params) else next(iter(params.values()))
    parts, gross_p, cost_p, expo_p, n_open, n_pairs, trades = [], [], [], [], [], [], []
    for w, b, dates in (cache or blocks(m, tests, base.hl_filter, base.fdr)):
        p = params.get(w, base) if isinstance(params, dict) else params
        if b is None:
            zero = pd.Series(0.0, index=dates)
            for lst in (parts, gross_p, cost_p, expo_p, n_open):
                lst.append(zero)
            n_pairs.append(0)
            continue
        s = simulate(b, p, record=record)
        slot = 1.0 / len(b.pairs)
        parts.append(pd.Series(s["net"].sum(1) * slot, index=dates))
        gross_p.append(pd.Series(s["gross"].sum(1) * slot, index=dates))
        cost_p.append(pd.Series(s["costs"].sum(1) * slot, index=dates))
        expo_p.append(pd.Series(s["expo"].sum(1) * slot, index=dates))
        n_open.append(pd.Series((s["expo"] > 0).sum(1).astype(float), index=dates))
        n_pairs.append(len(b.pairs))
        if record:
            trades.append(s["trades"].assign(window=w, pnl_port=s["trades"]["pnl"] * slot))
    out = {"returns": pd.concat(parts), "gross": pd.concat(gross_p), "costs": pd.concat(cost_p),
           "exposure": pd.concat(expo_p), "n_open": pd.concat(n_open), "pairs_per_block": n_pairs}
    if record:
        out["trades"] = pd.concat(trades, ignore_index=True)
    return out


# ---------------------------------------------------------------- statistics
def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    sd = r.std()
    return float(np.sqrt(TRADING_DAYS) * r.mean() / sd) if sd > 0 else 0.0


def perf(r: pd.Series) -> dict:
    r = r.fillna(0.0)
    eq = (1 + r).cumprod()
    yrs = len(r) / TRADING_DAYS
    dd = eq / eq.cummax() - 1
    return {"sharpe": sharpe(r), "cagr": float(eq.iloc[-1] ** (1 / yrs) - 1), "ann_vol": float(r.std() * np.sqrt(TRADING_DAYS)),
            "max_dd": float(dd.min()), "total_return": float(eq.iloc[-1] - 1), "days": len(r)}
