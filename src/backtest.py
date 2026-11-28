"""
Phase 2 / 2.5: backtest engine and walk-forward validation.

Timing (look-ahead safe):
    spread_t = log Y_t - beta * log X_t - alpha       alpha, beta from the formation window only
    z_t      = (spread_t - mean(spread_{t-L..t-1})) / std(spread_{t-L..t-1})   rolling stats .shift(1)
    A decision taken at the close of day t uses z_t and earns returns from day t+1 onwards.

Positions: one pair slot holds gross notional 1 at entry. Long the spread = buy 1/(1+beta) of Y
and short beta/(1+beta) of X; short the spread is the reverse. Share counts are held fixed
while the trade is open (weights drift with prices, no hidden daily rebalancing).

Costs (fixed, never tuned):
    COST_BPS = 8 per round trip on gross notional: 4 bps on entry + 4 bps on exit (four tickets)
    BORROW_BPS = 50 a year on the short leg's notional, charged every day the short is open

Exits: z back inside the exit band, |z| >= stop-loss (then a cooldown before re-entry), end of
the trading block (the hedge ratio is re-estimated every block), the day before a spinoff, the
last traded day before a delisting (liquidated at the final close), a leg leaving the S&P 500,
or a missing price.

Portfolio: every block trades the top `n_pairs` pairs that pass the fixed filters, ranked by
Engle-Granger p-value, each stock used at most `max_per_stock` times. Each pair gets a fixed
slot of 1/n_pairs of capital (committed capital), so idle slots earn zero. Days in blocks with
no pairs count as zero-return days.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from common import RESULTS, TRADING_DAYS, load_market, walk_forward_windows
from selection import STEP, passes

COST_BPS = 8.0
BORROW_BPS = 50.0
WARMUP = 80                   # spread history used to warm up the rolling z-score (> max lookback)
HOLDOUT_START = pd.Timestamp("2023-11-02")   # first day of the untouched final holdout


@dataclass(frozen=True)
class Params:
    """Signal parameters: the four the Phase 3 grid fits, plus fixed Phase 2.5 rules."""
    entry: float = 2.0
    exit: float = 0.5
    stop: float = 4.0
    lookback: int = 60
    cooldown: int = 5
    cost_bps: float = COST_BPS
    borrow_bps: float = BORROW_BPS
    confirm: bool = False     # enter only when z crosses back inside the entry band (spread turning)
    stop_mode: str = "rolling"  # "rolling": stop on the rolling z; "entry": stop on z with mean/std frozen at entry

    def key(self) -> tuple:
        return (self.entry, self.exit, self.stop, self.lookback)


@dataclass(frozen=True)
class Design:
    """Structural choices, fixed before Phase 3 (never fitted by the grid)."""
    formation: int = 504
    n_pairs: int = 40
    max_per_stock: int = 1
    rank_by: str = "pvalue"
    weighting: str = "equal"     # "equal" slots or "inverse_vol" (slot size ~ 1 / formation P&L vol)


# Phase 2 baseline from the guide: enter at +/-2, exit at 0, no stop, no cooldown, no costs
PHASE2_RAW = Params(entry=2.0, exit=0.0, stop=np.inf, lookback=60, cooldown=0, cost_bps=0.0, borrow_bps=0.0)
PHASE2_COSTS = replace(PHASE2_RAW, cost_bps=COST_BPS, borrow_bps=BORROW_BPS)
PHASE25 = Params()            # deadband exit 0.5, 5-day cooldown, stop 4, costs + borrow


# ---------------------------------------------------------------- pair choice
def choose_pairs(tests_w: pd.DataFrame, d: Design) -> pd.DataFrame:
    """Top-ranked pairs passing the fixed filters, each stock used at most d.max_per_stock times."""
    c = tests_w[passes(tests_w)]
    if d.rank_by == "half_life":
        c = c.sort_values(["half_life", "pvalue"])
    else:
        c = c.sort_values(["pvalue", "half_life"])
    used: dict[str, int] = {}
    keep = []
    for i, y, x in zip(c.index, c["y"], c["x"]):
        if used.get(y, 0) >= d.max_per_stock or used.get(x, 0) >= d.max_per_stock:
            continue
        keep.append(i)
        used[y] = used.get(y, 0) + 1
        used[x] = used.get(x, 0) + 1
        if len(keep) == d.n_pairs:
            break
    return c.loc[keep].reset_index(drop=True)


# ---------------------------------------------------------------- block data
@dataclass
class Block:
    dates: pd.DatetimeIndex
    pairs: pd.DataFrame
    spread: np.ndarray            # (WARMUP + T, P) spread, rows before `k` are warm-up history
    k: int                        # first traded row inside `spread`
    rY: np.ndarray
    rX: np.ndarray
    tradable: np.ndarray
    force: np.ndarray             # forced flat at the close of that day
    force_reason: np.ndarray      # 0 none, 1 block end, 2 spinoff, 3 delisting, 4 left index / no price
    _z: dict = field(default_factory=dict)

    def z(self, lookback: int) -> np.ndarray:
        if lookback not in self._z:
            s = pd.DataFrame(self.spread)
            mu = s.rolling(lookback).mean().shift(1)
            sd = s.rolling(lookback).std().shift(1)
            full = ((s - mu) / sd).to_numpy()
            self._z[lookback] = full[self.k :]
            self._z[("prev", lookback)] = full[self.k - 1]
            self._z[("mu", lookback)] = mu.to_numpy()[self.k :]
            self._z[("sd", lookback)] = sd.to_numpy()[self.k :]
        return self._z[lookback]

    def stats(self, lookback: int) -> tuple[np.ndarray, np.ndarray]:
        self.z(lookback)
        return self._z[("mu", lookback)], self._z[("sd", lookback)]

    def z_prev(self, lookback: int) -> np.ndarray:
        self.z(lookback)
        return self._z[("prev", lookback)]


def build_block(m, pairs: pd.DataFrame, start: int, end: int, spinoffs: dict, hard_end: bool = True) -> Block:
    """Arrays for trading `pairs` on rows [start, end] of the market calendar."""
    ys, xs = pairs["y"].to_numpy(), pairs["x"].to_numpy()
    w0 = max(0, start - WARMUP)
    lp = m.log_px.iloc[w0 : end + 1]
    LY, LX = lp[ys].to_numpy(), lp[xs].to_numpy()
    spread = LY - pairs["beta"].to_numpy() * LX - pairs["alpha"].to_numpy()
    k = start - w0
    dates = m.dates[start : end + 1]
    rY = np.nan_to_num(m.ret[ys].iloc[start : end + 1].to_numpy())
    rX = np.nan_to_num(m.ret[xs].iloc[start : end + 1].to_numpy())
    mem = m.member.iloc[start : end + 1]
    tradable = mem[ys].to_numpy() & mem[xs].to_numpy() & ~np.isnan(LY[k:]) & ~np.isnan(LX[k:])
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
    return Block(dates, pairs.reset_index(drop=True), spread, k, rY, rX, tradable, reason > 0, reason)


# ---------------------------------------------------------------- simulation
def simulate(b: Block, p: Params, delay: int = 0, record: bool = False):
    """
    Day loop, vectorised across pairs. Returns per-pair daily net P&L (T, P) on the pair's slot
    and, if record=True, a list of trades. `delay` > 0 executes every decision `delay` days late;
    `delay` < 0 leaks future z-scores into today's decision. Both are for validation only.
    """
    z = b.z(p.lookback)
    mu_r, sd_r = b.stats(p.lookback)
    spread = b.spread[b.k :]
    T, P = z.shape
    if delay > 0:                      # execute `delay` days late
        z = np.vstack([np.full((delay, P), np.nan), z[:-delay]])
    elif delay < 0:                    # deliberate look-ahead (validation only): decide on tomorrow's z
        z = np.vstack([z[-delay:], np.full((-delay, P), np.nan)])
    beta = b.pairs["beta"].to_numpy()
    wY, wX = 1.0 / (1.0 + beta), beta / (1.0 + beta)
    side = np.zeros(P)                 # +1 long spread, -1 short spread
    vY = np.zeros(P)
    vX = np.zeros(P)
    cool = np.zeros(P, dtype=int)
    entry_t = np.full(P, -1)
    entry_z = np.zeros(P)
    mu_e = np.zeros(P)                 # rolling mean / std frozen at entry (stop_mode="entry")
    sd_e = np.ones(P)
    tpnl = np.zeros(P)                 # running P&L of the open trade
    net = np.zeros((T, P))
    gross = np.zeros((T, P))
    costs = np.zeros((T, P))
    expo = np.zeros((T, P))
    c_rate = p.cost_bps / 2 / 1e4
    b_rate = p.borrow_bps / 1e4 / TRADING_DAYS
    trades = []
    with np.errstate(invalid="ignore"):
        for t in range(T):
            # 1) P&L of positions held over (t-1, t]
            g = side * (vY * b.rY[t] - vX * b.rX[t])
            short_val = np.where(side > 0, vX, np.where(side < 0, vY, 0.0))
            bor = short_val * b_rate
            vY = vY * (1 + b.rY[t])
            vX = vX * (1 + b.rX[t])
            gross[t] = g
            costs[t] = bor
            tpnl += g - bor
            # 2) decisions at the close of day t
            zt = z[t]
            ok = b.tradable[t] & ~np.isnan(zt)
            is_open = side != 0
            forced = is_open & (b.force[t] | ~ok)
            if p.stop_mode == "entry":
                zf = (spread[t] - mu_e) / sd_e
                stop_hit = is_open & ~forced & (((side < 0) & (zf >= p.stop)) | ((side > 0) & (zf <= -p.stop)))
            else:
                stop_hit = is_open & ~forced & (np.abs(zt) >= p.stop)
            revert = is_open & ~forced & ~stop_hit & (((side > 0) & (zt >= -p.exit)) | ((side < 0) & (zt <= p.exit)))
            close = forced | stop_hit | revert
            if close.any():
                c = c_rate * (vY + vX) * close
                costs[t] += c
                tpnl -= c
                if record:
                    for j in np.flatnonzero(close):
                        why = ("stop" if stop_hit[j] else "signal" if revert[j] else
                               {1: "block_end", 2: "spinoff", 3: "delisting", 4: "left_index"}.get(int(b.force_reason[t, j]), "left_index"))
                        trades.append((j, entry_t[j], t, side[j], entry_z[j], zt[j], tpnl[j], why))
                side[close] = 0
                vY[close] = 0.0
                vX[close] = 0.0
                tpnl[close] = 0.0
                cool[close] = p.cooldown + 1
            cool = np.maximum(cool - 1, 0)
            can = (side == 0) & (cool == 0) & ok & ~b.force[t] & (np.abs(zt) < p.stop)
            if p.confirm:
                zp = z[t - 1] if t > 0 else b.z_prev(p.lookback)
                new_short = can & (zp > p.entry) & (zt <= p.entry) & (zt > p.exit)
                new_long = can & (zp < -p.entry) & (zt >= -p.entry) & (zt < -p.exit)
            else:
                new_short = can & (zt > p.entry)
                new_long = can & (zt < -p.entry)
            new = new_short | new_long
            if new.any():
                side[new_short] = -1
                side[new_long] = 1
                vY[new] = wY[new]
                vX[new] = wX[new]
                costs[t] += c_rate * new
                tpnl[new] = -c_rate
                entry_t[new] = t
                entry_z[new] = zt[new]
                mu_e[new] = mu_r[t][new]
                sd_e[new] = sd_r[t][new]
            expo[t] = vY + vX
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
def load_tests(formation: int) -> pd.DataFrame:
    return pd.read_parquet(RESULTS / f"phase1_tests_F{formation}.parquet")


def blocks(m, tests: pd.DataFrame, d: Design):
    """Yield (window, Block) for every walk-forward trading block (Block is None if no pairs)."""
    spinoffs = m.spinoff_dates()
    for w, (fs, fe, ts, te) in enumerate(walk_forward_windows(m.dates, d.formation, STEP)):
        pairs = choose_pairs(tests[tests["window"] == w], d)
        if len(pairs):
            beta = pairs["beta"].to_numpy()
            rY = m.ret[pairs["y"]].iloc[fs + 1 : fe + 1].to_numpy()
            rX = m.ret[pairs["x"]].iloc[fs + 1 : fe + 1].to_numpy()
            pairs = pairs.assign(pos_vol=np.nanstd((rY - beta * rX) / (1 + beta), axis=0))
        yield w, (build_block(m, pairs, ts, te, spinoffs) if len(pairs) else None), m.dates[ts : te + 1]


def run_book(m, tests: pd.DataFrame, d: Design, params, record: bool = False, delay: int = 0, cache=None):
    """
    Walk-forward book. `params` is one Params for every block, or a dict window -> Params
    (Phase 3 re-tuned book). Returns daily returns plus diagnostics on the full calendar.
    """
    parts, gross_p, cost_p, expo_p, n_open, trades = [], [], [], [], [], []
    for w, b, dates in (cache or blocks(m, tests, d)):
        p = params.get(w, PHASE25) if isinstance(params, dict) else params
        if b is None:
            zero = pd.Series(0.0, index=dates)
            parts.append(zero), gross_p.append(zero), cost_p.append(zero), expo_p.append(zero), n_open.append(zero)
            continue
        s = simulate(b, p, delay=delay, record=record)
        slot = slot_weights(b.pairs, d)
        parts.append(pd.Series(s["net"] @ slot, index=dates))
        gross_p.append(pd.Series(s["gross"] @ slot, index=dates))
        cost_p.append(pd.Series(s["costs"] @ slot, index=dates))
        expo_p.append(pd.Series(s["expo"] @ slot, index=dates))
        n_open.append(pd.Series((s["expo"] > 0).sum(1).astype(float), index=dates))
        if record:
            trades.append(s["trades"].assign(window=w, pnl_port=s["trades"]["pnl"].to_numpy() * slot[s["trades"]["col"].to_numpy()]))
    out = {"returns": pd.concat(parts), "gross": pd.concat(gross_p), "costs": pd.concat(cost_p),
           "exposure": pd.concat(expo_p), "n_open": pd.concat(n_open)}
    if record:
        out["trades"] = pd.concat(trades, ignore_index=True)
    return out


def slot_weights(pairs: pd.DataFrame, d: Design) -> np.ndarray:
    """Capital per pair slot. Equal: 1/n_pairs each. Inverse-vol: proportional to 1 / formation-window
    volatility of the hedged position, scaled so the average slot is still 1/n_pairs."""
    n = len(pairs)
    if d.weighting == "inverse_vol":
        iv = 1.0 / pairs["pos_vol"].to_numpy()
        return iv / iv.mean() / d.n_pairs
    return np.full(n, 1.0 / d.n_pairs)


def cached_blocks(m, tests, d: Design) -> list:
    return list(blocks(m, tests, d))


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


def split_sharpe(r: pd.Series) -> dict:
    return {"sharpe": sharpe(r), "dev": sharpe(r[r.index < HOLDOUT_START]), "holdout": sharpe(r[r.index >= HOLDOUT_START])}
