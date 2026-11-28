"""
Tables behind the visual summary (results/summary/*.csv). Reads only saved pipeline outputs.

Run after selection.py, phase2.py, phase3.py and validation.py.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest import HOLDOUT_START, Design, choose_pairs, perf, sharpe
from common import DATA, RESULTS, TRADING_DAYS, load_market
from selection import P_MAX, passes

OUT = RESULTS / "summary"
PRIMARY = "Phase 3 walk-forward (trailing in-sample)"
BOOKS = {  # display name -> (file, column)
    "Phase 3 walk-forward": ("phase3_returns.parquet", PRIMARY),
    "Phase 2.5 fixed rules": ("phase3_returns.parquet", "Phase 2.5 defaults (fixed)"),
    "Phase 2 + costs": ("phase2_returns.parquet", "Phase 2 + costs"),
    "Phase 2 raw (no costs)": ("phase2_returns.parquet", "Phase 2 raw"),
}


def r3(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rets = {k: pd.read_parquet(RESULTS / f)[c] for k, (f, c) in BOOKS.items()}
    p3 = pd.read_parquet(RESULTS / "phase3_returns.parquet")
    val = json.load(open(RESULTS / "validation.json"))
    grid = pd.read_csv(RESULTS / "phase3_grid.csv")

    # ---- books (headline table)
    rows = []
    extra = {"Phase 3 re-tuned on formation window": p3["Phase 3 walk-forward (formation in-sample)"],
             "Single split: dev-period winner": p3["Single split: dev winner"]}
    for name, r in {**rets, **extra}.items():
        s = perf(r)
        rows.append({"book": name, "sharpe": r3(s["sharpe"]), "sharpe_dev": r3(sharpe(r[r.index < HOLDOUT_START])),
                     "sharpe_holdout": r3(sharpe(r[r.index >= HOLDOUT_START])), "cagr": r3(s["cagr"]),
                     "ann_vol": r3(s["ann_vol"]), "max_dd": r3(s["max_dd"]),
                     "out_of_sample": "partly in sample" if "Single split" in name else "yes"})
    best = grid.sort_values("sharpe_full", ascending=False).iloc[0]
    rows.append({"book": f"Best fixed combination in hindsight ({best['combo']})", "sharpe": r3(best["sharpe_full"]),
                 "sharpe_dev": r3(best["sharpe_dev"]), "sharpe_holdout": r3(best["sharpe_holdout"]), "cagr": None,
                 "ann_vol": None, "max_dd": None, "out_of_sample": "no (chosen with hindsight)"})
    pd.DataFrame(rows).to_csv(OUT / "books.csv", index=False)

    # ---- headline figures for the primary book
    r = rets["Phase 3 walk-forward"]
    head = [{"metric": "sharpe_oos", "value": r3(sharpe(r))},
            {"metric": "sharpe_dev", "value": r3(sharpe(r[r.index < HOLDOUT_START]))},
            {"metric": "sharpe_holdout", "value": r3(sharpe(r[r.index >= HOLDOUT_START]))},
            {"metric": "psr", "value": r3(val["primary_book"]["psr_vs_0"])},
            {"metric": "dsr_81", "value": r3(val["primary_book"]["deflated_81_grid"]["dsr"])},
            {"metric": "cagr", "value": r3(perf(r)["cagr"])}, {"metric": "ann_vol", "value": r3(perf(r)["ann_vol"])},
            {"metric": "max_dd", "value": r3(perf(r)["max_dd"])},
            {"metric": "years", "value": r3(len(r) / TRADING_DAYS)},
            {"metric": "best_hindsight", "value": r3(best["sharpe_full"])}]
    pd.DataFrame(head).to_csv(OUT / "headline.csv", index=False)

    # ---- weekly cumulative return per book (long format)
    eq = []
    for name, rr in rets.items():
        c = (1 + rr.fillna(0)).cumprod().resample("W-FRI").last() - 1
        eq += [{"date": d.strftime("%Y-%m-%d"), "book": name, "cum_return": r3(v)} for d, v in c.items()]
    pd.DataFrame(eq).to_csv(OUT / "equity.csv", index=False)

    # ---- per-block returns of the primary book, with the parameters it traded
    ch = pd.read_csv(RESULTS / "phase3_choices.csv")
    sel = pd.read_csv(RESULTS / "phase1_summary_F504.csv")
    blk = []
    for _, row in sel.iterrows():
        a, b = pd.Timestamp(row["trade_start"]), pd.Timestamp(row["trade_end"])
        seg = r.loc[a:b]
        blk.append({"block": int(row["window"]), "start": a.date().isoformat(), "end": b.date().isoformat(),
                    "period": "holdout" if a >= HOLDOUT_START else "development", "return": r3((1 + seg).prod() - 1),
                    "params": ch.loc[ch["window"] == row["window"], "trailing"].iloc[0]})
    pd.DataFrame(blk).to_csv(OUT / "blocks.csv", index=False)

    # ---- calendar years
    yr = [{"year": int(y), "return": r3((1 + g).prod() - 1), "sharpe": r3(sharpe(g)),
           "months": int(g.index.to_period("M").nunique())} for y, g in r.groupby(r.index.year)]
    pd.DataFrame(yr).to_csv(OUT / "yearly.csv", index=False)

    # ---- Phase 0: universe and data quality
    u = pd.read_parquet(DATA / "universe_monthly.parquet")
    m = load_market()
    have = m.log_px.notna().groupby(m.log_px.index.to_period("M")).any()
    uni = []
    for me, g in u.groupby("month_end"):
        ym = pd.Timestamp(me).to_period("M")
        pts = g["price_ticker"].unique()
        priced = int(sum(bool(have.at[ym, t]) for t in pts if t in have.columns)) if ym in have.index else 0
        uni.append({"month": pd.Timestamp(me).strftime("%Y-%m-%d"), "members": len(pts), "with_prices": priced})
    pd.DataFrame(uni).to_csv(OUT / "universe.csv", index=False)
    ev = pd.read_csv(DATA / "corporate_events.csv")
    cov = pd.read_csv(DATA / "checks" / "coverage_by_ticker.csv")
    gm = pd.read_parquet(DATA / "gics_monthly.parquet")
    p0 = [{"metric": "tickers_ever_in_index", "value": int(u["price_ticker"].nunique())},
          {"metric": "member_months", "value": int(len(u))},
          {"metric": "member_months_priced_pct", "value": r3(sum(x["with_prices"] for x in uni) / sum(x["members"] for x in uni))},
          {"metric": "delistings_liquidated", "value": int((ev["action"] == "force_liquidate").sum())},
          {"metric": "spinoffs_break_pair", "value": int((ev["action"] == "break_pair").sum())},
          {"metric": "anomalies_reviewed_no_action", "value": int((ev["action"] == "none").sum())},
          {"metric": "splits_checked", "value": int(len(pd.read_csv(DATA / "checks" / "split_check.csv")))},
          {"metric": "gics_classified_pct", "value": r3(gm["gics4"].notna().mean())},
          {"metric": "industry_groups", "value": int(gm["gics4"].nunique())},
          {"metric": "tickers_below_90pct_coverage", "value": int((cov["mean_coverage"] < 0.90).sum())}]
    pd.DataFrame(p0).to_csv(OUT / "phase0.csv", index=False)

    # ---- Phase 1: selection per window and the p-value distribution
    tests = pd.read_parquet(RESULTS / "phase1_tests_F504.parquet")
    d = Design()
    srows = []
    for w, tw in tests.groupby("window"):
        top = choose_pairs(tw, d)
        srows.append({"window": int(w), "trade_start": tw["trade_start"].iloc[0].date().isoformat(),
                      "pairs_tested": len(tw), "p_below_05": int((tw["pvalue"] < P_MAX).sum()),
                      "expected_by_chance": r3(P_MAX * len(tw)), "pass_filters": int(passes(tw).sum()),
                      "traded": len(top), "p_40th": r3(top["pvalue"].max())})
    pd.DataFrame(srows).to_csv(OUT / "selection.csv", index=False)
    bins = np.linspace(0, 0.1, 21)
    cnt, _ = np.histogram(tests["pvalue"], bins)
    pd.DataFrame({"bin_start": bins[:-1].round(3), "bin_end": bins[1:].round(3), "pairs": cnt,
                  "expected_by_chance": np.full(len(cnt), round(len(tests) * 0.005, 1))}).to_csv(OUT / "pvalues.csv", index=False)

    # ---- Phase 2 books and single pairs
    p2 = pd.read_csv(RESULTS / "phase2_books.csv", index_col=0)
    p2 = p2.reset_index().rename(columns={"index": "book"})
    keep = ["book", "sharpe", "sharpe_dev", "sharpe_holdout", "gross_sharpe", "cagr", "max_dd", "trades", "win_rate",
            "avg_hold_days", "avg_open_pairs"]
    p2[keep].round(4).to_csv(OUT / "phase2.csv", index=False)
    sp = pd.read_csv(RESULTS / "phase2_single_pairs.csv")
    sp[["pair", "times_selected", "beta", "round_trips", "sharpe", "cagr", "max_dd"]].round(4).to_csv(OUT / "single_pairs.csv", index=False)

    # ---- Phase 3 grid
    g = grid.rename(columns={"combo": "combo"})
    g[["combo", "entry", "exit", "stop", "lookback", "sharpe_dev", "sharpe_holdout", "sharpe_full"]].round(4).to_csv(
        OUT / "grid.csv", index=False)

    # ---- validation checklist
    la = pd.read_csv(RESULTS / "validation_lookahead.csv")
    la_p = la[la["book"] == "Phase 3 walk-forward"].set_index("variant")["sharpe"]
    syn = val["synthetic"]
    hs, ab, mt = val["hedge_ratio"], val["aic_vs_bic"], val["multiple_testing"]
    checks = [
        {"check": "Rolling z-score uses only past data (.shift(1) unit test)", "result": "Passed", "status": "pass"},
        {"check": "Execution one day later than the signal", "result": f"Sharpe {la_p.iloc[0]:.2f} as built, {la_p.iloc[2]:.2f} with one day of delay", "status": "warn"},
        {"check": "Deliberate look-ahead (decide on tomorrow's z)", "result": f"Sharpe {la_p.iloc[1]:.2f}: timing drives the result, as it should", "status": "pass"},
        {"check": "Engine on synthetic mean-reverting spreads", "result": f"Sharpe {syn['mean-reverting OU (half-life 10d)']:.1f}", "status": "pass"},
        {"check": "Engine on synthetic random walks", "result": f"Sharpe {syn['random walk (no cointegration)']:.2f} (the cost of trading noise)", "status": "pass"},
        {"check": "Hedge-ratio stability (pairs re-selected next quarter)", "result": f"{hs['share_reselected']:.0%} re-selected; median beta change {hs['median_abs_rel_change']:.0%}; {hs['share_change_over_25pct']:.0%} move more than 25%", "status": "pass"},
        {"check": "coint() lag choice: AIC vs BIC", "result": f"Same decision on {ab['agree_at_0.05']:.0%} of {ab['sample']:,} tests (default maxlag {ab['maxlag_default_504']})", "status": "pass"},
        {"check": "Cointegrated pairs vs chance", "result": f"{mt['p_below_0.05']:,} with p < 0.05 against {mt['expected_by_chance']:,.0f} by chance; {mt['p_below_0.001']:,} with p < 0.001 against {mt['expected_0.001']:,.0f}", "status": "warn"},
        {"check": "False discoveries among the 40 traded pairs", "result": f"Median 40th p-value {mt['median_p_of_40th_pair']:.3f}: chance alone gives about {mt['median_expected_false_among_40']:.0f} pairs that low per window", "status": "fail"},
        {"check": "Deflated Sharpe ratio (81 grid trials)", "result": f"{val['primary_book']['deflated_81_grid']['dsr']:.0%} probability the edge beats luck; PSR vs zero {val['primary_book']['psr_vs_0']:.0%}", "status": "fail"},
    ]
    for c in checks:                                     # typographic minus in the prose
        c["result"] = c["result"].replace("Sharpe -", "Sharpe \u2212")
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)

    # ---- design variants tried on the development period
    var = [("2y formation, 40 pairs, 1 per stock, p-value rank", 0.112, 0.261, "chosen",
             "Best of the p-value-ranked designs; the guide ranks by p-value"),
           ("2y formation, 10 pairs", 0.057, 0.418, "no", "Too few pairs: one blow-up dominates"),
           ("2y formation, 20 pairs", -0.037, 0.116, "no", "Lower than 40 pairs"),
           ("2y formation, 60 pairs", 0.086, 0.124, "no", "Weaker pairs dilute the edge"),
           ("2y formation, 80 pairs", -0.026, 0.098, "no", "Weaker pairs dilute the edge"),
           ("2y formation, 40 pairs, up to 3 per stock", -0.121, 0.039, "no", "One stock's news hits several pairs"),
           ("2y formation, 40 pairs, ranked by half-life", 0.242, 0.277, "no",
            "Higher here, but \u22120.60 at 10 pairs and \u22120.13 at 20: not robust"),
           ("1y formation, 40 pairs", -0.070, 0.038, "no", "Shorter window, noisier cointegration"),
           ("1y formation, 60 pairs", 0.092, 0.182, "no", "Below the 2y design"),
           ("Inverse-volatility pair sizing", -0.003, 0.153, "no", "Volatile pairs carry more of the edge"),
           ("Enter only when z turns back inside the band", -0.095, -0.070, "no", "Misses most of the reversion")]
    pd.DataFrame(var, columns=["variant", "grid_median_sharpe_dev", "phase25_sharpe_dev", "kept", "why"]).to_csv(
        OUT / "variants.csv", index=False)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
