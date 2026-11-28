"""
Tables behind the visual summary (results/summary/*.csv). Reads only saved pipeline outputs.

Run after selection.py, phase2.py, phase3.py and validation.py.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backtest import perf, sharpe
from common import DATA, RESULTS, TRADING_DAYS, load_market
from selection import FORMATION, P_MAX

OUT = RESULTS / "summary"


def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in ("variants.csv", "fdr.csv", "fdr_equity.csv"):
        (OUT / old).unlink(missing_ok=True)
    p2 = pd.read_parquet(RESULTS / "phase2_returns.parquet")
    p3 = pd.read_parquet(RESULTS / "phase3_returns.parquet")["Phase 3"]
    rets = {"Phase 3 (fitted each quarter)": p3, "Phase 2.5": p2["Phase 2.5"], "Phase 2": p2["Phase 2"]}
    books2 = pd.read_csv(RESULTS / "phase2_books.csv", index_col=0)
    s3 = json.load(open(RESULTS / "phase3_summary.json"))
    val = json.load(open(RESULTS / "validation.json"))
    grid = pd.read_csv(RESULTS / "phase3_grid.csv")
    choices = pd.read_csv(RESULTS / "phase3_choices.csv")

    # ---- books
    rows = []
    for name, r in rets.items():
        s = perf(r)
        rows.append({"book": name, "sharpe": r4(s["sharpe"]), "cagr": r4(s["cagr"]), "ann_vol": r4(s["ann_vol"]),
                     "max_dd": r4(s["max_dd"]), "out_of_sample": "yes"})
    best = s3["best_fixed_in_hindsight"]
    rows.append({"book": f"Best grid setting held fixed, picked with hindsight ({best['combo']})", "sharpe": r4(best["sharpe"]),
                 "cagr": None, "ann_vol": None, "max_dd": None, "out_of_sample": "no"})
    pd.DataFrame(rows).to_csv(OUT / "books.csv", index=False)

    # ---- headline figures
    s = perf(p3)
    head = [("phase3_sharpe", s["sharpe"]), ("phase25_sharpe", sharpe(p2["Phase 2.5"])), ("phase2_sharpe", sharpe(p2["Phase 2"])),
            ("cagr", s["cagr"]), ("ann_vol", s["ann_vol"]), ("max_dd", s["max_dd"]), ("years", len(p3) / TRADING_DAYS),
            ("pairs_per_quarter", books2.loc["Phase 2.5", "pairs_per_quarter"]), ("best_hindsight", best["sharpe"]),
            ("tstat", s["sharpe"] * np.sqrt(len(p3) / TRADING_DAYS)),
            ("quarters_in_cash", books2.loc["Phase 2.5", "quarters_in_cash"])]
    nofdr_path = RESULTS / "nofdr_books.csv"
    if nofdr_path.exists():                     # comparison books without the FDR cut (nofdr_comparison.py)
        nb = pd.read_csv(nofdr_path, index_col=0)
        nr = pd.read_parquet(RESULTS / "nofdr_returns.parquet")
        head += [("nofdr_phase3_sharpe", nb.loc["Phase 3 without FDR", "sharpe"]),
                 ("nofdr_pairs_per_quarter", nb.loc["Phase 2.5 without FDR", "pairs_per_quarter"])]
        nb.reset_index().rename(columns={"index": "book"})[
            ["book", "sharpe", "gross_sharpe", "cagr", "ann_vol", "max_dd", "trades", "pairs_per_quarter", "quarters_in_cash"]
        ].round(4).to_csv(OUT / "nofdr.csv", index=False)
        eq = []
        for name in ["Phase 3 without FDR", "Phase 2.5 without FDR", "Phase 2 without FDR"]:
            c = (1 + nr[name].fillna(0)).cumprod().resample("W-FRI").last() - 1
            eq += [{"date": d.strftime("%Y-%m-%d"), "book": name, "cum_return": r4(v)} for d, v in c.items()]
        pd.DataFrame(eq).to_csv(OUT / "nofdr_equity.csv", index=False)
    sel0 = pd.read_csv(RESULTS / f"phase1_summary_F{FORMATION}.csv")
    head += [("chance_per_quarter", sel0["expected_by_chance"].mean()), ("bh_per_quarter", sel0["bh_fdr_5pct"].mean()),
             ("p05_per_quarter", sel0["p<0.05_beta>0"].mean())]
    pd.DataFrame([{"metric": k, "value": r4(v)} for k, v in head]).to_csv(OUT / "headline.csv", index=False)

    # ---- weekly cumulative return per book (long format)
    eq = []
    for name, rr in rets.items():
        c = (1 + rr.fillna(0)).cumprod().resample("W-FRI").last() - 1
        eq += [{"date": d.strftime("%Y-%m-%d"), "book": name, "cum_return": r4(v)} for d, v in c.items()]
    pd.DataFrame(eq).to_csv(OUT / "equity.csv", index=False)

    # ---- per-block returns of the Phase 3 book, with the setting fitted on the formation year
    sel = pd.read_csv(RESULTS / f"phase1_summary_F{FORMATION}.csv")
    ch = choices.set_index("window")
    blk = []
    for _, row in sel.iterrows():
        a, b = pd.Timestamp(row["trade_start"]), pd.Timestamp(row["trade_end"])
        w = int(row["window"])
        blk.append({"block": w, "start": a.date().isoformat(), "end": b.date().isoformat(),
                    "return": r4((1 + p3.loc[a:b]).prod() - 1), "params": ch.at[w, "chosen"] if w in ch.index else "",
                    "in_sample_sharpe": r4(ch.at[w, "in_sample_sharpe"]) if w in ch.index else None})
    pd.DataFrame(blk).to_csv(OUT / "blocks.csv", index=False)

    # ---- calendar years
    yr = [{"year": int(y), "return": r4((1 + g).prod() - 1), "sharpe": r4(sharpe(g)),
           "months": int(g.index.to_period("M").nunique())} for y, g in p3.groupby(p3.index.year)]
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
    gics = pd.read_csv(DATA / "gics.csv")
    p0 = [("tickers_ever_in_index", u["price_ticker"].nunique()),
          ("tickers_without_prices", len(set(u["price_ticker"]) - set(m.log_px.columns))),
          ("member_months_priced_pct", sum(x["with_prices"] for x in uni) / sum(x["members"] for x in uni)),
          ("spinoffs_break_pair", (ev["action"] == "break_pair").sum()),
          ("anomalies_reviewed", (ev["action"] == "none").sum()),
          ("splits_checked", len(pd.read_csv(DATA / "checks" / "split_check.csv"))),
          ("industry_groups", gics.loc[gics["price_ticker"].isin(m.log_px.columns), "ig_code"].nunique())]
    pd.DataFrame([{"metric": k, "value": r4(v)} for k, v in p0]).to_csv(OUT / "phase0.csv", index=False)

    # ---- Phase 1: selection per window and the p-value distribution
    sel.rename(columns={"p<0.05_beta>0": "passing", "with_half_life_filter": "with_half_life"})[
        ["window", "trade_start", "pairs_tested", "passing", "expected_by_chance", "with_half_life", "bh_fdr_5pct"]
    ].to_csv(OUT / "selection.csv", index=False)
    tests = pd.read_parquet(RESULTS / f"phase1_tests_F{FORMATION}.parquet", columns=["pvalue"])
    bins = np.linspace(0, 0.1, 21)
    cnt, _ = np.histogram(tests["pvalue"], bins)
    pd.DataFrame({"bin_start": bins[:-1].round(3), "bin_end": bins[1:].round(3), "pairs": cnt,
                  "expected_by_chance": np.full(len(cnt), round(len(tests) * 0.005, 1))}).to_csv(OUT / "pvalues.csv", index=False)

    # ---- Phase 2 books and single pairs
    b2 = books2.reset_index().rename(columns={"index": "book"})
    b2[["book", "sharpe", "gross_sharpe", "cagr", "max_dd", "trades", "win_rate", "avg_hold_days",
        "pairs_per_quarter", "quarters_in_cash"]].round(4).to_csv(OUT / "phase2.csv", index=False)
    sp = pd.read_csv(RESULTS / "phase2_single_pairs.csv")
    sp[["pair", "times_selected", "beta", "round_trips", "sharpe", "cagr", "max_dd"]].round(4).to_csv(OUT / "single_pairs.csv", index=False)

    # ---- Phase 3 grid
    grid[["combo", "entry", "exit", "stop", "lookback", "sharpe_fixed", "times_chosen"]].round(4).to_csv(OUT / "grid.csv", index=False)

    # ---- validation checklist (the guide's three checks)
    la, hs, cd = val["lookahead"], val["hedge_ratio"], val["coint_defaults"]
    checks = [
        {"check": "Look-ahead: rolling z-score uses only past data (.shift(1))",
         "result": "Passed: changing tomorrow's spread leaves today's z unchanged" if la["zscore_uses_only_past_data"] else "FAILED",
         "status": "pass" if la["zscore_uses_only_past_data"] else "fail"},
        {"check": "Look-ahead: a trade opened at the close of day t earns nothing on day t",
         "result": "Passed" if la["no_same_day_return"] else "FAILED", "status": "pass" if la["no_same_day_return"] else "fail"},
        {"check": "Hedge-ratio stability between quarters",
         "result": f"{hs['share_reselected']:.0%} of pairs are selected again next quarter; their hedge ratio moves "
                   f"{hs['median_abs_rel_change']:.0%} (median), {hs['share_change_over_25pct']:.0%} move more than 25%",
         "status": "warn" if hs["share_reselected"] < 0.25 else "pass"},
        {"check": "coint() defaults: AIC vs BIC lag choice",
         "result": f"Same decision on {cd['agree_at_0.05']:.0%} of {cd['sample']:,} tests; median lag {cd['median_lag_aic']:.0f} (AIC) "
                   f"vs {cd['median_lag_bic']:.0f} (BIC); default maximum lag {cd['maxlag_default']} on {cd['observations']} days",
         "status": "pass" if cd["agree_at_0.05"] > 0.9 else "warn"},
    ]
    pd.DataFrame(checks).to_csv(OUT / "checks.csv", index=False)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
