"""
Phase 0: point-in-time GICS classification for every S&P 500 member.

Source: monthly snapshots of Wikipedia's "List of S&P 500 companies" (page revision as of
each month end). Each snapshot lists the members of that time with their GICS sector and
sub-industry. Sub-industry names are mapped to 4-digit industry-group codes using the GICS
hierarchy that was in force at that date (GICS changed in Sep 2018 and Mar 2023).

Per the project spec we stop at GICS4 (industry group) and never go to GICS6/GICS8.

Outputs (under ./data):
    raw/wiki_sp500/<YYYY-MM>.csv   cached Wikipedia snapshot tables
    raw/wiki_gics/<era>.csv        cached GICS hierarchy tables
    gics_monthly.parquet           (month_end, ticker, price_ticker) -> gics2/gics4, point in time
    gics_latest.csv                one row per price_ticker: its classification in its last index month
    gics_unresolved.csv            members that still need a manual classification (MANUAL_GICS)

Usage:
    python src/gics_mapping.py
"""

from __future__ import annotations

import io
import re
import time
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
SNAP_DIR = DATA / "raw" / "wiki_sp500"
HIER_DIR = DATA / "raw" / "wiki_gics"

API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "PairTradingResearch/0.1 (educational project; python-requests)"}
LIST_PAGE = "List of S&P 500 companies"
GICS_PAGE = "Global Industry Classification Standard"

# GICS structure versions: (era name, first date in force, Wikipedia revision date to read it from)
GICS_ERAS = [
    ("2016", "1900-01-01", "2017-06-30"),  # before Communication Services existed
    ("2018", "2018-09-28", "2020-06-30"),  # Telecom -> Communication Services; media/internet moved
    ("2023", "2023-03-17", "2026-08-31"),  # Real Estate split into 6010/6020, other 2023 changes
]

# If a snapshot doesn't list a ticker that month, borrow the closest snapshot that does,
# but only within this many days (Wikipedia edits can lag index changes by weeks).
MAX_SNAPSHOT_LAG_DAYS = 400

# Informal / misspelt names used on Wikipedia -> an official GICS name (any level).
# Only unambiguous ones; garbled labels (e.g. BMY as "Health Care Distributors") are left
# unmatched so that month falls back to the nearest correctly labelled snapshot.
NAME_ALIASES = {
    "MultiUtilities": "Multi-Utilities",
    "REITs": "Equity Real Estate Investment Trusts (REITs)",
    "Broadcasting & Cable TV": "Media",
    "Computer Hardware": "Technology Hardware, Storage & Peripherals",
    "Computer Storage & Peripherals": "Technology Hardware, Storage & Peripherals",
    "Construction & Farm Machinery & Heavy Trucks": "Machinery",
    "Credit Card Services": "Transaction & Payment Processing Services",
    "Data Processing & Outsources Services": "Data Processing & Outsourced Services",
    "Diversified Commercial Services": "Commercial Services & Supplies",
    "Environmental Services": "Environmental & Facilities Services",
    "IT Consulting & Services": "IT Consulting & Other Services",
    "Integrated Telecommunications Services": "Diversified Telecommunication Services",
    "Internet Retail": "Retailing",
    "Life Sciences Tolls & Services": "Life Sciences Tools & Services",
    "Life Sciences Tool & Equipment": "Life Sciences Tools & Services",
    "Life Sciences Tools & Service": "Life Sciences Tools & Services",
    "Networking Equipment": "Communications Equipment",
    "Telecommunications Equipment": "Communications Equipment",
    "Oil & Gas Refining & Marketing & Transportation": "Energy",
    "Specialty Bust Chemicals": "Specialty Chemicals",
    "Specialty Chemical": "Specialty Chemicals",
}

# Universe ticker -> symbol Wikipedia used for the same company in older snapshots
# (the S&P change-log file labels some early months with the later ticker).
WIKI_TICKER_ALIASES = {
    "KDP": ["DPS"], "CPRI": ["KORS"], "BKNG": ["PCLN"], "WELL": ["HCN"], "APTV": ["DLPH"],
    "TPR": ["COH"], "CBRE": ["CBG"], "JEF": ["LUK"], "IQV": ["Q"], "AABA": ["YHOO"],
    "WYND": ["WYN"],
}

# Filled in after web-search validation for members no Wikipedia snapshot classifies.
# ticker -> (gics_sector_code, gics_group_code, note)
MANUAL_GICS: dict[str, tuple[str, str, str]] = {
    # Wikipedia labelled it "Technology, Hardware, Software and Supplies" (not a GICS name).
    # Web-checked: Industrials / Commercial & Professional Services / Office Services & Supplies.
    "PBI": ("20", "2020", "Office Services & Supplies"),
}


# ---------------------------------------------------------------- Wikipedia helpers
def _api(params: dict, retries: int = 6) -> dict:
    """GET the MediaWiki API with backoff on rate limits / transient errors."""
    for attempt in range(retries):
        try:
            r = requests.get(API, params={**params, "format": "json", "maxlag": 5}, headers=UA, timeout=120)
            if r.status_code == 200 and r.headers.get("content-type", "").startswith("application/json"):
                j = r.json()
                if "error" not in j:
                    return j
                print(f"  API error: {j['error'].get('code')}")
            else:
                print(f"  HTTP {r.status_code}")
        except requests.RequestException as e:
            print(f"  request failed: {e!r}")
        wait = min(5 * 2 ** attempt, 120)
        print(f"  retrying in {wait}s ({attempt + 1}/{retries})")
        time.sleep(wait)
    raise RuntimeError(f"Wikipedia API kept failing for {params}")


def _revision_at(title: str, ts: str) -> dict:
    j = _api(dict(action="query", prop="revisions", titles=title, rvlimit=1,
                  rvstart=f"{ts}T23:59:59Z", rvdir="older", rvprop="ids|timestamp"))
    return next(iter(j["query"]["pages"].values()))["revisions"][0]


def _tables(revid: int) -> list[pd.DataFrame]:
    j = _api(dict(action="parse", oldid=revid, prop="text"))
    return pd.read_html(io.StringIO(j["parse"]["text"]["*"]))


def norm(s) -> str:
    """Normalise a GICS name for matching: case, '&'/'and', punctuation, whitespace."""
    s = str(s).lower().replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------- GICS hierarchy
def load_hierarchy() -> dict[str, pd.DataFrame]:
    """era -> table with sector/group/industry/sub-industry codes and names."""
    HIER_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for era, _, rev_date in GICS_ERAS:
        path = HIER_DIR / f"{era}.csv"
        if not path.exists():
            rev = _revision_at(GICS_PAGE, rev_date)
            t = max(_tables(rev["revid"]), key=len)
            t.columns = ["sector_code", "sector", "group_code", "group", "industry_code", "industry",
                         "sub_code", "sub_industry"]
            t.to_csv(path, index=False)
            time.sleep(0.5)
        t = pd.read_csv(path, dtype=str)
        t["sector_code"] = t["sector_code"].str[:2]
        t["group_code"] = t["group_code"].str.replace(r"\.0$", "", regex=True).str[:4]
        out[era] = t.dropna(subset=["group_code"])
    return out


def name_lookup(hier: pd.DataFrame) -> dict[str, str]:
    """normalised name (sub-industry, industry or industry group) -> 4-digit group code."""
    lk = {}
    for col in ["group", "industry", "sub_industry"]:  # later columns win on clashes
        for name, code in zip(hier[col], hier["group_code"]):
            if pd.notna(name):
                lk[norm(name)] = code
    return lk


def era_for(date: pd.Timestamp) -> str:
    era = GICS_ERAS[0][0]
    for name, start, _ in GICS_ERAS:
        if date >= pd.Timestamp(start):
            era = name
    return era


# ---------------------------------------------------------------- S&P 500 snapshots
def load_snapshots(month_ends: list[pd.Timestamp]) -> pd.DataFrame:
    """Long table: snapshot month, ticker, sector name, sub-industry name, revision timestamp."""
    SNAP_DIR.mkdir(parents=True, exist_ok=True)
    frames = []
    for i, me in enumerate(month_ends, 1):
        path = SNAP_DIR / f"{me:%Y-%m}.csv"
        if not path.exists():
            rev = _revision_at(LIST_PAGE, f"{me:%Y-%m-%d}")
            snap = None
            for t in _tables(rev["revid"]):
                cols = [str(c).lower() for c in t.columns]
                sym = next((c for c, l in zip(t.columns, cols) if "symbol" in l), None)
                sec = next((c for c, l in zip(t.columns, cols) if "sector" in l), None)
                sub = next((c for c, l in zip(t.columns, cols) if "sub" in l and "industry" in l), None)
                if sym is not None and sec is not None and sub is not None and len(t) > 400:
                    snap = pd.DataFrame({"ticker": t[sym].astype(str).str.strip(), "sector_name": t[sec],
                                         "sub_industry_name": t[sub], "revision_ts": rev["timestamp"]})
                    break
            if snap is None:  # broken/vandalised revision: save an empty marker, neighbours cover it
                print(f"  snapshot {me:%Y-%m}: no constituents table in revision {rev['revid']}, skipped")
                snap = pd.DataFrame(columns=["ticker", "sector_name", "sub_industry_name", "revision_ts"])
            snap.to_csv(path, index=False)
            print(f"  snapshot {i}/{len(month_ends)} {me:%Y-%m}: {len(snap)} rows (revision {rev['timestamp']})")
            time.sleep(1.5)
        snap = pd.read_csv(path, dtype=str)
        snap["snapshot_month"] = me
        frames.append(snap)
    s = pd.concat(frames, ignore_index=True)
    s["ticker"] = s["ticker"].str.replace(r"\s+", "", regex=True)
    return s


# ---------------------------------------------------------------- mapping
def resolve(snap: pd.DataFrame, hiers: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Add gics4 (industry-group code) using the era-appropriate hierarchy, falling back to other eras."""
    lookups = {era: name_lookup(h) for era, h in hiers.items()}
    group_names = {era: dict(zip(h["group_code"], h["group"])) for era, h in hiers.items()}
    sector_names = {era: dict(zip(h["sector_code"], h["sector"])) for era, h in hiers.items()}
    order = [e for e, _, _ in GICS_ERAS]

    codes, eras_used = [], []
    aliases = {norm(k): norm(v) for k, v in NAME_ALIASES.items()}
    for sub, sec, me in zip(snap["sub_industry_name"], snap["sector_name"], snap["snapshot_month"]):
        era = era_for(me)
        tries = [era] + [e for e in reversed(order) if e != era]
        key = aliases.get(norm(sub), norm(sub))
        code, used = None, None
        for e in tries:
            code = lookups[e].get(key)
            if code:
                used = e
                break
        codes.append(code)
        eras_used.append(used)
    snap = snap.assign(gics4=codes, gics_era=eras_used)
    snap["gics2"] = snap["gics4"].str[:2]
    snap["gics4_name"] = [group_names[e].get(c) if pd.notna(c) else None for c, e in zip(snap["gics4"], snap["gics_era"])]
    snap["gics2_name"] = [sector_names[e].get(c) if pd.notna(c) else None for c, e in zip(snap["gics2"], snap["gics_era"])]
    return snap


def assign_to_universe(universe: pd.DataFrame, snap: pd.DataFrame) -> pd.DataFrame:
    """
    For each (month_end, ticker) in the index: take that month's snapshot row for the ticker;
    if missing, the most recent EARLIER snapshot that has it (within MAX_SNAPSHOT_LAG_DAYS).
    Never reads a later snapshot: that would backfill future classifications into the
    point-in-time buckets. Months with no usable earlier snapshot stay unresolved.
    """
    s = snap.dropna(subset=["gics4"]).sort_values("snapshot_month")
    by_ticker = {t: g for t, g in s.groupby("ticker")}
    rows = []
    for me, t, pt in zip(universe["month_end"], universe["ticker"], universe["price_ticker"]):
        parts = [by_ticker[x] for x in [t, *WIKI_TICKER_ALIASES.get(t, [])] if x in by_ticker]
        g = pd.concat(parts) if parts else None
        rec = {"month_end": me, "ticker": t, "price_ticker": pt}
        if g is not None:
            g = g[g["snapshot_month"] <= me]   # past or same month only: no look-ahead
        if g is not None and not g.empty:
            lag = (me - g["snapshot_month"]).dt.days
            j = lag.idxmin()
            if lag[j] <= MAX_SNAPSHOT_LAG_DAYS:
                r = g.loc[j]
                rec.update(gics2=r["gics2"], gics2_name=r["gics2_name"], gics4=r["gics4"],
                           gics4_name=r["gics4_name"], sub_industry_name=r["sub_industry_name"],
                           gics_era=r["gics_era"], snapshot_month=r["snapshot_month"],
                           snapshot_lag_days=int(lag[j]), source="wikipedia")
        if "gics4" not in rec and t in MANUAL_GICS:
            s2, g4, note = MANUAL_GICS[t]
            rec.update(gics2=s2, gics4=g4, sub_industry_name=note, gics_era=era_for(me), source="manual")
        rows.append(rec)
    return smooth_blips(pd.DataFrame(rows))


def smooth_blips(gm: pd.DataFrame, max_len: int = 2) -> pd.DataFrame:
    """
    Wikipedia edits sometimes mislabel a company for a month or two (e.g. V and MA in
    2019-03). A run of <= max_len months whose neighbours on both sides agree is treated
    as an editing error and overwritten with the neighbours' classification.

    This is vendor-error cleaning (like fixing a bad tick), not company information, so
    it uses the following month to recognise the error. It never fills unresolved (NaN)
    months: those stay NaN so no later classification is backfilled into them.
    """
    gm = gm.sort_values(["price_ticker", "month_end"]).reset_index(drop=True)
    cols = ["gics2", "gics2_name", "gics4", "gics4_name", "sub_industry_name", "gics_era"]
    gm["smoothed"] = False
    for _, idx in gm.groupby("price_ticker").groups.items():
        g4 = gm.loc[idx, "gics4"]
        run_id = (g4 != g4.shift()).cumsum()
        runs = [r.index for _, r in g4.groupby(run_id)]
        for i in range(1, len(runs) - 1):
            prev, cur, nxt = runs[i - 1], runs[i], runs[i + 1]
            if (len(cur) <= max_len and pd.notna(gm.at[cur[0], "gics4"])
                    and pd.notna(gm.at[prev[-1], "gics4"])
                    and gm.at[prev[-1], "gics4"] == gm.at[nxt[0], "gics4"]):
                gm.loc[cur, cols] = gm.loc[[prev[-1]] * len(cur), cols].to_numpy()
                gm.loc[cur, "smoothed"] = True
    return gm


def main():
    universe = pd.read_parquet(DATA / "universe_monthly.parquet")
    month_ends = sorted(universe["month_end"].unique())

    print("Loading GICS hierarchies ...")
    hiers = load_hierarchy()
    print(f"Loading {len(month_ends)} monthly Wikipedia snapshots (cached after first run) ...")
    snap = resolve(load_snapshots(month_ends), hiers)

    bad = snap[snap["gics4"].isna()][["sub_industry_name", "sector_name"]].value_counts()
    if len(bad):
        print(f"\n{bad.sum()} snapshot rows with an unrecognised sub-industry name:")
        print(bad.head(20).to_string())

    gm = assign_to_universe(universe, snap)
    # names for manual rows
    for era, h in hiers.items():
        gn, sn = dict(zip(h["group_code"], h["group"])), dict(zip(h["sector_code"], h["sector"]))
        m = (gm["source"] == "manual") & (gm["gics_era"] == era)
        gm.loc[m, "gics4_name"] = gm.loc[m, "gics4"].map(gn)
        gm.loc[m, "gics2_name"] = gm.loc[m, "gics2"].map(sn)
    gm.to_parquet(DATA / "gics_monthly.parquet", index=False)

    latest = (gm.dropna(subset=["gics4"]).sort_values("month_end")
                .groupby("price_ticker").tail(1).set_index("price_ticker")
                [["ticker", "month_end", "gics2", "gics2_name", "gics4", "gics4_name", "sub_industry_name", "source"]])
    latest.sort_index().to_csv(DATA / "gics_latest.csv")

    unres = (gm[gm["gics4"].isna()].groupby("ticker")["month_end"]
               .agg(first_month="min", last_month="max", months="count").sort_values("months", ascending=False))
    unres.to_csv(DATA / "gics_unresolved.csv")

    n = len(gm)
    print(f"\nClassified {gm['gics4'].notna().sum():,}/{n:,} member-months ({gm['gics4'].notna().mean():.2%})")
    print(f"Same-month snapshot: {(gm['snapshot_lag_days'] <= 31).mean():.1%} of member-months")
    print(f"{len(unres)} tickers unresolved → data/gics_unresolved.csv")
    changed = gm.dropna(subset=["gics4"]).groupby("price_ticker")["gics4"].nunique()
    print(f"{(changed > 1).sum()} price tickers changed industry group during the window (point-in-time matters)")


if __name__ == "__main__":
    main()
