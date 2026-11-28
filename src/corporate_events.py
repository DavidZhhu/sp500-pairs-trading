"""
Phase 0: corporate-action events table.

Combines three sources into data/corporate_events.csv, which the backtest reads:
  1. Delistings   - every price series that stops before the end of the sample.
                    The liquidation date is the LAST DAY WITH VOLUME > 0 (vendors can pad acquired
                    names with stale zero-volume rows, e.g. CTXS after 2022-09-29).
  2. Spinoffs     - vendor "split" factors that are really spinoff adjustments (from
                    data_checks.py) plus a hand-checked list of spinoffs the vendor did not record.
  3. Anomalies    - every in-window flag from data_checks.py, labelled after manual review.

Columns: ticker, date, event_type, counterparty, action, source_note
    action: none | break_pair | force_liquidate | fix_data
    break_pair      -> backtest closes any open pair on this ticker the day BEFORE `date` and
                       pair formation only uses data from `date` onwards.
    force_liquidate -> backtest closes any open pair at the close of `date`.

Events after mid-2026 were checked by web search (Nov 2026); anything still unchecked is marked "UNVERIFIED".

Usage:  python src/corporate_events.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
SAMPLE_END = pd.Timestamp("2026-08-31")

# ---------------------------------------------------------------- 1. delistings
# ticker -> (event_type, counterparty, note)
DELISTINGS = {
    "AABA": ("fund_liquidation", "", "Altaba (ex-Yahoo) closed-end fund; liquidated 2019"),
    "ABMD": ("acquisition_delist", "JNJ", "Acquired by Johnson & Johnson, Dec 2022"),
    "AET": ("acquisition_delist", "CVS", "Acquired by CVS Health, Nov 2018"),
    "AGN": ("acquisition_delist", "ABBV", "Acquired by AbbVie, May 2020"),
    "ALXN": ("acquisition_delist", "AZN", "Acquired by AstraZeneca, Jul 2021"),
    "ANDV": ("acquisition_delist", "MPC", "Acquired by Marathon Petroleum, Oct 2018"),
    "ANSS": ("acquisition_delist", "SNPS", "Acquired by Synopsys, Jul 2025"),
    "SIVB": ("bankruptcy", "", "SVB failed Mar 2023; parent in Chapter 11, OTC series ends 2024"),
    "ATVI": ("acquisition_delist", "MSFT", "Acquired by Microsoft, Oct 2023"),
    "AVB": ("merger_delist", "EQR", "All-stock merger into Equity Residential (renamed Vivmark), closed 2026-08-17; last trade 2026-08-14 (AVB 8-K)"),
    "BBBY": ("bankruptcy", "", "Chapter 11 Apr 2023; OTC as BBBYQ until the plan took effect 2023-09-29, equity cancelled (FINRA UPC 41-23)"),
    "CMA": ("acquisition_delist", "FITB", "All-stock acquisition by Fifth Third, effective 2026-02-01; last trade 2026-01-30 (FITB 8-K/A)"),
    "BCR": ("acquisition_delist", "BDX", "Acquired by Becton Dickinson, Dec 2017"),
    "CELG": ("acquisition_delist", "BMY", "Acquired by Bristol-Myers Squibb, Nov 2019"),
    "CERN": ("acquisition_delist", "ORCL", "Acquired by Oracle, Jun 2022"),
    "CHK": ("merger_delist", "SWN", "Merged with Southwestern -> Expand Energy (EXE), Oct 2024"),
    "COL": ("acquisition_delist", "UTX", "Acquired by United Technologies, Nov 2018"),
    "CTLT": ("acquisition_delist", "Novo Holdings", "Acquired by Novo Holdings, Dec 2024"),
    "CTRA": ("acquisition_delist", "DVN", "All-stock merger into Devon Energy, completed 2026-05-07"),
    "CTXS": ("acquisition_delist", "Vista/Elliott", "Taken private, Sep 2022"),
    "CXO": ("acquisition_delist", "COP", "Acquired by ConocoPhillips, Jan 2021"),
    "DAY": ("acquisition_delist", "Thoma Bravo", "Taken private by Thoma Bravo at $70 cash, completed 2026-02-04 (DAY 8-K)"),
    "DFS": ("acquisition_delist", "COF", "Acquired by Capital One, May 2025"),
    "DISCK": ("merger_delist", "WBD", "Discovery merged with WarnerMedia -> WBD, Apr 2022"),
    "DISH": ("acquisition_delist", "SATS", "Acquired by EchoStar, Dec 2023"),
    "DRE": ("acquisition_delist", "PLD", "Acquired by Prologis, Oct 2022"),
    "EA": ("acquisition_delist", "PIF/Silver Lake/Affinity", "Taken private at $210 cash, closed after the 2026-08-04 close (Nasdaq notice)"),
    "ENDP": ("bankruptcy", "", "Chapter 11 Aug 2022; old equity cancelled 2024"),
    "ESRX": ("acquisition_delist", "CI", "Acquired by Cigna, Dec 2018"),
    "ETFC": ("acquisition_delist", "MS", "Acquired by Morgan Stanley, Oct 2020"),
    "EVHC": ("acquisition_delist", "KKR", "Taken private by KKR, Oct 2018"),
    "FL": ("acquisition_delist", "DKS", "Acquired by Dick's Sporting Goods, Sep 2025"),
    "FLIR": ("acquisition_delist", "TDY", "Acquired by Teledyne, May 2021"),
    "GGP": ("acquisition_delist", "BPY", "Acquired by Brookfield Property Partners, Aug 2018"),
    "HAR": ("acquisition_delist", "Samsung", "Acquired by Samsung, Mar 2017"),
    "HBI": ("acquisition_delist", "GIL", "Acquired by Gildan, Dec 2025"),
    "HES": ("acquisition_delist", "CVX", "Acquired by Chevron, Jul 2025"),
    "HOLX": ("acquisition_delist", "Blackstone/TPG", "Taken private at $76 cash + CVR, completed 2026-04-07"),
    "HOT": ("acquisition_delist", "MAR", "Acquired by Marriott, Sep 2016"),
    "IPG": ("acquisition_delist", "OMC", "Acquired by Omnicom, Nov 2025"),
    "JNPR": ("acquisition_delist", "HPE", "Acquired by Hewlett Packard Enterprise, Jul 2025"),
    "JWN": ("acquisition_delist", "Nordstrom family/Liverpool", "Taken private, May 2025"),
    "K": ("acquisition_delist", "Mars", "Kellanova acquired by Mars, Dec 2025"),
    "KSU": ("acquisition_delist", "CP", "Acquired by Canadian Pacific, Dec 2021"),
    "LEG": ("delist", "", "Series ends Aug 2026; cause UNVERIFIED"),
    "LLL": ("merger_delist", "HRS", "Merged with Harris -> L3Harris, Jun 2019"),
    "LLTC": ("acquisition_delist", "ADI", "Acquired by Analog Devices, Mar 2017"),
    "LM": ("acquisition_delist", "BEN", "Acquired by Franklin Resources, Jul 2020"),
    "LVLT": ("acquisition_delist", "CTL", "Acquired by CenturyLink, Nov 2017"),
    "MJN": ("acquisition_delist", "Reckitt", "Acquired by Reckitt Benckiser, Jun 2017"),
    "MNK": ("bankruptcy", "", "Chapter 11 Oct 2020; old equity cancelled 2022"),
    "MRO": ("acquisition_delist", "COP", "Acquired by ConocoPhillips, Nov 2024"),
    "MXIM": ("acquisition_delist", "ADI", "Acquired by Analog Devices, Aug 2021"),
    "NBL": ("acquisition_delist", "CVX", "Acquired by Chevron, Oct 2020"),
    "NLSN": ("acquisition_delist", "Elliott/Brookfield", "Taken private, Oct 2022"),
    "PBCT": ("acquisition_delist", "MTB", "Acquired by M&T Bank, Apr 2022"),
    "PDCO": ("acquisition_delist", "Patient Square", "Taken private, Apr 2025"),
    "PXD": ("acquisition_delist", "XOM", "Acquired by ExxonMobil, May 2024"),
    "RAI": ("acquisition_delist", "BAT", "Acquired by British American Tobacco, Jul 2017"),
    "RHT": ("acquisition_delist", "IBM", "Acquired by IBM, Jul 2019"),
    "RTN": ("merger_delist", "UTX", "Merged with United Technologies -> RTX, Apr 2020"),
    "SCG": ("acquisition_delist", "D", "Acquired by Dominion Energy, Jan 2019"),
    "SEE": ("acquisition_delist", "CD&R", "Taken private by CD&R at $42.15 cash, completed 2026-04-09"),
    "TGNA": ("acquisition_delist", "NXST", "Acquired by Nexstar for $22 cash, completed 2026-03-19 (TGNA 8-K)"),
    "SNI": ("acquisition_delist", "DISCA", "Acquired by Discovery, Mar 2018"),
    "SRCL": ("acquisition_delist", "WM", "Acquired by Waste Management, Nov 2024"),
    "STJ": ("acquisition_delist", "ABT", "Acquired by Abbott, Jan 2017"),
    "SWN": ("merger_delist", "CHK", "Merged with Chesapeake -> Expand Energy, Oct 2024"),
    "TIF": ("acquisition_delist", "LVMH", "Acquired by LVMH, Jan 2021"),
    "TSS": ("acquisition_delist", "GPN", "Acquired by Global Payments, Sep 2019"),
    "TWTR": ("acquisition_delist", "Musk", "Taken private, Oct 2022"),
    "TWX": ("acquisition_delist", "T", "Acquired by AT&T, Jun 2018"),
    "VAR": ("acquisition_delist", "Siemens Healthineers", "Acquired, Apr 2021"),
    "VIAB": ("merger_delist", "CBS", "Merged with CBS -> ViacomCBS, Dec 2019"),
    "WBA": ("acquisition_delist", "Sycamore", "Taken private by Sycamore Partners, Aug 2025"),
    "WCG": ("acquisition_delist", "CNC", "Acquired by Centene, Jan 2020"),
    "WFM": ("acquisition_delist", "AMZN", "Acquired by Amazon, Aug 2017"),
    "XEC": ("merger_delist", "COG", "Merged with Cabot -> Coterra, Oct 2021"),
    "XL": ("acquisition_delist", "AXA", "Acquired by AXA, Sep 2018"),
    "XLNX": ("acquisition_delist", "AMD", "Acquired by AMD, Feb 2022"),
}

# ---------------------------------------------------------------- 2. spinoffs
# Vendor-recorded spinoff factors (split_check.csv "spinoff-style"), labelled.
SPINOFF_LABELS = {
    ("APD", "2016-10-03"): "Versum Materials",
    ("APTV", "2017-12-05"): "Delphi Technologies",
    ("BDX", "2022-04-01"): "Embecta",
    ("BWA", "2023-07-05"): "PHINIA",
    ("CMCSA", "2026-01-05"): "Versant Media",
    ("DHR", "2023-10-02"): "Veralto",
    ("DOC", "2016-11-01"): "Quality Care Properties (from HCP)",
    ("DTE", "2021-07-01"): "DT Midstream",
    ("DXC", "2018-06-01"): "Perspecta",
    ("FBIN", "2022-12-15"): "MasterBrand",
    ("FMC", "2019-03-04"): "Livent",
    ("FTV", "2020-10-09"): "Vontier",
    ("GE", "2019-02-26"): "GE Transportation / Wabtec RMT",
    ("HON", "2016-10-03"): "AdvanSix",
    ("HON", "2018-10-01"): "Garrett Motion",
    ("HON", "2018-10-29"): "Resideo",
    ("HON", "2025-10-30"): "Solstice Advanced Materials",
    ("HON", "2026-06-29"): "Aerospace separation (UNVERIFIED)",
    ("IBM", "2021-11-04"): "Kyndryl",
    ("ILMN", "2024-06-25"): "GRAIL",
    ("IP", "2021-10-01"): "Sylvamo",
    ("J", "2024-09-30"): "Amentum",
    ("J", "2025-05-16"): "Amentum stake distribution (UNVERIFIED)",
    ("JCI", "2016-09-06"): "Adient (factor < 1: vendor quirk)",
    ("JEF", "2019-09-27"): "Spectrum Brands share distribution",
    ("JEF", "2023-01-17"): "Vitesse Energy",
    ("K", "2023-10-02"): "WK Kellogg Co",
    ("LEN", "2017-11-09"): "Class B stock dividend",
    ("LEN", "2025-01-21"): "Millrose Properties",
    ("LH", "2023-07-03"): "Fortrea",
    ("MET", "2017-08-07"): "Brighthouse Financial",
    ("MMM", "2024-04-01"): "Solventum",
    ("MRK", "2021-06-03"): "Organon",
    ("O", "2021-11-15"): "Orion Office REIT",
    ("PFE", "2020-11-17"): "Upjohn -> Viatris",
    ("SLG", "2021-01-21"): "special dividend paid in stock",
    ("SLG", "2022-01-24"): "special dividend paid in stock",
    ("SPGI", "2026-07-01"): "S&P Global Mobility (UNVERIFIED)",
    ("VFC", "2019-05-23"): "Kontoor Brands",
    ("ZBH", "2022-03-01"): "ZimVie",
}
# Spinoffs / separations the vendor did NOT flag as split factors (hand list).
MANUAL_SPINOFFS = [
    ("HWM", "2016-11-01", "Alcoa Corp separated from Arconic (old Alcoa Inc)"),
    ("YUM", "2016-11-01", "Yum China"),
    ("XRX", "2017-01-03", "Conduent"),
    ("HLT", "2017-01-04", "Park Hotels & Hilton Grand Vacations (+1:3 reverse split)"),
    ("HPE", "2017-04-03", "Enterprise Services -> DXC"),
    ("HPE", "2017-09-01", "Software -> Micro Focus"),
    ("PNR", "2018-04-30", "nVent"),
    ("DOV", "2018-05-09", "Apergy"),
    ("TNL", "2018-06-01", "Wyndham Hotels & Resorts"),
    ("LLY", "2019-03-11", "Elanco exchange offer"),
    ("DD", "2019-04-02", "Dow Inc. (from DowDuPont)"),
    ("DD", "2019-06-03", "Corteva (from DowDuPont)"),
    ("DHR", "2019-12-18", "Envista split-off"),
    ("MCK", "2020-03-10", "Change Healthcare split-off"),
    ("RTX", "2020-04-03", "Carrier and Otis (from United Technologies)"),
    ("EXC", "2022-02-02", "Constellation Energy"),
    ("T", "2022-04-08", "WarnerMedia -> WBD"),
    ("GE", "2023-01-04", "GE HealthCare"),
    ("JNJ", "2023-08-23", "Kenvue exchange offer"),
    ("GE", "2024-04-02", "GE Vernova"),
    ("WDC", "2025-02-24", "Sandisk"),
    ("FTV", "2025-06-30", "Ralliant"),
    ("DD", "2025-11-01", "Qnity Electronics"),
]

# ---------------------------------------------------------------- 3. anomaly review
# (ticker, date) -> (event_type, action, note). Reviewed against the price/volume data.
ANOMALY_LABELS = {
    ("AAL", "2020-06-04"): ("news", "none", "COVID reopening rally in airlines"),
    ("ABMD", "2022-11-01"): ("news", "none", "J&J acquisition announced (premium)"),
    ("APA", "2020-03-09"): ("market_shock", "none", "Saudi-Russia oil price war"),
    ("APP", "2024-11-07"): ("earnings", "none", "Q3 2024 earnings (pre-index lookback)"),
    ("BIIB", "2020-11-04"): ("news", "none", "Aducanumab FDA briefing documents"),
    ("CNC", "2025-07-02"): ("earnings", "none", "Withdrew 2025 guidance"),
    ("CTXS", "2022-09-30"): ("acquisition_delist", "none", "Stale rows after take-private; handled by delisting"),
    ("CZR", "2020-03-24"): ("market_shock", "none", "COVID rebound day"),
    ("DXC", "2020-03-24"): ("market_shock", "none", "COVID rebound day"),
    ("DXCM", "2024-07-26"): ("earnings", "none", "Q2 2024 guidance cut"),
    ("ECHO", "2025-06-16"): ("news", "none", "EchoStar spectrum/FCC news (pre-index)"),
    ("ECHO", "2025-08-26"): ("news", "none", "Spectrum sale to AT&T (pre-index)"),
    ("ENPH", "2020-02-19"): ("earnings", "none", "Q4 2019 earnings (pre-index)"),
    ("EPAM", "2022-02-28"): ("news", "none", "Russia invades Ukraine (large delivery base)"),
    ("FANG", "2020-03-09"): ("market_shock", "none", "Saudi-Russia oil price war"),
    ("FISV", "2025-10-29"): ("earnings", "none", "Q3 2025 guidance reset"),
    ("FRC", "2023-03-13"): ("bank_failure", "none", "Regional bank crisis"),
    ("FRC", "2023-03-20"): ("bank_failure", "none", "Regional bank crisis"),
    ("FRC", "2023-04-25"): ("bank_failure", "none", "Not a split: deposit-flight disclosure; seized 2023-05-01"),
    ("FRC", "2023-04-28"): ("bank_failure", "none", "Regional bank crisis"),
    ("GL", "2024-04-11"): ("news", "none", "Short-seller report"),
    ("HWM", "2016-11-14"): ("vendor_quirk", "none", "Zero-volume rows after Alcoa separation; prices continuous"),
    ("MRNA", "2026-08-19"): ("news", "none", "Phase 3 melanoma vaccine trial with Merck met its primary endpoint (+177%)"),
    ("MRO", "2020-03-09"): ("market_shock", "none", "Saudi-Russia oil price war"),
    ("NCLH", "2020-03-24"): ("market_shock", "none", "COVID rebound day"),
    ("NKTR", "2017-03-20"): ("news", "none", "Trial data (pre-index)"),
    ("NKTR", "2018-06-04"): ("news", "none", "ASCO trial data"),
    ("OXY", "2020-03-09"): ("market_shock", "none", "Saudi-Russia oil price war"),
    ("PCG", "2019-01-14"): ("bankruptcy_news", "none", "Not a split: announced Chapter 11 (wildfire liabilities)"),
    ("PCG", "2019-01-24"): ("news", "none", "Cal Fire clears PG&E of Tubbs fire"),
    ("PENN", "2020-03-16"): ("market_shock", "none", "COVID crash"),
    ("RHT", "2018-10-29"): ("news", "none", "IBM acquisition announced"),
}


def last_traded_dates(prices: pd.DataFrame) -> pd.Series:
    traded = prices[prices["volume"] > 100]          # token-volume vendor padding is not a trade
    return traded.groupby("ticker", observed=True)["date"].max()


def build() -> pd.DataFrame:
    prices = pd.read_parquet(DATA / "prices.parquet", columns=["date", "ticker", "volume"])
    prices["ticker"] = prices["ticker"].astype(str)
    last = last_traded_dates(prices)
    rows = []

    # 1. delistings: anything whose last traded day is > 5 business days before sample end
    ended = last[last < SAMPLE_END - pd.offsets.BDay(5)]
    for t, d in ended.items():
        etype, cp, note = DELISTINGS.get(t, ("delist", "", "Series ends early; cause UNVERIFIED"))
        rows.append((t, d, etype, cp, "force_liquidate", note))

    # 2. spinoffs
    sc = pd.read_csv(DATA / "checks" / "split_check.csv", parse_dates=["date"])
    for _, r in sc[sc["status"].str.startswith("spinoff")].iterrows():
        key = (r["ticker"], r["date"].strftime("%Y-%m-%d"))
        label = SPINOFF_LABELS.get(key, "vendor spinoff-style factor (unlabelled)")
        rows.append((r["ticker"], r["date"], "spinoff", label, "break_pair",
                     f"vendor factor {r['splits']:.4f}"))
    for t, d, label in MANUAL_SPINOFFS:
        rows.append((t, pd.Timestamp(d), "spinoff", label, "break_pair", "hand list"))

    # 3. reviewed anomalies
    an = pd.read_csv(DATA / "checks" / "anomalies.csv", parse_dates=["date"])
    for _, r in an[an["in_window"]].iterrows():
        key = (r["ticker"], r["date"].strftime("%Y-%m-%d"))
        etype, action, note = ANOMALY_LABELS.get(key, ("unreviewed", "none", r["detail"]))
        rows.append((r["ticker"], r["date"], etype, "", action, note))

    ev = pd.DataFrame(rows, columns=["ticker", "date", "event_type", "counterparty", "action", "source_note"])
    ev = ev.drop_duplicates(["ticker", "date", "event_type"]).sort_values(["ticker", "date"])
    return ev.reset_index(drop=True)


def main():
    ev = build()
    ev.to_csv(DATA / "corporate_events.csv", index=False)
    print(ev.groupby(["action", "event_type"]).size().to_string())
    unrev = ev[(ev["event_type"].isin(["unreviewed", "delist"])) | ev["source_note"].str.contains("UNVERIFIED")]
    print(f"\n{len(ev)} events -> {DATA / 'corporate_events.csv'}")
    print(f"{len(unrev)} need a human look (unreviewed / UNVERIFIED):")
    print(unrev[["ticker", "date", "event_type", "source_note"]].to_string(index=False))


if __name__ == "__main__":
    main()
