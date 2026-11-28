"""
Phase 0: GICS mapping for every price ticker.

Output data/gics.csv:
    price_ticker, sector_code (GICS 2-digit), sector, ig_code (GICS 4-digit industry group),
    industry_group, sub_industry, source

Notes
- The PDF calls the levels "GICS2" and "GICS4". We use the CODE LENGTHS: 2-digit sector and
  4-digit industry group. We never go deeper (6-digit industry / 8-digit sub-industry), as the PDF asks.
- Current constituents: Wikipedia "List of S&P 500 companies" (sub-industry), mapped to codes via
  the Wikipedia GICS structure table.
- Historical / delisted tickers: hand-mapped below (HISTORICAL_SUB_INDUSTRY), checked by the assistant
  from company knowledge (the "AI web-search lookup" step in the PDF).
- Everyone is mapped to the CURRENT (2023) GICS structure, so buckets are consistent across the
  10-year window (e.g. META and GOOGL are Communication Services for the whole sample, even before
  the 2018 reclassification). This is a deliberate simplification.

Usage:  python src/gics.py
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
UA = {"User-Agent": "pairs-research-script/0.1"}
SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
GICS_URL = "https://en.wikipedia.org/wiki/Global_Industry_Classification_Standard"

HISTORICAL_SUB_INDUSTRY = {
    "AABA": "Interactive Media & Services", "AAL": "Passenger Airlines", "AAP": "Automotive Retail",
    "ABMD": "Health Care Equipment", "AET": "Managed Health Care", "AGN": "Pharmaceuticals",
    "AIV": "Multi-Family Residential REITs", "ALK": "Passenger Airlines", "ALXN": "Biotechnology",
    "AMG": "Asset Management & Custody Banks", "AMTM": "Diversified Support Services",
    "AN": "Automotive Retail", "ANDV": "Oil & Gas Refining & Marketing", "ANSS": "Application Software",
    "ATVI": "Interactive Home Entertainment", "AVB": "Multi-Family Residential REITs",
    "AYI": "Electrical Components & Equipment", "BBT": "Regional Banks", "BCR": "Health Care Equipment","BBWI": "Other Specialty Retail",
    "BFH": "Consumer Finance", "BHF": "Life & Health Insurance", "BIO": "Life Sciences Tools & Services",
    "BLDR": "Building Products", "BWA": "Automotive Parts & Equipment", "CAG": "Packaged Foods & Meats",
    "CE": "Specialty Chemicals", "CELG": "Biotechnology", "CERN": "Health Care Technology",
    "CHK": "Oil & Gas Exploration & Production", "COL": "Aerospace & Defense",
    "COTY": "Personal Care Products", "CPB": "Packaged Foods & Meats",
    "CPRI": "Apparel, Accessories & Luxury Goods", "CTLT": "Pharmaceuticals",
    "CTRA": "Oil & Gas Exploration & Production", "CTVA": "Fertilizers & Agricultural Chemicals",
    "CTXS": "Application Software", "CXO": "Oil & Gas Exploration & Production", "CZR": "Casinos & Gaming",
    "DAY": "Human Resource & Employment Services", "DFS": "Consumer Finance",
    "DINO": "Oil & Gas Refining & Marketing", "DISCK": "Broadcasting", "DISH": "Cable & Satellite",
    "DRE": "Industrial REITs", "DXC": "IT Consulting & Other Services",
    "EA": "Interactive Home Entertainment", "EMN": "Diversified Chemicals", "ENDP": "Pharmaceuticals",
    "ENPH": "Semiconductor Materials & Equipment", "EPAM": "IT Consulting & Other Services",
    "EQR": "Multi-Family Residential REITs", "ESRX": "Health Care Services",
    "ETFC": "Investment Banking & Brokerage", "ETSY": "Broadline Retail", "EVHC": "Health Care Services",
    "FBIN": "Building Products", "FL": "Apparel Retail", "FLIR": "Electronic Equipment & Instruments",
    "FLR": "Construction & Engineering", "FLS": "Industrial Machinery & Supplies & Components",
    "FMC": "Fertilizers & Agricultural Chemicals", "FRC": "Regional Banks",
    "FTI": "Oil & Gas Equipment & Services", "GAP": "Apparel Retail", "GGP": "Retail REITs",
    "GT": "Tires & Rubber", "HAR": "Consumer Electronics", "HBI": "Apparel, Accessories & Luxury Goods",
    "HES": "Oil & Gas Exploration & Production", "HOG": "Motorcycle Manufacturers",
    "HOLX": "Health Care Equipment", "HOT": "Hotels, Resorts & Cruise Lines", "HP": "Oil & Gas Drilling",
    "HRB": "Specialized Consumer Services", "IPG": "Advertising",
    "IPGP": "Electronic Manufacturing Services", "JEF": "Investment Banking & Brokerage",
    "JNPR": "Communications Equipment", "JWN": "Broadline Retail", "K": "Packaged Foods & Meats",
    "KMX": "Automotive Retail", "KSS": "Broadline Retail", "KSU": "Rail Transportation",
    "KVUE": "Personal Care Products", "LEG": "Home Furnishings", "LKQ": "Distributors",
    "LLL": "Aerospace & Defense", "LLTC": "Semiconductors", "LM": "Asset Management & Custody Banks",
    "LNC": "Life & Health Insurance", "LUMN": "Alternative Carriers", "LVLT": "Alternative Carriers",
    "LW": "Packaged Foods & Meats", "M": "Broadline Retail", "MAC": "Retail REITs",
    "MAT": "Leisure Products", "MHK": "Home Furnishings", "MJN": "Packaged Foods & Meats",
    "MKTX": "Financial Exchanges & Data", "MNK": "Pharmaceuticals", "MOH": "Managed Health Care",
    "MRO": "Oil & Gas Exploration & Production", "MTCH": "Interactive Media & Services",
    "MUR": "Oil & Gas Exploration & Production", "MXIM": "Semiconductors", "NAVI": "Consumer Finance",
    "NBL": "Oil & Gas Exploration & Production", "NKTR": "Biotechnology",
    "NLSN": "Research & Consulting Services", "NOV": "Oil & Gas Equipment & Services",
    "NWL": "Housewares & Specialties", "OGN": "Pharmaceuticals",
    "OI": "Metal, Glass & Plastic Containers", "PAYC": "Human Resource & Employment Services",
    "PBCT": "Regional Banks", "PBI": "Office Services & Supplies", "PDCO": "Health Care Distributors",
    "PENN": "Casinos & Gaming", "POOL": "Distributors", "PRGO": "Pharmaceuticals",
    "PVH": "Apparel, Accessories & Luxury Goods", "PXD": "Oil & Gas Exploration & Production",
    "QRVO": "Semiconductors", "R": "Cargo Ground Transportation", "RAI": "Tobacco",
    "RHI": "Human Resource & Employment Services", "RHT": "Systems Software", "RIG": "Oil & Gas Drilling",
    "RRC": "Oil & Gas Exploration & Production", "RTN": "Aerospace & Defense", "SCG": "Multi-Utilities",
    "SEDG": "Semiconductor Materials & Equipment",
    "SEE": "Paper & Plastic Packaging Products & Materials", "SIG": "Other Specialty Retail",
    "SIVB": "Regional Banks", "SLG": "Office REITs", "SNI": "Broadcasting", "SOLS": "Specialty Chemicals",
    "SRCL": "Environmental & Facilities Services", "STJ": "Health Care Equipment",
    "SWN": "Oil & Gas Exploration & Production", "TAP": "Brewers", "TDC": "Systems Software",
    "TFX": "Health Care Equipment", "TIF": "Other Specialty Retail", "TNL": "Hotels, Resorts & Cruise Lines",
    "TRIP": "Interactive Media & Services", "TSS": "Transaction & Payment Processing Services",
    "TTD": "Application Software", "TWTR": "Interactive Media & Services", "TWX": "Movies & Entertainment",
    "UA": "Apparel, Accessories & Luxury Goods", "UAA": "Apparel, Accessories & Luxury Goods",
    "UNM": "Life & Health Insurance", "URBN": "Apparel Retail", "VAR": "Health Care Equipment",
    "VFC": "Apparel, Accessories & Luxury Goods", "VIAB": "Movies & Entertainment",
    "VNO": "Office REITs", "VNT": "Electronic Equipment & Instruments", "WBA": "Drug Retail",
    "WBD": "Movies & Entertainment", "WCG": "Managed Health Care", "WFM": "Food Retail",
    "WHR": "Household Appliances", "WU": "Transaction & Payment Processing Services",
    "XEC": "Oil & Gas Exploration & Production", "XL": "Property & Casualty Insurance",
    "XLNX": "Semiconductors", "XRAY": "Health Care Supplies",
    "XRX": "Technology Hardware, Storage & Peripherals", "ZION": "Regional Banks",
}


def _cached_table(url: str, path: Path) -> pd.DataFrame:
    if not path.exists():
        html = requests.get(url, headers=UA, timeout=30).text
        pd.read_html(io.StringIO(html))[0].to_csv(path, index=False)
    return pd.read_csv(path)


def load_structure() -> pd.DataFrame:
    g = _cached_table(GICS_URL, RAW / "wiki_gics_structure.csv")
    g.columns = ["sector_code", "sector", "ig_code", "industry_group", "ind_code", "industry",
                 "sub_code", "sub_industry"]
    return g.dropna(subset=["sub_industry"])[["sector_code", "sector", "ig_code", "industry_group", "sub_industry"]]


def build() -> pd.DataFrame:
    RAW.mkdir(parents=True, exist_ok=True)
    cur = _cached_table(SP500_URL, RAW / "wiki_sp500_current.csv")
    cur = cur.rename(columns={"Symbol": "price_ticker", "GICS Sub-Industry": "sub_industry"})
    cur = cur[["price_ticker", "sub_industry"]].assign(source="wikipedia_current")
    hist = pd.DataFrame(list(HISTORICAL_SUB_INDUSTRY.items()), columns=["price_ticker", "sub_industry"])
    hist = hist[~hist["price_ticker"].isin(cur["price_ticker"])].assign(source="hand_mapped")
    m = pd.concat([cur, hist], ignore_index=True).merge(load_structure(), on="sub_industry", how="left")

    tickers = pd.read_parquet(DATA / "prices.parquet", columns=["ticker"])["ticker"].astype(str).unique()
    out = m[m["price_ticker"].isin(tickers)].copy()
    missing = sorted(set(tickers) - set(out["price_ticker"]))
    bad = out[out["ig_code"].isna()]
    if missing or len(bad):
        raise SystemExit(f"Unmapped tickers: {missing}\nUnknown sub-industries: {bad.to_dict('records')}")
    out[["sector_code", "ig_code"]] = out[["sector_code", "ig_code"]].astype(int)
    cols = ["price_ticker", "sector_code", "sector", "ig_code", "industry_group", "sub_industry", "source"]
    return out[cols].sort_values("price_ticker").reset_index(drop=True)


def main():
    g = build()
    g.to_csv(DATA / "gics.csv", index=False)
    print(f"{len(g)} tickers mapped -> {DATA / 'gics.csv'}  ({g['source'].value_counts().to_dict()})")
    print("\nTickers per industry group (pair buckets):")
    s = g.groupby(["ig_code", "industry_group"]).size()
    print(s.to_string())
    print(f"\nPossible same-bucket pairs (all-time union): GICS2 {sum(n*(n-1)//2 for n in g.groupby('sector_code').size()):,}"
          f" | GICS4 {sum(n*(n-1)//2 for n in s):,}  vs  all {len(g)*(len(g)-1)//2:,}")


if __name__ == "__main__":
    main()
