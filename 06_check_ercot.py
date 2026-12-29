"""Check that the Texas file holds real day-ahead data. Usage: python 06_check_ercot.py"""
from pathlib import Path
import pandas as pd

p = pd.read_parquet("data/raw/ood_markets/ercot_US_TX_2020_2026.parquet")
if "timestamp_utc" in p.columns:
    p = p.set_index("timestamp_utc")
p.index = pd.to_datetime(p.index, utc=True).tz_convert("America/Chicago")
s = p["price_usd_mwh"].sort_index()
print("Columns:", list(p.columns))
print("Period:", s.index.min(), "to", s.index.max())
print("\nRecords per day (24 = hourly; 96 = 15 minutes):")
print(s.groupby(s.index.date).size().value_counts().head().to_string())
print("\nMaximum in February 2021 (storm Uri):", round(s.loc["2021-02"].max(), 2))
print("Median in 2020:", round(s.loc["2020"].median(), 2))

print("\nFiles with 'ercot' or 'DAM/RTM' in their name in data/raw:")
for f in sorted(Path("data/raw").rglob("*")):
    if f.is_file() and any(k in str(f).upper() for k in ("ERCOT", "DAMLZ", "RTMLZ")):
        print(" ", f)
