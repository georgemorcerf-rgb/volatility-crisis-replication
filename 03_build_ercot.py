import pandas as pd
from pathlib import Path

RAW_DIR = Path("data/raw/ood_markets/ercot_manual")
OUT_FILE = Path("data/raw/ood_markets/ercot_US_TX_2020_2026.parquet")

files = sorted(list(RAW_DIR.glob("*.xlsx")) + list(RAW_DIR.glob("*.csv")))
print(f"Found {len(files)} ERCOT files...")

dfs = []
for f in files:
    print(f"Reading {f.name}...")
    if f.suffix.lower() == ".csv":
        df = pd.read_csv(f)
        df = df[df["Settlement Point"] == "HB_BUSAVG"].copy()
        dfs.append(df)
    else:
        xl = pd.ExcelFile(f)
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            if "Settlement Point" in df.columns:
                df = df[df["Settlement Point"] == "HB_BUSAVG"].copy()
                dfs.append(df)

full = pd.concat(dfs, ignore_index=True)

# Build the local timestamp (CST/CDT) and convert it to UTC
hour_str = full["Hour Ending"].astype(str).str.slice(0, 2).astype(int) - 1
dt_local = pd.to_datetime(full["Delivery Date"]) + pd.to_timedelta(hour_str, unit="h")
full["timestamp_utc"] = dt_local.dt.tz_localize(
    "America/Chicago", ambiguous="NaT", nonexistent="NaT"
).dt.tz_convert("UTC")

out = (
    full.dropna(subset=["timestamp_utc"])
    .sort_values("timestamp_utc")
    .drop_duplicates(subset=["timestamp_utc"])
    [["timestamp_utc", "Settlement Point Price"]]
    .rename(columns={"Settlement Point Price": "price_usd_mwh"})
    .set_index("timestamp_utc")
)

OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
out.to_parquet(OUT_FILE)
print(f"[SAVED] {OUT_FILE} ({len(out)} hours)")
