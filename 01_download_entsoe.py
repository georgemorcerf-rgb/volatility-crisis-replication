"""Download day-ahead prices for the 14 zones from ENTSO-E (2020-01-01 to 2026-11-30).

Requires the ENTSOE_API_KEY environment variable (never write the key in the code).
Usage:  python 01_download_entsoe.py ; python 02_complete_entsoe.py
"""
from importlib import import_module
import os

import pandas as pd

_complete_entsoe = import_module("02_complete_entsoe")
FOLDER, download = _complete_entsoe.FOLDER, _complete_entsoe.download
_panel = import_module("07_panel")
SAMPLE_END, ZONES = _panel.SAMPLE_END, _panel.ZONES


if __name__ == "__main__":
    from entsoe import EntsoePandasClient

    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        raise SystemExit("Set the ENTSOE_API_KEY environment variable before running.")
    client = EntsoePandasClient(api_key=key)
    FOLDER.mkdir(parents=True, exist_ok=True)
    months = pd.date_range("2020-01-01", SAMPLE_END, freq="MS")
    final_end = pd.Timestamp(SAMPLE_END) + pd.Timedelta(days=1)
    for zone in ZONES:
        parts = [download(client, zone, m, min(m + pd.offsets.MonthBegin(1), final_end)) for m in months]
        failures = sum(p is None for p in parts)
        s = pd.concat([p for p in parts if p is not None])
        s = s[~s.index.duplicated()].sort_index()
        s.rename("price_eur_mwh").rename_axis("timestamp_utc").to_frame().to_parquet(
            FOLDER / f"prices_{zone}.parquet")
        print(f"{zone:8s} {len(s)} records | months with failures: {failures}", flush=True)
