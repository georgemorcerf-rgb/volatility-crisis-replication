"""Download the ENTSO-E day-ahead total load forecast for the 14 zones (2020-01-01 to SAMPLE_END).

Requires the ENTSOE_API_KEY environment variable (never write the key in the code).
Zones and months already saved are skipped. Usage:  python 21_download_load.py
"""
import os
import time
from importlib import import_module
from pathlib import Path

import pandas as pd

_panel = import_module("07_panel")
ZONES, TZ, SAMPLE_END = _panel.ZONES, _panel.TZ, _panel.SAMPLE_END

FOLDER = Path("data/raw/load")


def download(client, zone, begin, end, attempts=4, wait=5):
    for t in range(attempts):
        try:
            df = client.query_load_forecast(zone, start=begin.tz_localize(TZ), end=end.tz_localize(TZ))
            s = df["Forecasted Load"]
            s.index = s.index.tz_convert("UTC")
            return s.dropna()
        except Exception as e:
            # never print the exception itself: the request URL contains the API key
            status = getattr(getattr(e, "response", None), "status_code", None)
            print(f"    attempt {t + 1} failed ({begin.date()}): {type(e).__name__} HTTP {status}", flush=True)
            if status == 401:
                raise SystemExit("HTTP 401: ENTSO-E rejected the key. Check ENTSOE_API_KEY.") from None
            time.sleep(wait * (t + 1))
    return None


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
        path = FOLDER / f"load_{zone}.parquet"
        if path.exists():
            print(f"{zone:8s} already saved", flush=True)
            continue
        parts = []
        for month in months:             # each month is cached, so an interruption loses nothing
            cache = FOLDER / "cache" / f"{zone}_{month:%Y_%m}.parquet"
            if cache.exists():
                parts.append(pd.read_parquet(cache)["load_forecast_mw"])
                continue
            s = download(client, zone, month, min(month + pd.offsets.MonthBegin(1), final_end))
            if s is not None:
                cache.parent.mkdir(exist_ok=True)
                s = s.rename("load_forecast_mw").rename_axis("timestamp_utc")
                s.to_frame().to_parquet(cache)
                print(f"    {zone} {month:%Y-%m} ok", flush=True)
            parts.append(s)
        failures = [str(m.date()) for m, p in zip(months, parts) if p is None]
        if failures:                     # do not save an incomplete file
            print(f"{zone:8s} NOT saved, failed months: {failures}. Run again.", flush=True)
            continue
        s = pd.concat(parts)
        s = s[~s.index.duplicated()].sort_index()
        s.rename("load_forecast_mw").rename_axis("timestamp_utc").to_frame().to_parquet(path)
        print(f"{zone:8s} {len(s)} records", flush=True)
