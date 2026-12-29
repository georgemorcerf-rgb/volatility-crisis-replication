"""Download again only the days missing from the ENTSO-E prices.

Requires the ENTSOE_API_KEY environment variable (never write the key in the code).
Keeps a .bak copy of the original file and does not change existing values.
Usage:  python 02_complete_entsoe.py
"""
from importlib import import_module
import os
import shutil
import time
from pathlib import Path

import pandas as pd

_panel = import_module("07_panel")
MIN_HOURS, ZONES, TZ, _utc = _panel.MIN_HOURS, _panel.ZONES, _panel.TZ, _panel._utc


FOLDER = Path("data/raw/entsoe")


def incomplete_days(s: pd.Series, first_date, last_date) -> pd.DatetimeIndex:
    h = s.resample("1h").mean().dropna()
    n = h.groupby(h.index.tz_convert(TZ).tz_localize(None).normalize()).size()
    n = n.reindex(pd.date_range(first_date, last_date, freq="D"), fill_value=0)
    return n.index[n < MIN_HOURS]


def blocks(days: pd.DatetimeIndex, max_days: int = 7):
    """Group consecutive days into requests of at most `max_days` days: (start, exclusive end)."""
    output = []
    for d in days:
        one = pd.Timedelta(days=1)
        if output and d == output[-1][1] and (d - output[-1][0]).days < max_days:
            output[-1][1] = d + one
        else:
            output.append([d, d + one])
    return output


def download(client, zone, begin, last_date, attempts=4, wait=5):
    for t in range(attempts):
        try:
            s = client.query_day_ahead_prices(zone, start=begin.tz_localize(TZ),
                                               end=last_date.tz_localize(TZ))
            s.index = s.index.tz_convert("UTC")
            return s.dropna()
        except Exception as e:
            print(f"    attempt {t + 1} failed ({begin.date()}): {type(e).__name__}")
            time.sleep(wait * (t + 1))
    return None


def complete(client, zone, pasta=FOLDER, wait=5):
    path = pasta / f"prices_{zone}.parquet"
    current = _utc(pd.read_parquet(path))["price_eur_mwh"].dropna()
    local = current.index.tz_convert(TZ).tz_localize(None).normalize()
    first_date, last_date = pd.Timestamp("2020-01-01"), local.max()
    missing_days = incomplete_days(current, first_date, last_date)
    if len(missing_days) == 0:
        return 0, 0
    parts = [current]
    for begin, f in blocks(missing_days):
        one = pd.Timedelta(days=1)          # margin to catch isolated hours at the edges
        new = download(client, zone, begin - one, f + one, wait=wait)
        if new is not None:
            parts.append(new)
        time.sleep(min(wait, 1))
    merged = pd.concat(parts)
    merged = merged[~merged.index.duplicated(keep="first")].sort_index()
    if len(merged) > len(current):
        backup = path.with_suffix(".parquet.bak")
        if not backup.exists():
            shutil.copy2(path, backup)
        merged.rename("price_eur_mwh").rename_axis("timestamp_utc").to_frame().to_parquet(path)
    return len(missing_days), len(incomplete_days(merged, first_date, last_date))


if __name__ == "__main__":
    from entsoe import EntsoePandasClient

    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        raise SystemExit("Set the ENTSOE_API_KEY environment variable before running.")
    client = EntsoePandasClient(api_key=key)
    for zone in ZONES:
        before, after = complete(client, zone)
        print(f"{zone:8s} incomplete days: {before} -> {after}")
