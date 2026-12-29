"""Download prices and load forecasts for the holdout (2015-01-06 to 2019-12-31). No evaluation here.

Read HOLDOUT_PROTOCOL.md first and publish it before running this script.
Requires the ENTSOE_API_KEY environment variable (never write the key in the code).
Each month is cached, so an interrupted run can be repeated. Usage:  python 26_download_holdout.py
"""
import os
import time
from importlib import import_module
from pathlib import Path

import pandas as pd

_panel = import_module("07_panel")
TZ = _panel.TZ

FOLDER = Path("data/raw/holdout")
HOLDOUT_ZONES = [z for z in _panel.ZONES if z != "AT"]
START, END = "2015-01-06", "2019-12-31"
SPLIT = "2018-10-01"                      # first delivery day of the DE_LU bidding zone


def segments(zone):
    """(ENTSO-E area, first day, exclusive end) needed for a zone."""
    after = pd.Timestamp(END) + pd.Timedelta(days=1)
    if zone == "DE_LU":
        return [("DE_AT_LU", pd.Timestamp(START), pd.Timestamp(SPLIT)), ("DE_LU", pd.Timestamp(SPLIT), after)]
    return [(zone, pd.Timestamp(START), after)]


def chunks(first, after):
    """Monthly requests within [first, after)."""
    cuts = [first, *pd.date_range(first + pd.Timedelta(days=1), after - pd.Timedelta(days=1), freq="MS"), after]
    return list(zip(cuts[:-1], cuts[1:]))


def request(client, kind, area, begin, end, attempts=4, wait=5):
    """Returns a series (empty if ENTSO-E has no data) or None if every attempt failed."""
    for t in range(attempts):
        try:
            a, b = begin.tz_localize(TZ), end.tz_localize(TZ)
            if kind == "prices":
                s = client.query_day_ahead_prices(area, start=a, end=b)
            else:
                s = client.query_load_forecast(area, start=a, end=b)["Forecasted Load"]
            s.index = s.index.tz_convert("UTC")
            return s[(s.index >= a) & (s.index < b)].dropna()
        except Exception as e:
            if type(e).__name__ == "NoMatchingDataError":
                return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
            # never print the exception itself: the request URL contains the API key
            status = getattr(getattr(e, "response", None), "status_code", None)
            print(f"    attempt {t + 1} failed ({area} {begin.date()}): {type(e).__name__} HTTP {status}", flush=True)
            if status == 401:
                raise SystemExit("HTTP 401: ENTSO-E rejected the key. Check ENTSOE_API_KEY.") from None
            time.sleep(wait * (t + 1))
    return None


def fetch(client, kind, area, first, after, folder=FOLDER, wait=5):
    """Download one area month by month, with cache. None if any month failed."""
    parts, failures = [], []
    for begin, end in chunks(first, after):
        cache = folder / "cache" / f"{kind}_{area}_{begin:%Y_%m}.parquet"
        if cache.exists():
            parts.append(pd.read_parquet(cache)["value"])
            continue
        s = request(client, kind, area, begin, end, wait=wait)
        if s is None:
            failures.append(str(begin.date()))
            continue
        cache.parent.mkdir(parents=True, exist_ok=True)
        s = s.rename("value").rename_axis("timestamp_utc")
        s.to_frame().to_parquet(cache)
        print(f"    {kind} {area} {begin:%Y-%m} {'ok' if len(s) else 'no data'}", flush=True)
        parts.append(s)
    if failures:
        print(f"{kind} {area}: NOT saved, failed months: {failures}. Run again.", flush=True)
        return None
    s = pd.concat(parts)
    return s[~s.index.duplicated()].sort_index()


def save(series, column, path):
    series.rename(column).rename_axis("timestamp_utc").to_frame().to_parquet(path)
    print(f"{path.name:28s} {len(series)} records", flush=True)


if __name__ == "__main__":
    from entsoe import EntsoePandasClient

    key = os.getenv("ENTSOE_API_KEY")
    if not key:
        raise SystemExit("Set the ENTSOE_API_KEY environment variable before running.")
    client = EntsoePandasClient(api_key=key)
    FOLDER.mkdir(parents=True, exist_ok=True)
    for zone in HOLDOUT_ZONES:
        path = FOLDER / f"prices_{zone}.parquet"
        if not path.exists():
            parts = [fetch(client, "prices", *seg) for seg in segments(zone)]
            if all(p is not None for p in parts):
                save(pd.concat(parts).sort_index(), "price_eur_mwh", path)
        for area, first, after in segments(zone):          # load is kept by area (see the protocol)
            path = FOLDER / f"load_{area}.parquet"
            if not path.exists():
                s = fetch(client, "load", area, first, after)
                if s is not None:
                    save(s, "load_forecast_mw", path)
