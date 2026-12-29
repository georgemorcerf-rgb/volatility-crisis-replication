"""Causal panel to predict volatility crises in the European day-ahead market.

Forecast origin: day D-1, before 11:00 CET (before the auction for day D).
Target: volatility of day-ahead prices on delivery day D (CET/CEST calendar).

Information allowed:
  prices   delivery up to D-1 (published on D-2)
  macro    last close dated <= D-2
  weather  observed on D-CLIMA_LAG (NASA POWER publishes with a delay)

No backward filling. Gaps remain NaN.
All joins are on (delivery date, zone), never on position.

Usage:  python 07_panel.py       (reads data/raw, writes data/processed)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ZONES = ["AT", "BE", "CH", "CZ", "DE_LU", "DK_1", "ES",
       "FR", "IT_NORD", "NL", "NO_2", "PL", "PT", "SE_3"]
TZ = "Europe/Brussels"          # the auction delivery day is defined in CET/CEST
MIN_HOURS = 22                  # minimum number of valid hourly changes in a day
NETWORK_WINDOW = 7                # days (~168 h)
MIN_HOURS_CORR = 120
THETA = 0.20
MACRO_LAG = 2
MACRO_MAX_AGE = 7              # days; older closes are considered stale
CLIMATE_LAG = 7                   # conservative; confirm the latency of each variable
SAMPLE_END = "2026-11-30"      # fixed date, so results are reproducible
MACRO_COLS = ["brent_usd", "henry_hub_usd", "ttf_eur",
              "eu_ets_proxy", "eur_usd", "vix_index"]
# solar irradiance (ALLSKY) left out: it is published months late and would not exist at the forecast date
CLIMATE_COLS = ["T2M", "WS50M", "PRECTOTCORR", "RH2M", "PS", "T2MDEW"]


def _local_day(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_convert(TZ).tz_localize(None).normalize()


def _utc(df):
    df = df.copy()
    if "timestamp_utc" in getattr(df, "columns", []):
        df = df.set_index("timestamp_utc")
    df.index = pd.to_datetime(df.index, utc=True)
    return df[~df.index.duplicated(keep="first")].sort_index()


def hourly_changes(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Hourly price changes in EUR/MWh (15-minute prices become hourly means). No filling."""
    still_missing = sorted(set(ZONES) - set(prices))
    if still_missing:
        raise ValueError(f"Zones without prices: {still_missing}")
    h = pd.concat({n: _utc(prices[n]).resample("1h").mean() for n in ZONES}, axis=1)
    h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq="1h"))
    return h[ZONES].diff()


def daily_volatility(dp: pd.DataFrame) -> pd.DataFrame:
    g = dp.groupby(_local_day(dp.index))
    vol = g.std().where(g.count() >= MIN_HOURS)
    calendar = pd.date_range(vol.index.min(), vol.index.max(), freq="D")
    return vol.reindex(calendar)[ZONES]


def lambda2(W: np.ndarray) -> float:
    """Algebraic connectivity of the normalised Laplacian (isolated node => 0)."""
    degree = W.sum(axis=1)
    inv = np.divide(1.0, np.sqrt(degree), out=np.zeros_like(degree), where=degree > 0)
    L = np.diag((degree > 0).astype(float)) - inv[:, None] * W * inv[None, :]
    return float(max(np.linalg.eigvalsh(L)[1], 0.0))


def network_and_neighbours(dp: pd.DataFrame, logvol: pd.DataFrame):
    """For each D, a single network (data up to D-1) gives both lambda2 and the neighbour signal."""
    dates = logvol.index
    day = _local_day(dp.index).values
    viz = pd.DataFrame(np.nan, index=dates, columns=ZONES)
    lam = pd.Series(np.nan, index=dates)
    for i in range(NETWORK_WINDOW, len(dates)):
        begin = np.searchsorted(day, np.datetime64(dates[i - NETWORK_WINDOW]), "left")
        last_date = np.searchsorted(day, np.datetime64(dates[i]), "left")   # excludes D
        window = dp.iloc[begin:last_date]
        C = window.corr(min_periods=MIN_HOURS_CORR).loc[ZONES, ZONES].to_numpy(copy=True)
        C = np.nan_to_num(C, nan=0.0)
        W = np.where(C > THETA, C, 0.0)
        np.fill_diagonal(W, 0.0)
        if (window.count() >= MIN_HOURS_CORR).all():
            lam.iloc[i] = lambda2(W)
        v = logvol.iloc[i - 1].to_numpy()                             # volatility of D-1
        ok = ~np.isnan(v)
        weight = (W * ok).sum(axis=1)
        total = W @ np.where(ok, v, 0.0)
        viz.iloc[i] = np.divide(total, weight, out=np.full(len(ZONES), np.nan), where=weight > 0)
    return viz, lam


def available_macro(macro: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Last close observed with date <= D-2, column by column."""
    m = _utc(macro)
    m.index = m.index.tz_localize(None).normalize()
    cutoff = dates - pd.Timedelta(days=MACRO_LAG)
    out = pd.DataFrame(index=dates)
    for c in [c for c in MACRO_COLS if c in m.columns]:
        s = m[c].dropna()
        pos = s.index.searchsorted(cutoff, side="right") - 1
        values = np.full(len(dates), np.nan)
        has = pos >= 0
        age = (cutoff[has] - s.index[pos[has]]).days
        values[has] = np.where(age <= MACRO_MAX_AGE, s.to_numpy()[pos[has]], np.nan)
        out[c] = values
    return out


def available_climate(climate: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily mean (all 24 hours, not only 00 UTC) of day D-CLIMA_LAG."""
    c = _utc(climate)
    c = c[[x for x in CLIMATE_COLS if x in c.columns]].replace(-999, np.nan)
    g = c.groupby(_local_day(c.index))
    daily = g.mean().where(g.count() >= 20)
    out = daily.reindex(dates - pd.Timedelta(days=CLIMATE_LAG))
    out.index = dates
    return out


def build_panel(prices, macro=None, climate=None) -> pd.DataFrame:
    """One row per (delivery date, zone). `vol` is the outcome of D; everything else is known before."""
    dp = hourly_changes(prices)
    vol = daily_volatility(dp)
    logvol = np.log1p(vol)
    past = logvol.shift(1)
    blocks = {
        "vol": vol,
        "vol_d1": past,
        "vol_d7": past.rolling(7, min_periods=6).mean(),
        "vol_d30": past.rolling(30, min_periods=24).mean(),
    }
    blocks["nb_d1"], lam = network_and_neighbours(dp, logvol)
    panel = pd.concat({k: v.stack(future_stack=True) for k, v in blocks.items()}, axis=1)
    panel.index.names = ["delivery_date", "zone"]

    dates = panel.index.get_level_values("delivery_date")
    panel["lambda2"] = lam.reindex(dates).to_numpy()
    panel["d_lambda2"] = lam.diff().reindex(dates).to_numpy()
    if macro is not None:
        m = available_macro(macro, vol.index).reindex(dates)
        for c in m.columns:
            panel[c] = m[c].to_numpy()
    if climate is not None:
        parts = []
        for zone in ZONES:
            x = available_climate(climate[zone], vol.index)
            x.index = pd.MultiIndex.from_product([x.index, [zone]], names=panel.index.names)
            parts.append(x)
        panel = panel.join(pd.concat(parts))
    return panel.sort_index()


def label_crisis(panel: pd.DataFrame, train_end, q: float = 0.85):
    """Crisis label with a zone threshold estimated only from dates <= train_end.

    In walk-forward, call it again at each origin. Returns (panel, thresholds).
    """
    dates = panel.index.get_level_values("delivery_date")
    threshold = panel.loc[dates <= pd.Timestamp(train_end), "vol"].groupby(level="zone").quantile(q)
    out = panel.copy()
    t = threshold.reindex(out.index.get_level_values("zone")).to_numpy()
    out["crisis"] = np.where(out["vol"].isna(), np.nan, (out["vol"] >= t).astype(float))
    out["crisis_d1"] = out.groupby(level="zone")["crisis"].shift(1)
    return out, threshold


def load(root: Path = Path("data/raw")):
    prices = {n: _utc(pd.read_parquet(root / "entsoe" / f"prices_{n}.parquet"))["price_eur_mwh"]
              for n in ZONES}
    macro = pd.read_parquet(root / "macro" / "macro_fuels_fx_yfinance.parquet")
    climate = {n: pd.read_parquet(root / "climate" / f"{n}_2020_2026.parquet") for n in ZONES}
    return prices, macro, climate


if __name__ == "__main__":
    panel = build_panel(*load())
    panel = panel.loc[:SAMPLE_END]
    out_dir = Path("data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(out_dir / "causal_panel.parquet")
    print(panel.shape)
    print("Missing share by column:\n", panel.isna().mean().round(3).to_string())
