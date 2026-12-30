"""Exploratory diagnostics of Addendum 2: results by zone, and redundancy against noise in W.

Usage:  python 29_diagnostics.py   (after 07_panel.py, 21_download_load.py and 22_extensions.py)
Writes results/diagnostics.txt
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

a = import_module("12_evaluation")
d = import_module("07_panel")
e = import_module("22_extensions")
v = import_module("18_economic_value")
diag = import_module("20_final_diagnostics")
ref = import_module("24_reference_reruns")

REF = "har_cal_load"
ZONE_MODELS = ["persistence", "har", REF, REF + "_nb", "gbm_cal_load", "reg_cal_load"]
AGAINST_REF = [REF + "_nb", "gbm_cal_load", "reg_cal_load"]
LONG_WINDOW = 365
VARIANTS = {"w365": f"correlation weights, {LONG_WINDOW} days", "eq": "equal weights"}


def signal(dp, logvol, window):
    """The neighbour signal of 07_panel.py, with a window that is shorter at the start of the sample."""
    day = d._local_day(dp.index).values
    out = pd.DataFrame(np.nan, index=logvol.index, columns=d.ZONES)
    for i in range(d.NETWORK_WINDOW, len(logvol.index)):
        begin = np.searchsorted(day, np.datetime64(logvol.index[max(i - window, 0)]), "left")
        end = np.searchsorted(day, np.datetime64(logvol.index[i]), "left")            # excludes D
        C = dp.iloc[begin:end].corr(min_periods=d.MIN_HOURS_CORR).loc[d.ZONES, d.ZONES].to_numpy(copy=True)
        C = np.nan_to_num(C, nan=0.0)
        W = np.where(C > d.THETA, C, 0.0)
        np.fill_diagonal(W, 0.0)
        x = logvol.iloc[i - 1].to_numpy()                                             # D-1
        ok = ~np.isnan(x)
        weight = (W * ok).sum(axis=1)
        out.iloc[i] = np.divide(W @ np.where(ok, x, 0.0), weight,
                                out=np.full(len(d.ZONES), np.nan), where=weight > 0)
    return out


def equal_weights(logvol):
    """Mean of yesterday's log volatility over all other zones."""
    past = logvol.shift(1)
    return (-past.fillna(0)).add(past.sum(axis=1), axis=0) / (-past.notna().astype(int)).add(
        past.notna().sum(axis=1), axis=0).replace(0, np.nan)


def replace_signal(data, wide):
    """Same rows as the original signal; a zone without neighbours receives its own lag."""
    new = data.copy()
    values = wide.stack(future_stack=True).reindex(data.index)
    values = values.fillna(data["vol_d1"]).where(data["nb_d1"].notna())
    new["nb_d1"] = values.to_numpy()
    return new


def redundancy(signals, first_date):
    """R2 of each signal on the zone's own predictors, test period."""
    rows = []
    for name, data in signals.items():
        x = data[data.index.get_level_values("delivery_date") >= first_date]
        x = x.dropna(subset=["nb_d1", *e.HAR, *e.CAL, *e.LOAD])
        for zone, g in x.groupby(level="zone"):
            y = g["nb_d1"].to_numpy()
            row = {"signal": name, "zone": zone}
            for label, cols in [("r2_har", e.HAR), ("r2_har_cal_load", e.HAR + e.CAL + e.LOAD)]:
                X = np.column_stack([np.ones(len(g)), g[cols].to_numpy(dtype=float)])
                residual = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
                row[label] = 1 - residual.var() / y.var()
            rows.append(row)
    return pd.DataFrame(rows)


def zone_calibration(pred):
    return pd.concat([diag.calibration(g[["crisis", *ZONE_MODELS]]).assign(zone=z)
                      for z, g in pred.groupby(level="zone")], ignore_index=True)


def zone_value(pred):
    levels, gains = [], []
    for zone, g in pred.groupby(level="zone"):
        base = g["crisis"].mean()
        for c in v.COSTS:
            loss = v.losses(g[["crisis", *ZONE_MODELS]], c)
            constant, perfect = min(c, base), c * base
            for name in ZONE_MODELS:
                levels.append({"zone": zone, "C": c, "model": name,
                               "rev": (constant - loss[name].mean()) / (constant - perfect)})
            day = loss.groupby(level="delivery_date").mean()
            for name in AGAINST_REF:
                dif = day[REF] - day[name]                    # positive: the model loses less
                low, high = v.interval(dif)
                gains.append({"zone": zone, "C": c, "model": name, "gain_x1000": 1000 * dif.mean(),
                              "ci_low": 1000 * low, "ci_high": 1000 * high})
    levels = pd.DataFrame(levels).pivot(index=["zone", "model"], columns="C", values="rev")
    return levels.reset_index(), pd.DataFrame(gains)


def noise_tests(pred):
    pairs = []
    for base, nb in [(REF, REF + "_nb"), ("gbm_cal_load", "gbm_cal_load_nb")]:
        pairs += [(base, nb)] + [(base, f"{nb}_{s}") for s in VARIANTS]
    return e.comparisons(pred, pairs)


def main(panel, load, prices, saved, out_dir=Path("results"), first_date=a.TEST_START,
         recal_start=e.RECAL_START):
    out_dir.mkdir(exist_ok=True)
    data = e.add_features(panel, load)
    text = []

    def show(title, frame, index=False):
        text.append(f"\n=== {title} ===\n{frame.round(5).to_string(index=index)}")
        (out_dir / "diagnostics.txt").write_text("\n".join(text), encoding="utf-8")

    show("A. calibration by zone", zone_calibration(saved))
    show(f"A. calibration by zone, recalibrated from {recal_start}",
         zone_calibration(e.recalibrate(saved, recal_start)))
    levels, gains = zone_value(saved)
    show("A. relative economic value by zone", levels)
    show("A. loss reduction against the reference logit x1000, 90% CI", gains)
    count = gains.assign(better=gains["ci_low"] > 0, worse=gains["ci_high"] < 0)
    show("A. intervals excluding zero, by model and C (out of the number of zones)",
         count.groupby(["model", "C"])[["better", "worse"]].sum().reset_index())

    dp = d.hourly_changes(prices)
    logvol = np.log1p(d.daily_volatility(dp))
    check = signal(dp, logvol, d.NETWORK_WINDOW).stack(future_stack=True).reindex(data.index)
    difference = float((check - data["nb_d1"]).abs().max())
    show("check: largest difference from the 7-day signal of the panel",
         pd.DataFrame({"max_diff": [difference]}))
    assert difference < 1e-8, "prices and panel do not match: rerun 07_panel.py"

    signals = {"original (7 days)": data,
               VARIANTS["w365"]: replace_signal(data, signal(dp, logvol, LONG_WINDOW)),
               VARIANTS["eq"]: replace_signal(data, equal_weights(logvol))}
    r2 = redundancy(signals, first_date)
    show("B. redundancy: R2 of the signal on own predictors, by zone", r2)
    show("B. redundancy: average over zones",
         r2.groupby("signal", sort=False)[["r2_har", "r2_har_cal_load"]].mean().reset_index())

    pred = saved
    for short, name in VARIANTS.items():
        models = {f"{m}_{short}": e.MODELS[m] for m in (REF + "_nb", "gbm_cal_load_nb")}
        pred = ref.add_columns(pred, e.walk_forward(signals[name], 0.85, models=models,
                                                    first_date=first_date))
    show("B. noise in W: Brier and log gain over the reference of the same class", noise_tests(pred))
    print("\n".join(text))


if __name__ == "__main__":
    prices = {z: d._utc(pd.read_parquet(f"data/raw/entsoe/prices_{z}.parquet"))["price_eur_mwh"]
              for z in d.ZONES}
    main(pd.read_parquet("data/processed/causal_panel.parquet"),
         {z: d._utc(pd.read_parquet(f"data/raw/load/load_{z}.parquet"))["load_forecast_mw"] for z in d.ZONES},
         prices,
         pd.read_parquet("results/predictions_ext_q85.parquet"))
