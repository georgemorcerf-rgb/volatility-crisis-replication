"""Evaluation on the 2017-2019 holdout, exactly as fixed in HOLDOUT_PROTOCOL.md.

Usage:  python 27_holdout.py   (after 26_download_holdout.py)
Writes results/holdout.txt and results/predictions_holdout_q*.parquet
"""
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

a = import_module("12_evaluation")
d = import_module("07_panel")
e = import_module("22_extensions")
h = import_module("26_download_holdout")
ref = import_module("24_reference_reruns")
m = e.m

TEST_FIRST = "2017-01-01"
MARGIN = 1.0                  # per cent of Brier score (H1 and H2)
MAX_MISSING = 0.20            # load variables, share of test days
H1 = [("har_cal_load", "har_cal_load_nb"), ("gbm_cal_load", "gbm_cal_load_nb")]
H2 = [("har_cal_load_nb", "har_cal_load_nb_l2"), ("gbm_cal_load_nb", "gbm_cal_load_nb_l2")]
H3 = ("har_cal_load", "reg_cal_load")
H4 = {"CH": 1, "DK_1": 1, "ES": -1, "PT": -1}        # predicted sign of the gain


@contextmanager
def holdout_zones():
    """The main scripts read the zone list from their module; use the 13 holdout zones here."""
    before = d.ZONES, m.ZONES, e.ZONES
    d.ZONES = m.ZONES = e.ZONES = h.HOLDOUT_ZONES
    try:
        yield
    finally:
        d.ZONES, m.ZONES, e.ZONES = before


def add_features(panel, load):
    """load: series by ENTSO-E area; DE_LU is built from two areas, each on its own history."""
    parts = []
    for zone in h.HOLDOUT_ZONES:
        areas = [area for area, *_ in h.segments(zone)]
        x = pd.concat([e.load_features(load[area]) for area in areas if len(load.get(area, []))]) \
            if any(len(load.get(area, [])) for area in areas) else pd.DataFrame(columns=e.LOAD, dtype=float)
        x = x[~x.index.duplicated()]
        x.index = pd.MultiIndex.from_product([pd.DatetimeIndex(x.index), [zone]], names=panel.index.names)
        parts.append(x)
    return panel.join(e.calendar_features(panel.index)).join(pd.concat(parts).astype(float))


def interval(pred, small, large):
    """Brier gain (%) with one-sided 95% bounds from the Newey-West variance of the DM test."""
    day = a.daily_losses(pred[["crisis", small, large]])
    difference = day[small] - day[large]
    stat, _ = a.dm(day[small], day[large])
    se = abs(difference.mean() / stat) if stat else 0.0
    base = day[small].mean()
    return (100 * difference.mean() / base, 100 * (difference.mean() - 1.645 * se) / base,
            100 * (difference.mean() + 1.645 * se) / base)


def margin_tests(pred):
    rows = []
    for name, pairs in [("H1", H1), ("H2", H2)]:
        for small, large in pairs:
            gain, low, high = interval(pred, small, large)
            verdict = "confirmed" if high < MARGIN else "rejected" if low > MARGIN else "inconclusive"
            rows.append({"hypothesis": name, "small": small, "large": large, "brier_gain_%": gain,
                         "lower": low, "upper": high, "verdict": verdict})
    return pd.DataFrame(rows)


def regression_test(pred):
    row = e.comparisons(pred, [H3]).iloc[0]
    both_p = row["brier_p"] < 0.05 and row["log_p"] < 0.05
    if both_p and row["brier_gain_%"] > 0 and row["log_gain_%"] > 0:
        verdict = "confirmed"
    elif both_p and row["brier_gain_%"] < 0 and row["log_gain_%"] < 0:
        verdict = "contradicted"
    else:
        verdict = "not confirmed"
    return pd.DataFrame([{"hypothesis": "H3", **row.to_dict(), "verdict": verdict}])


def zone_tests(pred):
    zones = pred.index.get_level_values("zone")
    rows = []
    for zone, sign in H4.items():
        if not (zones == zone).any():
            rows.append({"zone": zone, "predicted_sign": sign, "verdict": "not testable"})
            continue
        row = e.comparisons(pred[zones == zone], [H1[0]]).iloc[0]
        rows.append({"zone": zone, "predicted_sign": sign, "brier_gain_%": row["brier_gain_%"],
                     "p": row["brier_p"]})
    t = pd.DataFrame(rows)
    if "p" in t:
        tested = t["p"].notna()
        t.loc[tested, "holm_p"] = ref.holm(t.loc[tested, "p"])
        for i in t.index[tested]:
            significant = t.loc[i, "holm_p"] < 0.05
            same = np.sign(t.loc[i, "brier_gain_%"]) == t.loc[i, "predicted_sign"]
            t.loc[i, "verdict"] = ("confirmed" if same else "contradicted") if significant else "not confirmed"
    return t


def common_rows(pred):
    """Amendment 1: a zone-day is evaluated only if every model has a forecast for it.

    A forecast is missing only when the regression has no training residual for a zone.
    """
    missing = pred.isna().any()
    assert set(missing[missing].index) <= {"reg_cal_load", "reg_cal_load_nb"}, "unexpected missing forecasts"
    dropped = pred[pred.isna().any(axis=1)]
    return pred.drop(dropped.index), dropped.groupby(level="zone").size()


def main(prices, load, out_dir=Path("results"), start=h.START, end=h.END, first_date=TEST_FIRST,
         quantiles=(0.85, 0.80, 0.90)):
    out_dir.mkdir(exist_ok=True)
    text = []

    def show(title, frame, index=False):
        text.append(f"\n=== {title} ===\n{frame.round(5).to_string(index=index)}")
        (out_dir / "holdout.txt").write_text("\n".join(text), encoding="utf-8")

    with holdout_zones():
        panel = d.build_panel(prices).loc[start:end]
        data = add_features(panel, load)
        dates = data.index.get_level_values("delivery_date")
        missing = data.loc[dates >= first_date, "load_level"].isna().groupby(level="zone").mean()
        excluded = sorted(missing[missing > MAX_MISSING].index)
        data.loc[data.index.get_level_values("zone").isin(excluded), e.LOAD] = np.nan
        show("availability: missing load share in the test period", missing.to_frame("share"), True)
        show("excluded zones", pd.DataFrame({"zone": excluded or ["none"]}))

        for q in quantiles:
            pred, dropped = common_rows(e.walk_forward(data, q, first_date=first_date))
            pred.to_parquet(out_dir / f"predictions_holdout_q{int(q * 100)}.parquet")
            title = f"q={q} | rows {len(pred)} | crises {pred['crisis'].mean():.3f}"
            show(f"q={q} | rows without a forecast, removed for all models", dropped.to_frame("rows"), True)
            if q == 0.85:
                show("H1 and H2", margin_tests(pred))
                show("H3", regression_test(pred))
                show("H4", zone_tests(pred))
                show("zones", ref.by_group(pred, pred.index.get_level_values("zone"), "zone"))
                show("years", ref.by_group(pred, pred.index.get_level_values("delivery_date").year, "year"))
            show(f"{title} | metrics", e.table(pred), True)
            show(f"{title} | DM", e.comparisons(pred))
    print("\n".join(text))


if __name__ == "__main__":
    prices = {z: d._utc(pd.read_parquet(h.FOLDER / f"prices_{z}.parquet"))["price_eur_mwh"]
              for z in h.HOLDOUT_ZONES}
    areas = [area for z in h.HOLDOUT_ZONES for area, *_ in h.segments(z)]
    load = {area: d._utc(pd.read_parquet(h.FOLDER / f"load_{area}.parquet"))["load_forecast_mw"]
            for area in areas}
    main(prices, load)
