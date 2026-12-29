"""Re-runs the robustness analyses with calendar and load in every model (Addendum 1 of the protocol).

Controls, network constructions, zones, years, Clark-West, economic value, calibration and Texas.
Usage:  python 24_reference_reruns.py   (after 22_extensions.py)
Writes results/reference.txt
"""
from importlib import import_module
from itertools import product
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

e = import_module("22_extensions")
a = import_module("12_evaluation")
d = import_module("07_panel")
r = import_module("13_robustness")
tx = import_module("14_texas")
net = import_module("16_network")
grid = import_module("17_grid")
v = import_module("18_economic_value")
diag = import_module("20_final_diagnostics")
m = e.m

HAR, NB, L2, CAL, LOAD = m.HAR, m.NB, m.L2, e.CAL, e.LOAD
BASE = HAR + CAL + LOAD
REF = "har_cal_load"
BLOCKS = {"": BASE, "_nb": BASE + NB, "_nb_l2": BASE + NB + L2}
# m.gbm adds the controls when they are in the data; the logit imputes them with past medians
CONTROL_MODELS = {**{f"logit_ctrl{s}": grid.logit_with_controls(c) for s, c in BLOCKS.items()},
                  **{f"gbm_ctrl{s}": m.gbm(c) for s, c in BLOCKS.items()}}
CONTROL_PAIRS = [(REF, "logit_ctrl"), (REF + "_nb", "logit_ctrl_nb"),
                 ("gbm_cal_load", "gbm_ctrl"), ("gbm_cal_load_nb", "gbm_ctrl_nb"),
                 ("logit_ctrl", "gbm_ctrl"),
                 ("logit_ctrl", "logit_ctrl_nb"), ("logit_ctrl_nb", "logit_ctrl_nb_l2"),
                 ("gbm_ctrl", "gbm_ctrl_nb"), ("gbm_ctrl_nb", "gbm_ctrl_nb_l2")]
BLOCK_PAIRS = [(REF, REF + "_nb"), (REF + "_nb", REF + "_nb_l2"),
               ("gbm_cal_load", "gbm_cal_load_nb"), ("gbm_cal_load_nb", "gbm_cal_load_nb_l2"),
               ("reg_cal_load", "reg_cal_load_nb")]
NETWORK_MODELS = {**{k: e.MODELS[k] for k in dict.fromkeys(x for p in BLOCK_PAIRS for x in p)},
                  "gbm_ctrl": CONTROL_MODELS["gbm_ctrl"], "gbm_ctrl_nb": CONTROL_MODELS["gbm_ctrl_nb"]}
NETWORK_PAIRS = BLOCK_PAIRS + [("gbm_ctrl", "gbm_ctrl_nb")]
TX_MODELS = {"persistence": m.persistence, "har": m.logit(HAR), "har_cal": m.logit(HAR + CAL),
             "gbm": grid.gbm_no_controls(HAR), "gbm_cal": grid.gbm_no_controls(HAR + CAL),
             "reg": e.regression(HAR), "reg_cal": e.regression(HAR + CAL)}
TX_PAIRS = [("har_cal", "reg_cal"), ("har", "reg"), ("har", "har_cal"), ("har_cal", "gbm_cal")]


def add_columns(pred, new):
    assert new.index.equals(pred.index) and new["crisis"].equals(pred["crisis"]), "different samples"
    return pred.join(new.drop(columns="crisis"))


def holm(p):
    p = p.sort_values()
    adjusted = np.minimum(np.maximum.accumulate(p.to_numpy() * np.arange(len(p), 0, -1)), 1)
    return pd.Series(adjusted, index=p.index)


def by_group(pred, key, name):
    return pd.concat([e.comparisons(g, BLOCK_PAIRS).assign(**{name: k}) for k, g in pred.groupby(key)],
                     ignore_index=True)


def zones_with_holm(pred):
    t = by_group(pred, pred.index.get_level_values("zone"), "zone")
    signal = t[t["small"].isin([REF, "gbm_cal_load"]) & t["large"].str.endswith("_nb")]
    t.loc[signal.index, "holm_28"] = holm(signal["brier_p"])
    for _, g in signal.groupby("large"):
        t.loc[g.index, "holm_class"] = holm(g["brier_p"])
    return t


def clark_west(preds):
    return pd.DataFrame([{"q": q, "small": s, "large": c,
                          **dict(zip(["cw", "p_one_sided"], r.clark_west(p, s, c)))}
                         for q, p in preds.items()
                         for s, c in [(REF, REF + "_nb"), (REF + "_nb", REF + "_nb_l2")]])


def networks(data, base, prices, first_date):
    dp = d.hourly_changes(prices)
    logvol = np.log1p(d.daily_volatility(dp))
    rows = []
    for window, theta in product(net.WINDOWS, net.THETAS):
        print(f"\n=== window {window}, theta {theta} ===", flush=True)
        changed, isolated = net.with_network(data, dp, logvol, window, theta)
        pred = e.walk_forward(changed, 0.85, models=NETWORK_MODELS, first_date=first_date)
        pred = pred[pred.index.isin(base.index)]                  # the same test rows in every network
        difference = np.nan
        if window == d.NETWORK_WINDOW and theta == d.THETA:       # must reproduce the main forecasts
            shared = [c for c in NETWORK_MODELS if c in base.columns]
            difference = float((pred[shared] - base.loc[pred.index, shared]).abs().to_numpy().max())
        t = e.comparisons(pred, NETWORK_PAIRS)
        t["cw_p"] = [r.clark_west(pred, s, c)[1] if s.startswith("har") else np.nan
                     for s, c in NETWORK_PAIRS]
        rows.append(t.assign(window=window, theta=theta, rows=len(pred),
                             isolated=float(isolated.reindex(pred.index).mean()),
                             max_diff_main=difference))
    return pd.concat(rows, ignore_index=True)


def value(pred):
    """Relative economic value of each model and loss reduction relative to each smaller model."""
    pairs = [("persistence", REF)] + [(REF, c) for c in pred.columns.drop(["crisis", REF, "persistence"])]
    pairs += [p for p in BLOCK_PAIRS if p[0] != REF]
    base = pred["crisis"].mean()
    levels, gains = [], []
    for c in v.COSTS:
        loss = v.losses(pred, c)
        ref, perfect = min(c, base), c * base
        levels += [{"C": c, "model": k, "rev": (ref - loss[k].mean()) / (ref - perfect)} for k in loss.columns]
        day = loss.groupby(level="delivery_date").mean()
        for small, large in pairs:
            dif = day[small] - day[large]                        # positive: the second model loses less
            lo, hi = v.interval(dif)
            gains.append({"C": c, "small": small, "large": large, "gain_x1000": 1000 * dif.mean(),
                          "ci_low": 1000 * lo, "ci_high": 1000 * hi})
    levels = pd.DataFrame(levels).pivot(index="model", columns="C", values="rev")
    return levels.loc[pred.columns.drop("crisis")], pd.DataFrame(gains)


def texas(panel_tx, first_date):
    data = panel_tx.copy()
    dates = data.index.get_level_values("delivery_date")
    for i in range(1, 7):
        data[f"dow{i}"] = (dates.dayofweek == i).astype(float)
    days = pd.DatetimeIndex(sorted(holidays.country_holidays("US", years=sorted(set(dates.year)))))
    data["holiday"] = (dates.isin(days) & (dates.dayofweek != 6)).astype(float)
    angle = 2 * np.pi * dates.dayofyear / 365.25
    data["year_sin"], data["year_cos"] = np.sin(angle), np.cos(angle)
    data[LOAD] = 0.0                                   # no load forecast for Texas; no model here uses it
    return {q: e.walk_forward(data, q, models=TX_MODELS, first_date=first_date) for q in (0.85, 0.80, 0.90)}


def main(panel, load, prices, preds, panel_tx, out_dir=Path("results"), first_date=a.TEST_START,
         recal_start=e.RECAL_START):
    out_dir.mkdir(exist_ok=True)
    data = e.add_features(panel, load)
    text = []

    def show(title, frame, index=False):
        text.append(f"\n=== {title} ===\n{frame.round(5).to_string(index=index)}")
        (out_dir / "reference.txt").write_text("\n".join(text), encoding="utf-8")    # saved as it goes

    # controls
    full = {}
    for q in (0.85, 0.80, 0.90):
        full[q] = add_columns(preds[q], e.walk_forward(data, q, models=CONTROL_MODELS, first_date=first_date))
        full[q].to_parquet(out_dir / f"predictions_ref_q{int(q * 100)}.parquet")
        show(f"controls q={q} | metrics", e.table(full[q]), True)
        show(f"controls q={q} | DM", e.comparisons(full[q], CONTROL_PAIRS))
    if "eu_ets_proxy" in data.columns:
        no_krbn = e.walk_forward(data.drop(columns="eu_ets_proxy"), 0.85, models=CONTROL_MODELS,
                                 first_date=first_date)
        show("controls without KRBN | metrics", a.metrics(no_krbn), True)
        show("controls without KRBN | DM", e.comparisons(no_krbn, CONTROL_PAIRS[-4:]))

    main_q = full[0.85]
    show("Clark-West", clark_west(preds))
    show("zones", zones_with_holm(main_q))
    show("years", by_group(main_q, main_q.index.get_level_values("delivery_date").year, "year"))
    show("calibration", diag.calibration(main_q))

    levels, gains = value(main_q)
    show("economic value | REV", levels, True)
    show("economic value | loss reduction x1000, 90% CI", gains)
    levels, gains = value(e.recalibrate(preds[0.85], recal_start))
    show(f"economic value, recalibrated from {recal_start} | REV", levels, True)
    show(f"economic value, recalibrated from {recal_start} | loss reduction", gains)

    show("networks", networks(data, preds[0.85], prices, first_date))

    for q, pred in texas(panel_tx, first_date).items():
        show(f"texas q={q} | metrics | days {len(pred)} | crises {pred['crisis'].mean():.3f}",
             e.table(pred), True)
        show(f"texas q={q} | DM", e.comparisons(pred, TX_PAIRS))
    print("\n".join(text))


if __name__ == "__main__":
    prices, _, _ = d.load()
    price_tx = pd.read_parquet("data/raw/ood_markets/ercot_US_TX_2020_2026.parquet")
    main(pd.read_parquet("data/processed/causal_panel.parquet"),
         {z: d._utc(pd.read_parquet(f"data/raw/load/load_{z}.parquet"))["load_forecast_mw"] for z in d.ZONES},
         prices,
         {q: pd.read_parquet(f"results/predictions_ext_q{int(q * 100)}.parquet") for q in (0.85, 0.80, 0.90)},
         tx.texas_panel(d._utc(price_tx)["price_usd_mwh"], None))
