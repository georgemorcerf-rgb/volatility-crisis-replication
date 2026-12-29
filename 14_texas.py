"""Robustness in Texas (ERCOT, day-ahead, hub HB_BUSAVG).

There is a single market: neighbours and lambda2 are NOT tested. It only tests whether
HAR remains a good benchmark outside Europe.
Usage:  python 14_texas.py
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

a = import_module("12_evaluation")
d = import_module("07_panel")
r = import_module("13_robustness")
_models = import_module("09_models")
HAR, gbm, logit, persistence = _models.HAR, _models.gbm, _models.logit, _models.persistence


TX_TZ = "America/Chicago"
TX_MODELS = {"persistence": persistence, "har": logit(HAR), "gbm": gbm(HAR)}
TX_PAIRS = [("persistence", "har"), ("har", "gbm")]


def texas_panel(price: pd.Series, macro: pd.DataFrame | None, last_date=d.SAMPLE_END):
    h = d._utc(price.to_frame("p"))["p"].resample("1h").mean()
    h = h["2019-12-31":]
    dp = h.diff()
    day = dp.index.tz_convert(TX_TZ).tz_localize(None).normalize()
    g = dp.groupby(day)
    vol = g.std().where(g.count() >= d.MIN_HOURS)
    vol = vol.reindex(pd.date_range("2020-01-01", last_date, freq="D"))
    past = np.log1p(vol).shift(1)
    p = pd.DataFrame({"vol": vol, "vol_d1": past,
                      "vol_d7": past.rolling(7, min_periods=6).mean(),
                      "vol_d30": past.rolling(30, min_periods=24).mean()})
    for c in ["nb_d1", "lambda2", "d_lambda2"]:
        p[c] = 0.0                      # these do not exist with one market; no model here uses them
    if macro is not None:
        m = d.available_macro(macro, vol.index)
        for c in m.columns:
            p[c] = m[c].to_numpy()
    p.index = pd.MultiIndex.from_product([p.index, ["TX"]], names=["delivery_date", "zone"])
    return p


def evaluate(panel, first_date=a.TEST_START, out_dir=Path("results")):
    out_dir.mkdir(exist_ok=True)
    originals = a.MODELS
    rows, comparisons = [], []
    for q in (0.80, 0.85, 0.90):
        original = a.label_crisis
        a.label_crisis = r.partial(d.label_crisis, q=q)
        try:
            pred = a.walk_forward(panel, models=TX_MODELS, first_date=first_date)
        finally:
            a.label_crisis = original
        losses = a.daily_losses(pred)
        t = a.metrics(pred).join(a.mcs(losses))
        t["q"], t["crises"], t["days"] = q, pred["crisis"].mean(), len(pred)
        rows.append(t.rename_axis("model").reset_index())
        for small, large in TX_PAIRS:
            stat, p = a.dm(losses[small], losses[large])
            comparisons.append({"q": q, "small": small, "large": large,
                           "brier_gain_%": 100 * (1 - losses[large].mean() / losses[small].mean()),
                           "dm": stat, "p": p})
    assert a.MODELS is originals
    met, tes = pd.concat(rows), pd.DataFrame(comparisons)
    met.to_csv(out_dir / "texas_metrics.csv", index=False)
    tes.to_csv(out_dir / "texas_tests.csv", index=False)
    text = met.round(4).to_string(index=False) + "\n\n" + tes.round(4).to_string(index=False)
    (out_dir / "texas.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    price = pd.read_parquet("data/raw/ood_markets/ercot_US_TX_2020_2026.parquet")
    price = d._utc(price)["price_usd_mwh"]
    macro = pd.read_parquet("data/raw/macro/macro_fuels_fx_yfinance.parquet")
    evaluate(texas_panel(price, macro))
