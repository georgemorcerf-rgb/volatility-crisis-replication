"""Repeat the robustness checks with the HistGBM WITHOUT controls.

Here "gbm" always means HistGBM with the HAR block only (and +N, +N+lambda2).
Thresholds 80/85/90, six networks, zone, year, economic value and Texas.
Usage:  python 19_robustness_no_controls.py   (after 17_grid.py)
"""
from importlib import import_module
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

a = import_module("12_evaluation")
d = import_module("07_panel")
g = import_module("16_network")
r = import_module("13_robustness")
tx = import_module("14_texas")
v = import_module("18_economic_value")
_grid = import_module("17_grid")
gbm_no_controls = _grid.gbm_no_controls
_models = import_module("09_models")
HAR, L2, MODELS, PAIRS, NB, logit, persistence = _models.HAR, _models.L2, _models.MODELS, _models.PAIRS, _models.NB, _models.logit, _models.persistence


M = {**{k: MODELS[k] for k in ["persistence", "har", "har_nb", "har_nb_l2"]},
     "gbm": gbm_no_controls(HAR), "gbm_nb": gbm_no_controls(HAR + NB), "gbm_nb_l2": gbm_no_controls(HAR + NB + L2)}
TX_M = {"persistence": persistence, "har": logit(HAR), "gbm": gbm_no_controls(HAR)}


def run(panel, q, models, first_date):
    original = a.label_crisis
    a.label_crisis = partial(d.label_crisis, q=q)
    try:
        return a.walk_forward(panel, models=models, first_date=first_date)
    finally:
        a.label_crisis = original


def main(panel, grid, prices, panel_tx, first_date=a.TEST_START, out_dir=Path("results")):
    text = []

    def show(title, table, index_=False):
        text.append(f"\n=== {title} ===\n{table.round(5).to_string(index=index_)}")

    base = grid[["crisis", "persistence", "har", "har_nb", "har_nb_l2"]].assign(
        gbm=grid["gbm_noctrl"], gbm_nb=grid["gbm_noctrl_nb"], gbm_nb_l2=grid["gbm_noctrl_nb_l2"])

    for q in (0.80, 0.85, 0.90):
        pred = base if q == 0.85 else run(panel, q, M, first_date)
        pred.to_parquet(out_dir / f"nc_predictions_q{int(q * 100)}.parquet")
        table, comparisons = a.summarize(pred)
        show(f"q={q} | metrics | crises {pred['crisis'].mean():.1%}", table, True)
        show(f"q={q} | DM", comparisons)

    dp = d.hourly_changes(prices)
    logvol = np.log1p(d.daily_volatility(dp))
    no_persistence = {k: x for k, x in M.items() if k != "persistence"}
    rows = []
    for window, theta in product(g.WINDOWS, g.THETAS):
        print(f"\n=== window {window}, theta {theta} ===", flush=True)
        p, _ = g.with_network(panel, dp, logvol, window, theta)
        pred = a.walk_forward(p, models=no_persistence, first_date=first_date)
        losses = a.daily_losses(pred)
        for small, large in PAIRS:
            _, pv = a.dm(losses[small], losses[large])
            rows.append({"window": window, "theta": theta, "small": small, "large": large,
                           "brier_large": losses[large].mean(),
                           "gain_%": 100 * (1 - losses[large].mean() / losses[small].mean()), "p": pv})
    show("networks", pd.DataFrame(rows))

    show("by zone", r.by_group_gain(base, base.index.get_level_values("zone")))
    show("by year", r.by_group_gain(base, base.index.get_level_values("delivery_date").year))

    levels, gains = v.compute(base)
    show("economic value | REV", levels.pivot(index="model", columns="C", values="rev"), True)
    show("economic value | gains", gains)

    for q in (0.80, 0.85, 0.90):
        pred = run(panel_tx, q, TX_M, first_date)
        losses = a.daily_losses(pred)
        show(f"texas q={q} | metrics", a.metrics(pred).join(a.mcs(losses)), True)
        stat = [{"small": s, "large": c, "gain_%": 100 * (1 - losses[c].mean() / losses[s].mean()),
                "p": a.dm(losses[s], losses[c])[1]}
               for s, c in [("persistence", "har"), ("har", "gbm"), ("persistence", "gbm")]]
        show(f"texas q={q} | DM", pd.DataFrame(stat))

    output = "\n".join(text)
    (out_dir / "no_controls.txt").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    prices, macro, _ = d.load()
    price_tx = pd.read_parquet("data/raw/ood_markets/ercot_US_TX_2020_2026.parquet")
    main(pd.read_parquet("data/processed/causal_panel.parquet"),
         pd.read_parquet("results/predictions_grid.parquet"), prices,
         tx.texas_panel(d._utc(price_tx)["price_usd_mwh"], macro))
