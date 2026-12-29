"""Sensitivity to the network construction: windows of 7 and 30 days, theta 0, 0.2 and 0.4.

All combinations use the same rows as the main panel, q = 0.85.
Usage:  python 16_network.py
"""
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

a = import_module("12_evaluation")
d = import_module("07_panel")
r = import_module("13_robustness")
tb = import_module("15_tables")
_models = import_module("09_models")
MODELS, PAIRS = _models.MODELS, _models.PAIRS


WINDOWS, THETAS = (7, 30), (0.0, 0.2, 0.4)


def with_network(panel, dp, logvol, window, theta):
    """Replace only nb_d1, lambda2 and d_lambda2 in the panel."""
    before = d.NETWORK_WINDOW, d.THETA
    d.NETWORK_WINDOW, d.THETA = window, theta
    try:
        viz, lam = d.network_and_neighbours(dp, logvol)
    finally:
        d.NETWORK_WINDOW, d.THETA = before
    dates = panel.index.get_level_values("delivery_date")
    new = panel.copy()
    new["nb_d1"] = viz.stack(future_stack=True).reindex(panel.index).to_numpy()
    new["lambda2"] = lam.reindex(dates).to_numpy()
    new["d_lambda2"] = lam.diff().reindex(dates).to_numpy()
    # zone with no neighbour above theta: the signal carries no information beyond the zone itself
    isolated = new["nb_d1"].isna() & panel["nb_d1"].notna()
    new.loc[isolated, "nb_d1"] = new.loc[isolated, "vol_d1"]
    return new, isolated


def main(panel, prices, first_date=a.TEST_START, out_dir=Path("results")):
    out_dir.mkdir(exist_ok=True)
    dp = d.hourly_changes(prices)
    logvol = np.log1p(d.daily_volatility(dp))
    models = {k: v for k, v in MODELS.items() if k != "persistence"}
    rows = []
    for window, theta in product(WINDOWS, THETAS):
        print(f"\n=== window {window} days, theta {theta} ===", flush=True)
        p, isolated_rows = with_network(panel, dp, logvol, window, theta)
        pred = a.walk_forward(p, models=models, first_date=first_date)
        share = float(isolated_rows.reindex(pred.index).mean())     # test period only
        pred.to_parquet(out_dir / f"predictions_network_{window}_{int(theta * 10)}.parquet")
        losses = a.daily_losses(pred)
        for small, large in PAIRS:
            stat, pv = a.dm(losses[small], losses[large])
            cw_p = r.clark_west(pred, small, large)[1] if small.startswith("har") else np.nan
            rows.append({"window": window, "theta": theta, "small": small, "large": large,
                           "brier_small": losses[small].mean(), "brier_large": losses[large].mean(),
                           "brier_gain_%": 100 * (1 - losses[large].mean() / losses[small].mean()),
                           "dm": stat, "p": pv, "p_cw": cw_p,
                           "rows": len(pred), "isolated": share})
    t = pd.DataFrame(rows)
    t.to_csv(out_dir / "network.csv", index=False)
    text = t.round(4).to_string(index=False)
    (out_dir / "network.txt").write_text(text, encoding="utf-8")
    print("\n" + text)
    tb.save("network", "rrlrrr",
              r"Window & $\theta$ & Comparison & Brier gain (\%) & DM $p$ & CW $p$",
              [[x["window"], f"{x['theta']:.1f}", f"{tb.LABELS[x['small']]} $\\to$ {tb.LABELS[x['large']]}",
                f"{x['brier_gain_%']:.2f}", tb.p_fmt(x["p"]),
                "--" if np.isnan(x["p_cw"]) else tb.p_fmt(x["p_cw"])]
               for x in t.to_dict("records")])
    return t


if __name__ == "__main__":
    prices, _, _ = d.load()
    main(pd.read_parquet("data/processed/causal_panel.parquet"), prices)
