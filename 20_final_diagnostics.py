"""Supplementary diagnostics: missing data, dropped rows, calibration,
economic-value intervals and library versions.

Usage:  python 20_final_diagnostics.py   (after 17_grid.py)
Writes results/diagnostico_final.txt
"""
from importlib import import_module
import platform
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

a = import_module("12_evaluation")
d = import_module("07_panel")
v = import_module("18_economic_value")


def missing_data(panel, first_date):
    cols = [c for c in d.MACRO_COLS + d.CLIMATE_COLS if c in panel.columns]
    dates = panel.index.get_level_values("delivery_date")
    overall = pd.DataFrame({"full_sample": panel[cols].isna().mean(),
                          "before_test": panel[dates < first_date][cols].isna().mean(),
                          "test": panel[dates >= first_date][cols].isna().mean(),
                          "first_date": [dates[panel[c].notna().to_numpy()].min().date() for c in cols]},
                         index=cols)
    zone = panel[cols].isna().groupby(level="zone").mean()
    return overall, zone


def calibration(pred, bins=10):
    """Mean predicted probability, observed frequency and reliability term (Murphy)."""
    y = pred["crisis"]
    rows = []
    for m in pred.columns.drop("crisis"):
        p = pred[m]
        bin = np.minimum((p * bins).astype(int), bins - 1)
        g = pd.DataFrame({"p": p, "y": y}).groupby(bin).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
        rows.append({"model": m, "mean_predicted": p.mean(), "observed_freq": y.mean(),
                       "reliability": float((g["n"] * (g["p"] - g["y"]) ** 2).sum() / g["n"].sum())})
    return pd.DataFrame(rows)


def value_against_har(pred):
    """Loss reduction (x1000) of each model relative to the HAR logit, with 90% CI."""
    rows = []
    for c in v.COSTS:
        day = v.losses(pred, c).groupby(level="delivery_date").mean()
        for m in day.columns.drop("har"):
            dif = day["har"] - day[m]                      # positive: the model loses less than HAR
            lo, hi = v.interval(dif)
            rows.append({"C": c, "model": m, "gain_x1000": 1000 * dif.mean(),
                           "ci_low": 1000 * lo, "ci_high": 1000 * hi})
    return pd.DataFrame(rows)


def main(panel, grid, first_date=a.TEST_START, out_dir=Path("results")):
    text = [f"python {platform.python_version()}"]
    text += [f"{p} {version(p)}" for p in ["numpy", "pandas", "scipy", "scikit-learn"]]
    overall, zone = missing_data(panel, pd.Timestamp(first_date))
    dates = panel.index.get_level_values("delivery_date")
    test = panel[dates >= first_date]
    dropped = test[~test.index.isin(grid.index)]
    nulls = dropped[["vol", "vol_d1", "vol_d7", "vol_d30", "nb_d1", "lambda2", "d_lambda2"]].isna().sum()
    for title, t in [("controls: missing share", overall.round(4)),
                      ("controls: missing share by zone", zone.round(4).T),
                      ("test rows dropped by zone",
                       dropped.groupby(level="zone").size().rename("n").to_frame()),
                      ("missing column in dropped rows", nulls.rename("n").to_frame()),
                      ("calibration (europe, q=0.85)", calibration(grid).round(5)),
                      ("economic value against HAR", value_against_har(grid).round(3))]:
        text.append(f"\n=== {title} ===\n{t.to_string()}")
    text.insert(5, f"\ntest rows in panel: {len(test)} | evaluated: {len(grid)}")
    output = "\n".join(text)
    (out_dir / "final_diagnostics.txt").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main(pd.read_parquet("data/processed/causal_panel.parquet"),
         pd.read_parquet("results/predictions_grid.parquet"))
