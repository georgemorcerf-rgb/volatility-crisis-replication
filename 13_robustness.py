"""Robustness checks, defined before seeing their results.

1) crisis threshold at the 80th and 90th percentiles   2) gain by zone and by year
3) Clark-West test (logit pairs)                       4) without the carbon proxy (KRBN)
Run after 12_evaluation.py:  python 13_robustness.py
"""
from importlib import import_module
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

a = import_module("12_evaluation")
_panel = import_module("07_panel")
label_crisis = _panel.label_crisis
_models = import_module("09_models")
PAIRS = _models.PAIRS


CW_PAIRS = [("har", "har_nb"), ("har_nb", "har_nb_l2")]


def run(panel, q=0.85, first_date=a.TEST_START):
    """Same walk-forward as 12_evaluation.py, with another crisis percentile."""
    original = a.label_crisis
    a.label_crisis = partial(label_crisis, q=q)
    try:
        return a.walk_forward(panel, first_date=first_date)
    finally:
        a.label_crisis = original


def clark_west(pred, small, large):
    """One-sided: does the larger model have predictive content? Small p = yes.

    Corrects the estimation noise of the extra parameters. The theory is for linear
    models; here, with a logit, the p-value is an approximation.
    """
    y = pred["crisis"]
    f = (y - pred[small]) ** 2 - ((y - pred[large]) ** 2 - (pred[small] - pred[large]) ** 2)
    day = f.groupby(level="delivery_date").mean()
    stat, _ = a.dm(day, np.zeros(len(day)))
    return stat, float(norm.sf(stat))


def by_group_gain(pred, key):
    """Brier gain (%) of each information block within each group."""
    rows = []
    for name, g in pred.groupby(key):
        losses = a.daily_losses(g)
        for small, large in PAIRS:
            stat, p = a.dm(losses[small], losses[large])
            rows.append({"group": name, "small": small, "large": large,
                           "brier_gain_%": 100 * (1 - losses[large].mean() / losses[small].mean()),
                           "dm": stat, "p": p})
    return pd.DataFrame(rows)


def main(panel, base, out_dir=Path("results"), first_date=a.TEST_START):
    out_dir.mkdir(exist_ok=True)
    text = []

    def show(title, table, index_=True):
        text.append(f"\n=== {title} ===\n{table.round(4).to_string(index=index_)}")

    scenarios = {"q80": (panel, 0.80), "q90": (panel, 0.90),
                "no_krbn": (panel.drop(columns="eu_ets_proxy", errors="ignore"), 0.85)}
    predictions = {"q85": base}
    for name, (p, q) in scenarios.items():
        print("running", name, flush=True)
        predictions[name] = run(p, q, first_date)
        predictions[name].to_parquet(out_dir / f"predictions_{name}.parquet")

    for name, pred in predictions.items():
        table, comparisons = a.summarize(pred)
        table.to_csv(out_dir / f"metrics_{name}.csv")
        comparisons.to_csv(out_dir / f"dm_tests_{name}.csv", index=False)
        show(f"{name} | crises {pred['crisis'].mean():.1%}", table)
        show(f"{name} | DM", comparisons, False)

    cw = pd.DataFrame([{"scenario": n, "small": s, "large": c,
                        **dict(zip(["cw", "p_one_sided"], clark_west(pred, s, c)))}
                       for n, pred in predictions.items() for s, c in CW_PAIRS])
    cw.to_csv(out_dir / "clark_west.csv", index=False)
    show("Clark-West", cw, False)

    by_group = {"zone": base.index.get_level_values("zone"),
              "year": base.index.get_level_values("delivery_date").year}
    for name, key in by_group.items():
        t = by_group_gain(base, key)
        t.to_csv(out_dir / f"by_{name}.csv", index=False)
        gain = t.pivot(index="group", columns="large", values="brier_gain_%")
        show(f"Brier gain (%) by {name}", gain)

    output = "\n".join(text)
    (out_dir / "robustness.txt").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main(pd.read_parquet("data/processed/causal_panel.parquet"),
         pd.read_parquet("results/predictions.parquet"))
