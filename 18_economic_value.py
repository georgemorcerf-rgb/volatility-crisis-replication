"""Economic value of the alerts, using the SAME predictions as the paper.

Rule: act if P(crisis) > C. Loss = C if acting; 1 if a crisis occurs without action.
REV (Richardson) = (ref_loss - loss) / (ref_loss - perfect_loss).
Usage:  python 18_economic_value.py   (after 12_evaluation.py)
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd

tb = import_module("15_tables")
_models = import_module("09_models")
PAIRS = _models.PAIRS


COSTS = (0.05, 0.10, 0.15, 0.20, 0.30)
COMPARISONS = [("persistence", "har"), *PAIRS]


def losses(pred, c):
    y = pred["crisis"]
    act = pred.drop(columns="crisis") > c
    return act * c + (~act).mul(y, axis=0)


def interval(dif, block=7, B=5000, seed=0):
    """90% interval by moving block bootstrap of days."""
    x = np.asarray(dif, float)
    T, n = len(x), int(np.ceil(len(x) / block))
    begin = np.random.default_rng(seed).integers(0, T - block + 1, size=(B, n))
    means = x[(begin[:, :, None] + np.arange(block)).reshape(B, -1)[:, :T]].mean(axis=1)
    return tuple(np.quantile(means, [0.05, 0.95]))


def compute(pred):
    base = pred["crisis"].mean()
    levels, gains = [], []
    for c in COSTS:
        l = losses(pred, c)
        ref, perfect = min(c, base), c * base
        for m in l.columns:
            levels.append({"C": c, "model": m, "loss": l[m].mean(),
                           "rev": (ref - l[m].mean()) / (ref - perfect)})
        day = l.groupby(level="delivery_date").mean()
        for small, large in COMPARISONS:
            dif = day[small] - day[large]                  # positive: the `large` (larger) model loses less
            lo, hi = interval(dif)
            gains.append({"C": c, "small": small, "large": large, "gain": dif.mean(),
                           "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(levels), pd.DataFrame(gains)


if __name__ == "__main__":
    pred = pd.read_parquet("results/predictions.parquet")
    levels, gains = compute(pred)
    levels.to_csv("results/value_levels.csv", index=False)
    gains.to_csv("results/value_gains.csv", index=False)
    ver = levels.pivot(index="model", columns="C", values="rev").loc[pred.columns.drop("crisis")]
    tb.save("value", "l" + "r" * len(COSTS),
              "Model & " + " & ".join(f"$C={c:.2f}$" for c in COSTS),
              [[tb.LABELS[m]] + [f"{v:.3f}" for v in x] for m, x in ver.iterrows()])
    tb.save("value_gains", "rlrr", r"$C$ & Comparison & Loss reduction ($\times 10^{3}$) & 90\% CI",
              [[f"{x.C:.2f}", f"{tb.LABELS[x.small]} $\\to$ {tb.LABELS[x.large]}", f"{1000 * x.gain:.2f}",
                f"[{1000 * x.ci_low:.2f}, {1000 * x.ci_high:.2f}]"] for x in gains.itertuples()])
    text = ver.round(3).to_string() + "\n\n" + gains.round(5).to_string(index=False)
    Path("results/value.txt").write_text(text, encoding="utf-8")
    print(text)
