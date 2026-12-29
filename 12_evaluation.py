"""Monthly walk-forward, losses, Diebold-Mariano and Model Confidence Set.

Every table comes from the same file of predictions.
Usage:  python 12_evaluation.py
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

_panel = import_module("07_panel")
label_crisis = _panel.label_crisis
_models = import_module("09_models")
HAR, L2, MODELS, PAIRS, NB = _models.HAR, _models.L2, _models.MODELS, _models.PAIRS, _models.NB


TEST_START = "2023-01-01"


def walk_forward(panel, models=MODELS, first_date=TEST_START):
    """Re-estimate at the start of each month using only the past (crisis threshold included)."""
    dates = panel.index.get_level_values("delivery_date")
    months = pd.date_range(first_date, dates.max(), freq="MS")
    blocks = []
    for month in months:
        labelled, _ = label_crisis(panel, month - pd.Timedelta(days=1))
        full = labelled.dropna(subset=["crisis", "crisis_d1", *HAR, *NB, *L2])
        d = full.index.get_level_values("delivery_date")
        train = full[d < month]
        test = full[(d >= month) & (d < month + pd.offsets.MonthBegin(1))]
        if test.empty:
            continue
        output = test[["crisis"]].copy()
        for name, fit_predict in models.items():
            output[name] = fit_predict(train, test)      # all models are evaluated on the same rows
        blocks.append(output)
        print(month.strftime("%Y-%m"), len(train), len(test), flush=True)
    return pd.concat(blocks)


def daily_losses(pred):
    """Brier score averaged across zones for each day (the day is the unit of the tests)."""
    error = pred.drop(columns="crisis").sub(pred["crisis"], axis=0) ** 2
    return error.groupby(level="delivery_date").mean()


def metrics(pred):
    y = pred["crisis"].to_numpy()
    rows = {}
    for m in pred.columns.drop("crisis"):
        p = np.clip(pred[m].to_numpy(), 1e-6, 1 - 1e-6)
        rows[m] = {"brier": np.mean((p - y) ** 2),
                     "log_loss": -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)),
                     "auc": roc_auc_score(y, p)}
    return pd.DataFrame(rows).T


def dm(loss_small, loss_large):
    """DM test with Newey-West variance. A positive statistic means the `large` (larger) model is better."""
    d = np.asarray(loss_small) - np.asarray(loss_large)
    T = len(d)
    e = d - d.mean()
    h = int(4 * (T / 100) ** (2 / 9))
    v = e @ e / T + 2 * sum((1 - k / (h + 1)) * (e[k:] @ e[:-k]) / T for k in range(1, h + 1))
    stat = d.mean() / np.sqrt(v / T)
    return float(stat), float(2 * norm.sf(abs(stat)))


def mcs(losses: pd.DataFrame, block=7, B=5000, seed=0):
    """MCS p-values (Tmax statistic, moving block bootstrap of days)."""
    L = losses.to_numpy()
    T = len(L)
    rng = np.random.default_rng(seed)
    n = int(np.ceil(T / block))
    begin = rng.integers(0, T - block + 1, size=(B, n))
    idx = (begin[:, :, None] + np.arange(block)).reshape(B, -1)[:, :T]
    boot = np.stack([L[i].mean(axis=0) for i in idx])
    mean_ = L.mean(axis=0)
    alive, p_cum, p = list(range(L.shape[1])), 0.0, {}
    while len(alive) > 1:
        d = mean_[alive] - mean_[alive].mean()
        db = boot[:, alive] - boot[:, alive].mean(axis=1, keepdims=True) - d
        dp = np.maximum(db.std(axis=0), 1e-12)
        t = d / dp
        p_cum = max(p_cum, float(np.mean((db / dp).max(axis=1) >= t.max())))
        worst = alive.pop(int(np.argmax(t)))
        p[losses.columns[worst]] = p_cum
    p[losses.columns[alive[0]]] = 1.0
    return pd.Series(p, name="p_mcs")


def summarize(pred):
    losses = daily_losses(pred)
    table = metrics(pred).join(mcs(losses))
    comparisons = pd.DataFrame(
        [{"small": a, "large": b,
          "brier_gain_%": 100 * (1 - losses[b].mean() / losses[a].mean()),
          **dict(zip(["dm", "p"], dm(losses[a], losses[b])))} for a, b in PAIRS])
    return table, comparisons


if __name__ == "__main__":
    panel = pd.read_parquet("data/processed/causal_panel.parquet")
    pred = walk_forward(panel)
    out_dir = Path("results")
    out_dir.mkdir(exist_ok=True)
    pred.to_parquet(out_dir / "predictions.parquet")
    table, comparisons = summarize(pred)
    table.to_csv(out_dir / "metrics.csv")
    comparisons.to_csv(out_dir / "dm_tests.csv", index=False)
    print(f"\nTest: {TEST_START} onwards | rows: {len(pred)} | crises: {pred['crisis'].mean():.1%}")
    print(table.round(4).to_string())
    print()
    print(comparisons.round(4).to_string(index=False))
