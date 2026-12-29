"""Full grid: {logit, HistGBM} x {without, with controls} x {HAR, +N, +N+lambda2}.

Separates the effect of the controls from that of the model class. Europe (q = 0.85) and Texas.
Existing models are reused from results/predictions.parquet.
Usage:  python 17_grid.py   (after 12_evaluation.py)
"""
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

a = import_module("12_evaluation")
d = import_module("07_panel")
tb = import_module("15_tables")
tx = import_module("14_texas")
_models = import_module("09_models")
HAR, L2, MODELS, NB, _zone_dummies, gbm = _models.HAR, _models.L2, _models.MODELS, _models.NB, _models._zone_dummies, _models.gbm


BLOCKS = {"": HAR, "_nb": HAR + NB, "_nb_l2": HAR + NB + L2}


def logit_with_controls(columns_):
    def fit_predict(train, test):
        use = columns_ + [c for c in d.MACRO_COLS + d.CLIMATE_COLS if c in train.columns]
        imp = SimpleImputer(strategy="median").fit(train[use])     # past data only
        scaler = StandardScaler().fit(imp.transform(train[use]))
        X, Z = (np.column_stack([scaler.transform(imp.transform(x[use])), _zone_dummies(x)])
                for x in (train, test))
        m = LogisticRegression(C=100.0, max_iter=5000).fit(X, train["crisis"])
        return m.predict_proba(Z)[:, 1]
    return fit_predict


def gbm_no_controls(columns_):
    base = gbm(columns_)

    def fit_predict(train, test):
        dropped = d.MACRO_COLS + d.CLIMATE_COLS
        return base(train.drop(columns=dropped, errors="ignore"), test.drop(columns=dropped, errors="ignore"))
    return fit_predict


NEW_MODELS = {**{f"har_ctrl{s}": logit_with_controls(c) for s, c in BLOCKS.items()},
         **{f"gbm_noctrl{s}": gbm_no_controls(c) for s, c in BLOCKS.items()}}

LABELS = {"persistence": "Persistence"}
for key, title_ in [("har", "Logit"), ("har_ctrl", "Logit + controls"),
                      ("gbm_noctrl", "HistGBM"), ("gbm", "HistGBM + controls")]:
    for s, r in [("", ""), ("_nb", " + N"), ("_nb_l2", r" + N + $\lambda_2$")]:
        LABELS[key + s] = title_ + r

# (without, with): effect of the controls; effect of model class with the same information
PAIRS = [("har", "har_ctrl"), ("gbm_noctrl", "gbm"), ("har", "gbm_noctrl"), ("har_ctrl", "gbm"),
         ("har_nb", "har_ctrl_nb"), ("gbm_noctrl_nb", "gbm_nb"),
         ("har_ctrl", "har_ctrl_nb"), ("har_ctrl_nb", "har_ctrl_nb_l2"),
         ("gbm_noctrl", "gbm_noctrl_nb"), ("gbm_noctrl_nb", "gbm_noctrl_nb_l2")]


def summary(pred, pairs):
    losses = a.daily_losses(pred)
    met = a.metrics(pred).join(a.mcs(losses))
    comparisons = []
    for small, large in pairs:
        stat, p = a.dm(losses[small], losses[large])
        comparisons.append({"small": small, "large": large,
                       "brier_gain_%": 100 * (1 - losses[large].mean() / losses[small].mean()),
                       "dm": stat, "p": p})
    return met, pd.DataFrame(comparisons)


def europe(panel, base, first_date=a.TEST_START):
    new = a.walk_forward(panel, models=NEW_MODELS, first_date=first_date)
    assert new.index.equals(base.index) and new["crisis"].equals(base["crisis"]), "different samples"
    return base.join(new.drop(columns="crisis"))


def texas(panel, first_date=a.TEST_START):
    models = {**tx.TX_MODELS, "har_ctrl": logit_with_controls(HAR), "gbm_noctrl": gbm_no_controls(HAR)}
    return a.walk_forward(panel, models=models, first_date=first_date)


def save(name, met, comparisons, out_dir):
    met.to_csv(out_dir / f"grid_{name}_metrics.csv")
    comparisons.to_csv(out_dir / f"grid_{name}_tests.csv", index=False)
    tb.save(f"grid_{name}", "lrrrr", "Model & Brier & Log loss & AUC & MCS $p$",
              [[LABELS[i], f"{x.brier:.4f}", f"{x.log_loss:.4f}", f"{x.auc:.4f}", tb.p_fmt(x.p_mcs)]
               for i, x in met.iterrows()])
    tb.save(f"grid_{name}_dm", "lrrr", r"Comparison & Brier gain (\%) & DM & $p$",
              [[f"{LABELS[x['small']]} $\\to$ {LABELS[x['large']]}", f"{x['brier_gain_%']:.2f}",
                f"{x['dm']:.2f}", tb.p_fmt(x["p"])] for x in comparisons.to_dict("records")])
    return (f"=== {name} ===\n{met.round(4).to_string()}\n\n"
            f"{comparisons.round(4).to_string(index=False)}\n")


def main(panel, base, panel_tx, first_date=a.TEST_START, out_dir=Path("results")):
    pred = europe(panel, base, first_date)
    pred.to_parquet(out_dir / "predictions_grid.parquet")
    text = save("europe", *summary(pred, PAIRS), out_dir)
    pt = texas(panel_tx, first_date)
    pt.to_parquet(out_dir / "predictions_grid_texas.parquet")
    text += "\n" + save("texas", *summary(pt, PAIRS[:4]), out_dir)
    (out_dir / "grid.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    price = pd.read_parquet("data/raw/ood_markets/ercot_US_TX_2020_2026.parquet")
    macro = pd.read_parquet("data/raw/macro/macro_fuels_fx_yfinance.parquet")
    main(pd.read_parquet("data/processed/causal_panel.parquet"),
         pd.read_parquet("results/predictions.parquet"),
         tx.texas_panel(d._utc(price)["price_usd_mwh"], macro))
