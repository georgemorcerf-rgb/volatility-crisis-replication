"""Crisis probability models. Each one is defined only once, here.

All of them take train and test sets and return P(crisis) for the test rows.
No class weights and no hyperparameter tuning on the test set.
"""
from importlib import import_module
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_panel = import_module("07_panel")
CLIMATE_COLS, MACRO_COLS, ZONES = _panel.CLIMATE_COLS, _panel.MACRO_COLS, _panel.ZONES


HAR = ["vol_d1", "vol_d7", "vol_d30"]
NB = ["nb_d1"]
L2 = ["lambda2", "d_lambda2"]


def _zone_dummies(df):
    z = df.index.get_level_values("zone")
    return np.column_stack([(z == n).astype(float) for n in ZONES])


def persistence(train, test):
    """Training frequency of crises, by zone and by the previous day's state."""
    t = train.dropna(subset=["crisis_d1"])
    freq = t.groupby([t.index.get_level_values("zone"), t["crisis_d1"]])["crisis"].mean()
    keys = pd.MultiIndex.from_arrays([test.index.get_level_values("zone"), test["crisis_d1"]])
    return freq.reindex(keys).fillna(t["crisis"].mean()).to_numpy()


def logit(columns_):
    def fit_predict(train, test):
        scaler = StandardScaler().fit(train[columns_])
        X = np.column_stack([scaler.transform(train[columns_]), _zone_dummies(train)])
        Z = np.column_stack([scaler.transform(test[columns_]), _zone_dummies(test)])
        m = LogisticRegression(C=100.0, max_iter=5000).fit(X, train["crisis"])
        return m.predict_proba(Z)[:, 1]
    return fit_predict


def gbm(columns_):
    def fit_predict(train, test):
        use = columns_ + [c for c in MACRO_COLS + CLIMATE_COLS if c in train.columns]
        code = {n: i for i, n in enumerate(ZONES)}
        X, Z = (d[use].assign(zone=d.index.get_level_values("zone").map(code))
                for d in (train, test))
        m = HistGradientBoostingClassifier(
            learning_rate=0.03, max_iter=300, max_leaf_nodes=15, min_samples_leaf=100,
            l2_regularization=1.0, categorical_features=["zone"],
            early_stopping=False,          # the internal validation split would draw dates out of order
            random_state=0)
        return m.fit(X, train["crisis"]).predict_proba(Z)[:, 1]
    return fit_predict


MODELS = {
    "persistence": persistence,
    "har": logit(HAR),
    "har_nb": logit(HAR + NB),
    "har_nb_l2": logit(HAR + NB + L2),
    "gbm": gbm(HAR),
    "gbm_nb": gbm(HAR + NB),
    "gbm_nb_l2": gbm(HAR + NB + L2),
}

# each pair isolates the gain from one information block: (without, with)
PAIRS = [("har", "har_nb"), ("har_nb", "har_nb_l2"),
         ("gbm", "gbm_nb"), ("gbm_nb", "gbm_nb_l2")]
