"""Extensions fixed in EXTENSION_PROTOCOL.md: calendar, load forecast, a continuous benchmark,
log score, recalibration and reliability diagram.

Usage:  python 22_extensions.py      (after 07_panel.py and 21_download_load.py)
Writes results/extensions.txt, results/predictions_ext_q*.parquet and results/reliability.pdf
"""
from importlib import import_module
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

_panel = import_module("07_panel")
ZONES, label_crisis = _panel.ZONES, _panel.label_crisis
m = import_module("09_models")
a = import_module("12_evaluation")
gbm_no_controls = import_module("17_grid").gbm_no_controls

COUNTRY = {"AT": "AT", "BE": "BE", "CH": "CH", "CZ": "CZ", "DE_LU": "DE", "DK_1": "DK", "ES": "ES",
           "FR": "FR", "IT_NORD": "IT", "NL": "NL", "NO_2": "NO", "PL": "PL", "PT": "PT", "SE_3": "SE"}
CAL = [f"dow{i}" for i in range(1, 7)] + ["holiday", "year_sin", "year_cos"]
LOAD = ["load_level", "load_ramp"]
RECAL_START = "2024-01-01"


def calendar_features(index):
    dates = index.get_level_values("delivery_date")
    zones = index.get_level_values("zone")
    out = pd.DataFrame(index=index)
    for i in range(1, 7):                                   # Monday is the base category
        out[f"dow{i}"] = (dates.dayofweek == i).astype(float)
    holiday = np.zeros(len(index))
    years = sorted(set(dates.year))
    for zone in ZONES:
        days = pd.DatetimeIndex(sorted(holidays.country_holidays(COUNTRY[zone], years=years)))
        here = zones == zone
        holiday[here] = (dates[here].isin(days) & (dates[here].dayofweek != 6))
    out["holiday"] = holiday
    angle = 2 * np.pi * dates.dayofyear / 365.25
    out["year_sin"], out["year_cos"] = np.sin(angle), np.cos(angle)
    return out


def load_features(series):
    """series: hourly or 15-minute load forecast (UTC index) of one zone -> daily variables."""
    s = series.resample("1h").mean()
    s = s.where(s > 0)
    day = _panel._local_day(s.index)
    change = s.diff()
    level = s.groupby(day).mean().where(s.groupby(day).count() >= 22)
    ramp = change.groupby(day).std().where(change.groupby(day).count() >= 22)
    full = pd.date_range(level.index.min(), level.index.max(), freq="D")
    out = pd.DataFrame(index=full)
    for name, x in [("load_level", level.reindex(full)), ("load_ramp", ramp.reindex(full))]:
        past = x.shift(1).rolling(28, min_periods=21).mean()      # D-28 to D-1
        out[name] = np.log(x.where(x > 0) / past)
    return out


def add_features(panel, load):
    parts = []
    for zone in ZONES:
        x = load_features(load[zone])
        x.index = pd.MultiIndex.from_product([x.index, [zone]], names=panel.index.names)
        parts.append(x)
    return panel.join(calendar_features(panel.index)).join(pd.concat(parts))


def regression(columns_):
    """Linear model for log volatility; P(crisis) from each zone's training residuals."""
    def fit_predict(train, test):
        def design(d):
            dummies = m._zone_dummies(d)
            # the last column is the intercept of a market outside ZONES (Texas); it is zero in Europe
            return np.column_stack([d[columns_].to_numpy(dtype=float), dummies, 1 - dummies.sum(axis=1)])
        X, y = design(train), np.log1p(train["vol"].to_numpy())
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        residual = y - X @ beta
        mean = design(test) @ beta
        cut = np.log1p(test["tau"].to_numpy())
        zones_train = train.index.get_level_values("zone")
        zones_test = test.index.get_level_values("zone")
        p = np.empty(len(test))
        for zone in zones_test.unique():
            here = zones_test == zone
            if here.any():
                r = np.sort(residual[zones_train == zone])
                p[here] = 1 - np.searchsorted(r, cut[here] - mean[here], side="left") / len(r)
        return p
    return fit_predict


HAR, NB, L2 = m.HAR, m.NB, m.L2
MODELS = {
    "persistence": m.persistence,
    "har": m.logit(HAR),
    "har_cal": m.logit(HAR + CAL),
    "har_cal_nb": m.logit(HAR + CAL + NB),
    "har_cal_load": m.logit(HAR + CAL + LOAD),
    "har_cal_load_nb": m.logit(HAR + CAL + LOAD + NB),
    "har_cal_load_nb_l2": m.logit(HAR + CAL + LOAD + NB + L2),
    "gbm": gbm_no_controls(HAR),
    "gbm_cal_load": gbm_no_controls(HAR + CAL + LOAD),
    "gbm_cal_load_nb": gbm_no_controls(HAR + CAL + LOAD + NB),
    "gbm_cal_load_nb_l2": gbm_no_controls(HAR + CAL + LOAD + NB + L2),
    "reg_cal_load": regression(HAR + CAL + LOAD),
    "reg_cal_load_nb": regression(HAR + CAL + LOAD + NB),
}
PAIRS = [("har", "har_cal"), ("har_cal", "har_cal_nb"), ("har_cal", "har_cal_load"),
         ("har_cal_load", "har_cal_load_nb"), ("har_cal_load_nb", "har_cal_load_nb_l2"),
         ("gbm", "gbm_cal_load"), ("gbm_cal_load", "gbm_cal_load_nb"),
         ("gbm_cal_load_nb", "gbm_cal_load_nb_l2"), ("har_cal_load", "gbm_cal_load"),
         ("har_cal_load", "reg_cal_load"), ("reg_cal_load", "reg_cal_load_nb")]


def walk_forward(panel, q, models=MODELS, first_date=a.TEST_START):
    dates = panel.index.get_level_values("delivery_date")
    blocks = []
    for month in pd.date_range(first_date, dates.max(), freq="MS"):
        labelled, threshold = label_crisis(panel, month - pd.Timedelta(days=1), q=q)
        labelled["tau"] = threshold.reindex(labelled.index.get_level_values("zone")).to_numpy()
        full = labelled.dropna(subset=["vol", "crisis", "crisis_d1", *HAR, *NB, *L2, *CAL, *LOAD])
        d = full.index.get_level_values("delivery_date")
        train, test = full[d < month], full[(d >= month) & (d < month + pd.offsets.MonthBegin(1))]
        if test.empty:
            continue
        output = test[["crisis"]].copy()
        for name, fit_predict in models.items():
            output[name] = fit_predict(train, test)
        blocks.append(output)
        print(q, month.strftime("%Y-%m"), len(train), len(test), flush=True)
    return pd.concat(blocks)


def daily(pred, score):
    y = pred["crisis"].to_numpy()[:, None]
    p = pred.drop(columns="crisis")
    v = p.to_numpy()
    if score == "brier":
        loss = (v - y) ** 2
    else:
        v = np.clip(v, 1e-6, 1 - 1e-6)
        loss = -(y * np.log(v) + (1 - y) * np.log(1 - v))
    return pd.DataFrame(loss, index=p.index, columns=p.columns).groupby(level="delivery_date").mean()


def comparisons(pred, pairs=PAIRS):
    losses = {s: daily(pred, s) for s in ("brier", "log")}
    rows = []
    for small, large in pairs:
        row = {"small": small, "large": large}
        for s, L in losses.items():
            row[f"{s}_gain_%"] = 100 * (1 - L[large].mean() / L[small].mean())
            row[f"{s}_p"] = a.dm(L[small], L[large])[1]
        rows.append(row)
    return pd.DataFrame(rows)


def table(pred):
    return a.metrics(pred).join(a.mcs(daily(pred, "brier")).rename("mcs_brier")).join(
        a.mcs(daily(pred, "log")).rename("mcs_log"))


def recalibrate(pred, first_date=RECAL_START):
    """Platt scaling each month, fitted only on earlier out-of-sample forecasts."""
    dates = pred.index.get_level_values("delivery_date")
    models = pred.columns.drop("crisis")
    blocks = []
    for month in pd.date_range(first_date, dates.max(), freq="MS"):
        past = pred[dates < month]
        now = pred[(dates >= month) & (dates < month + pd.offsets.MonthBegin(1))]
        if now.empty:
            continue
        output = now[["crisis"]].copy()
        for name in models:
            def logit_p(p):
                p = np.clip(p.to_numpy(), 1e-4, 1 - 1e-4)
                return np.log(p / (1 - p))[:, None]
            fit = LogisticRegression(C=1e6, max_iter=1000).fit(logit_p(past[name]), past["crisis"])
            output[name] = fit.predict_proba(logit_p(now[name]))[:, 1]
        blocks.append(output)
    return pd.concat(blocks)


def reliability(pred, name, bins=10):
    p, y = pred[name], pred["crisis"]
    group = np.minimum((p * bins).astype(int), bins - 1)
    return pd.DataFrame({"p": p, "y": y}).groupby(group).agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))


LABELS = {"har": "HAR logit", "har_cal_load": "Reference logit", "gbm_cal_load": "Tree",
          "reg_cal_load": "Regression"}


STYLES = (dict(color="0.0", marker="o", linestyle="-"),                      # gray levels, markers and
          dict(color="0.35", marker="s", linestyle="--", markerfacecolor="white"),   # line styles, so
          dict(color="0.55", marker="^", linestyle="-."),                    # that the curves can be told
          dict(color="0.2", marker="D", linestyle=":", markerfacecolor="white"))     # apart in print


def plot_reliability(curves, path):
    """curves: {label: (forecast probability, observed frequency)}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], color="0.75", linewidth=0.8)
    for (label, (x, y)), style in zip(curves.items(), STYLES):
        ax.plot(x, y, label=label, linewidth=1.2, markersize=5.5, **style)
    ax.set_xlabel("Forecast probability")
    ax.set_ylabel("Observed frequency")
    ax.legend(frameon=False, handlelength=3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure(pred, path, names=("har", "har_cal_load", "gbm_cal_load", "reg_cal_load")):
    curves = {}
    for name in names:
        r = reliability(pred, name)
        r = r[r["n"] >= 50]                      # bins with few observations are not shown
        curves[LABELS.get(name, name)] = (r["p"].to_numpy(), r["y"].to_numpy())
    plot_reliability(curves, path)


def by_zone(pred):
    pairs = [("har_cal_load", "har_cal_load_nb"), ("gbm_cal_load", "gbm_cal_load_nb")]
    zones = pred.index.get_level_values("zone")
    return pd.concat([comparisons(g, pairs).assign(zone=z) for z, g in pred.groupby(zones)])


def main(panel, load, out_dir=Path("results"), first_date=a.TEST_START, recal_start=RECAL_START,
         quantiles=(0.85, 0.80, 0.90)):
    out_dir.mkdir(exist_ok=True)
    data = add_features(panel, load)
    text = []

    def show(title, frame, index=False):
        text.append(f"\n=== {title} ===\n{frame.round(5).to_string(index=index)}")

    dates = data.index.get_level_values("delivery_date")
    in_test = data[dates >= first_date]
    show("missing share in the test period", in_test[CAL + LOAD].isna().mean().to_frame("share"), True)
    show("missing load_level share by zone",
         in_test["load_level"].isna().groupby(level="zone").mean().to_frame("share"), True)
    for q in quantiles:
        pred = walk_forward(data, q, first_date=first_date)
        pred.to_parquet(out_dir / f"predictions_ext_q{int(q * 100)}.parquet")
        text.append(f"\nq={q} | rows {len(pred)} of {len(in_test)} | crises {pred['crisis'].mean():.3f}")
        show(f"q={q} | metrics", table(pred), True)
        show(f"q={q} | DM", comparisons(pred))
        recal = recalibrate(pred, recal_start)
        raw = pred.loc[recal.index]
        show(f"q={q} | raw, evaluation from {recal_start}", a.metrics(raw), True)
        show(f"q={q} | recalibrated, evaluation from {recal_start}", table(recal), True)
        show(f"q={q} | recalibrated DM", comparisons(recal))
        if q == 0.85:
            show("neighbours by zone", by_zone(pred))
            figure(pred, out_dir / "reliability.pdf")
            show("mean forecast probability", pred.mean().to_frame("mean"), True)
    output = "\n".join(text)
    (out_dir / "extensions.txt").write_text(output, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    panel = pd.read_parquet("data/processed/causal_panel.parquet")
    load = {z: _panel._utc(pd.read_parquet(f"data/raw/load/load_{z}.parquet"))["load_forecast_mw"]
            for z in ZONES}
    main(panel, load)
