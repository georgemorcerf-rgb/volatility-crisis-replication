"""Build the paper tables from the files in results/.

Run after 12_evaluation.py, 13_robustness.py and 14_texas.py:  python 15_tables.py
"""
from pathlib import Path

import pandas as pd

R, T = Path("results"), Path("tables")
LABELS = {"persistence": "Persistence", "har": "Logit-HAR", "har_nb": "Logit-HAR + N",
         "har_nb_l2": r"Logit-HAR + N + $\lambda_2$", "gbm": "HistGBM",
         "gbm_nb": "HistGBM + N", "gbm_nb_l2": r"HistGBM + N + $\lambda_2$"}
SCENARIOS = {"q85": "$q=0.85$ (main)", "q80": "$q=0.80$", "q90": "$q=0.90$",
            "no_krbn": "No carbon proxy"}


def zone(z):
    return z.replace("_", r"\_")


def save(name, columns_, header, rows):
    body = "\n".join(" & ".join(map(str, x)) + r" \\" for x in rows)
    T.mkdir(exist_ok=True)
    (T / f"{name}.tex").write_text(
        f"\\begin{{tabular}}{{{columns_}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
        f"{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


def p_fmt(p):
    return "$<0.001$" if p < 0.001 else f"{p:.3f}"


def describe():
    panel = pd.read_parquet("data/processed/causal_panel.parquet")
    pred = pd.read_parquet(R / "predictions.parquet")
    vol = panel["vol"].groupby(level="zone").agg(["count", "mean", "median", "max"])
    crisis = pred["crisis"].groupby(level="zone").mean()
    save("descriptive", "lrrrrr", "Zone & Days & Mean & Median & Max. & Test crisis rate",
           [[zone(z), int(x["count"]), f"{x['mean']:.2f}", f"{x['median']:.2f}",
             f"{x['max']:.2f}", f"{crisis[z]:.3f}"] for z, x in vol.iterrows()])


def main_results():
    m = pd.read_csv(R / "metrics_q85.csv", index_col=0)
    save("main_results", "lrrrr", "Model & Brier & Log loss & AUC & MCS $p$",
           [[LABELS[i], f"{x.brier:.4f}", f"{x.log_loss:.4f}", f"{x.auc:.4f}", p_fmt(x.p_mcs)]
            for i, x in m.iterrows()])


def comparisons():
    rows = []
    for c, title_ in SCENARIOS.items():
        t = pd.read_csv(R / f"dm_tests_{c}.csv")
        for _, x in t.iterrows():
            rows.append([title_, f"{LABELS[x['small']]} $\\to$ {LABELS[x['large']]}",
                           f"{x['brier_gain_%']:.2f}", f"{x['dm']:.2f}", p_fmt(x["p"])])
    save("dm", "llrrr", r"Scenario & Comparison & Brier gain (\%) & DM & $p$", rows)


def scenarios():
    ms = {c: pd.read_csv(R / f"metrics_{c}.csv", index_col=0) for c in SCENARIOS}
    rows = [[LABELS[i]] + [f"{ms[c].loc[i, 'brier']:.4f} ({ms[c].loc[i, 'p_mcs']:.3f})"
                            for c in SCENARIOS] for i in ms["q85"].index]
    save("scenarios", "lcccc", "Model & " + " & ".join(SCENARIOS.values()), rows)


def clark_west():
    t = pd.read_csv(R / "clark_west.csv")
    save("cw", "llrr", "Scenario & Comparison & CW & one-sided $p$",
           [[SCENARIOS[x.scenario], f"{LABELS[x.small]} $\\to$ {LABELS[x.large]}", f"{x.cw:.2f}",
             p_fmt(x.p_one_sided)] for x in t.itertuples()])


def by_group():
    for name, title_ in [("zone", "Zone"), ("year", "Year")]:
        t = pd.read_csv(R / f"by_{name}.csv")
        t["cell"] = [f"{g:.2f} ({p:.3f})" for g, p in zip(t["brier_gain_%"], t["p"])]
        w = t.pivot(index="group", columns="large", values="cell")
        cols = ["har_nb", "har_nb_l2", "gbm_nb", "gbm_nb_l2"]
        save(f"by_{name}", "lcccc", title_ + " & " + " & ".join(LABELS[c] for c in cols),
               [[zone(str(g))] + [x[c] for c in cols] for g, x in w.iterrows()])


def texas():
    if not (R / "texas_metrics.csv").exists():
        T.mkdir(exist_ok=True)
        (T / "texas.tex").write_text(r"\textbf{[PENDING: run 14_texas.py]}" + "\n", encoding="utf-8")
        return
    m = pd.read_csv(R / "texas_metrics.csv")
    save("texas", "llrrrr", "Quantile & Model & Brier & Log loss & AUC & MCS $p$",
           [[f"{x.q:.2f}", LABELS[x.model], f"{x.brier:.4f}", f"{x.log_loss:.4f}",
             f"{x.auc:.4f}", p_fmt(x.p_mcs)] for x in m.itertuples()])


if __name__ == "__main__":
    for f in (describe, main_results, comparisons, scenarios, clark_west, by_group, texas):
        f()
    print("Tables written to", T.resolve())
