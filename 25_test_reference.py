"""End-to-end test of 24_reference_reruns.py with ARTIFICIAL data: it only checks the code."""
from importlib import import_module

import numpy as np
import pandas as pd

d = import_module("07_panel")
e = import_module("22_extensions")
tx = import_module("14_texas")
ref = import_module("24_reference_reruns")
make_data = import_module("10_test_panel").make_data
fake_load = import_module("23_test_extensions").fake_load


def test_reference_reruns(tmp_path):
    prices, macro, climate = make_data()
    panel = d.build_panel(prices, macro, climate)
    load = fake_load()
    data = e.add_features(panel, load)
    preds = {q: e.walk_forward(data, q, first_date="2020-04-01") for q in (0.85, 0.80, 0.90)}
    price_tx = pd.Series(30 + np.random.default_rng(1).normal(0, 5, len(prices["FR"])), index=prices["FR"].index)
    panel_tx = tx.texas_panel(price_tx, None, last_date="2020-05-31")
    ref.main(panel, load, prices, preds, panel_tx, out_dir=tmp_path, first_date="2020-04-01",
             recal_start="2020-05-01")
    text = (tmp_path / "reference.txt").read_text(encoding="utf-8")
    for title in ["controls q=0.85", "Clark-West", "zones", "economic value", "networks", "texas q=0.9"]:
        assert f"=== {title}" in text
    # texas regression must have an intercept and valid probabilities
    for pred in ref.texas(panel_tx, "2020-04-01").values():
        probs = pred.drop(columns="crisis")
        assert probs.notna().all().all() and probs.ge(0).all().all() and probs.le(1).all().all()
        assert abs(probs["reg_cal"].mean() - pred["crisis"].mean()) < 0.3
    # the main network construction reproduces the main forecasts
    t = ref.networks(data, preds[0.85], prices, "2020-04-01")
    assert t["max_diff_main"].dropna().max() < 1e-6
