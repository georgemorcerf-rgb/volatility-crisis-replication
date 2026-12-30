"""Tests of 29_diagnostics.py with ARTIFICIAL data: they only check the code."""
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

d = import_module("07_panel")
e = import_module("22_extensions")
g = import_module("29_diagnostics")
make_data = import_module("10_test_panel").make_data
fake_load = import_module("23_test_extensions").fake_load


@pytest.fixture(scope="module")
def inputs():
    prices = make_data()[0]
    dp = d.hourly_changes(prices)
    return prices, dp, np.log1p(d.daily_volatility(dp)), d.build_panel(prices)


def test_signal_reproduces_the_panel(inputs):
    _, dp, logvol, panel = inputs
    again = g.signal(dp, logvol, d.NETWORK_WINDOW).stack(future_stack=True).reindex(panel.index)
    np.testing.assert_allclose(again, panel["nb_d1"])


def test_replacement_signals_use_nothing_from_d(inputs):
    _, dp, logvol, _ = inputs
    cut = pd.Timestamp("2020-03-15")
    later = logvol.copy()
    later.loc[cut:] *= 3
    changed = dp.copy()
    changed[d._local_day(changed.index) >= cut] *= -5
    for before, after in [(g.equal_weights(logvol), g.equal_weights(later)),
                          (g.signal(dp, logvol, 40), g.signal(changed, later, 40))]:
        pd.testing.assert_frame_equal(before.loc[:cut], after.loc[:cut])


def test_equal_weights_leave_the_zone_out(inputs):
    logvol = inputs[2]
    day = logvol.index[50]
    expected = logvol.shift(1).loc[day].drop("AT").mean()
    assert g.equal_weights(logvol).loc[day, "AT"] == pytest.approx(expected)


def test_main_runs(inputs, tmp_path):
    prices, _, _, panel = inputs
    load = fake_load()
    models = {m: e.MODELS[m] for m in [*g.ZONE_MODELS, "gbm_cal_load_nb"]}
    saved = e.walk_forward(e.add_features(panel, load), 0.85, models=models, first_date="2020-04-01")
    g.main(panel, load, prices, saved, out_dir=tmp_path, first_date="2020-04-01",
           recal_start="2020-05-01")
    text = (tmp_path / "diagnostics.txt").read_text(encoding="utf-8")
    assert "B. noise in W" in text and "A. relative economic value by zone" in text
