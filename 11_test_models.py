"""Tests of the evaluation with ARTIFICIAL data: they only check the code."""
from importlib import import_module
import numpy as np
import pandas as pd
import pytest

a = import_module("12_evaluation")
d = import_module("07_panel")
_test_panel = import_module("10_test_panel")
make_data = _test_panel.make_data


@pytest.fixture(scope="module")
def panel():
    return d.build_panel(*make_data())


def test_forecast_ignores_the_future(panel):
    base = a.walk_forward(panel, first_date="2020-04-01")
    altered = panel.copy()
    after = altered.index.get_level_values(0) >= pd.Timestamp("2020-05-01")
    altered.loc[after, "vol"] *= 50                    # change only the May target
    other = a.walk_forward(altered, first_date="2020-04-01")
    cols = base.columns.drop("crisis")
    # only up to 01/05: from 02/05 on, the previous day's crisis is already known information
    pd.testing.assert_frame_equal(base.loc[:"2020-05-01", cols], other.loc[:"2020-05-01", cols])
    assert base[cols].notna().all().all()
    assert base[cols].ge(0).all().all() and base[cols].le(1).all().all()


def test_dm_and_mcs():
    rng = np.random.default_rng(1)
    good = rng.uniform(0, 1, 600)
    bad = good + 0.1 + rng.normal(0, 0.05, 600)
    stat, p = a.dm(bad, good)
    assert stat > 0 and p < 0.01
    igual = good + rng.normal(0, 0.05, 600)
    r = a.mcs(pd.DataFrame({"good": good, "same": igual, "bad": bad}), B=1000)
    assert r["bad"] < 0.05 and r["good"] > 0.10 and r["same"] > 0.10
