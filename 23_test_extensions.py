"""Tests of the extensions with ARTIFICIAL data: they only check the code."""
from importlib import import_module

import numpy as np
import pandas as pd
import pytest

d = import_module("07_panel")
e = import_module("22_extensions")
make_data = import_module("10_test_panel").make_data


def fake_load(seed=0):
    idx = pd.date_range("2019-12-31 23:00", "2020-05-31 22:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    hour = np.arange(len(idx)) % 24
    return {z: pd.Series(1000 * (i + 1) + 100 * np.sin(2 * np.pi * hour / 24) + rng.normal(0, 20, len(idx)),
                         index=idx) for i, z in enumerate(d.ZONES)}


@pytest.fixture(scope="module")
def panel():
    return d.build_panel(*make_data())


def test_load_features_use_nothing_after_d():
    s = fake_load()["AT"]
    base = e.load_features(s)
    changed = s.copy()
    cut = pd.Timestamp("2020-03-15")
    changed[changed.index.tz_convert(d.TZ).tz_localize(None) >= cut + pd.Timedelta(days=1)] *= 3
    pd.testing.assert_frame_equal(base.loc[:cut], e.load_features(changed).loc[:cut])
    assert not np.allclose(base.loc[cut + pd.Timedelta(days=1)], e.load_features(changed).loc[cut + pd.Timedelta(days=1)])


def test_calendar():
    idx = pd.MultiIndex.from_product([pd.to_datetime(["2024-05-01", "2024-05-05"]), ["FR"]],
                                     names=["delivery_date", "zone"])
    c = e.calendar_features(idx)
    assert c["holiday"].tolist() == [1.0, 0.0]      # 1 May is a Wednesday; 5 May is a plain Sunday
    assert c["dow2"].tolist() == [1.0, 0.0] and c["dow6"].tolist() == [0.0, 1.0]


def test_walk_forward_and_recalibration(panel):
    data = e.add_features(panel, fake_load())
    pred = e.walk_forward(data, 0.85, first_date="2020-04-01")
    probs = pred.drop(columns="crisis")
    assert probs.notna().all().all() and probs.ge(0).all().all() and probs.le(1).all().all()
    altered = data.copy()
    later = altered.index.get_level_values(0) >= pd.Timestamp("2020-05-01")
    altered.loc[later, "vol"] *= 50                 # changes only May outcomes
    other = e.walk_forward(altered, 0.85, first_date="2020-04-01")
    pd.testing.assert_frame_equal(probs.loc[:"2020-05-01"], other.drop(columns="crisis").loc[:"2020-05-01"])
    recal = e.recalibrate(pred, "2020-05-01")
    changed = pred.copy()
    changed.loc[changed.index.get_level_values(0) >= "2020-05-02", "crisis"] = 1.0
    pd.testing.assert_frame_equal(recal.drop(columns="crisis"),
                                  e.recalibrate(changed, "2020-05-01").drop(columns="crisis"))
