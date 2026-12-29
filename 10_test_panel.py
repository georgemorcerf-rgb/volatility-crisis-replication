"""Alignment and causality tests. ARTIFICIAL data: they only check the code."""
from importlib import import_module
import numpy as np
import pandas as pd
import pytest

d = import_module("07_panel")


def make_data(seed=0):
    rng = np.random.default_rng(seed)
    h = pd.date_range("2020-01-01", "2020-05-31 23:00", freq="1h", tz="UTC")  # crosses the daylight saving change
    common = rng.normal(0, 1, len(h))
    prices = {n: pd.Series(50 + (i + 1) * (common + rng.normal(0, 1, len(h))), index=h)
              for i, n in enumerate(d.ZONES)}                                   # a different scale per zone
    days = pd.date_range("2020-01-01", "2020-05-31", freq="D", tz="UTC")
    macro = pd.DataFrame({c: rng.normal(50, 5, len(days)) for c in d.MACRO_COLS}, index=days)
    climate = {n: pd.DataFrame({c: rng.normal(10, 2, len(h)) for c in d.CLIMATE_COLS}, index=h)
             for n in d.ZONES}
    return prices, macro, climate


@pytest.fixture(scope="module")
def base():
    inputs = make_data()
    return inputs, d.build_panel(*inputs)


def test_each_zone_keeps_its_data(base):
    (prices, macro, climate), panel = base
    reversed_ = d.build_panel(dict(reversed(list(prices.items()))), macro,
                                   dict(reversed(list(climate.items()))))
    pd.testing.assert_frame_equal(panel, reversed_)
    day = pd.Timestamp("2020-03-10")
    for zone in d.ZONES:
        x = prices[zone].diff()
        expected = x[d._local_day(x.index) == day].std()
        assert panel.loc[(day, zone), "vol"] == pytest.approx(expected)
        assert panel.loc[(day + pd.Timedelta(days=1), zone), "vol_d1"] == pytest.approx(np.log1p(expected))


@pytest.mark.parametrize("day", ["2020-03-10", "2020-03-30", "2020-05-15"])
def test_nothing_from_the_future(base, day):
    (prices, macro, climate), panel = base
    D = pd.Timestamp(day)
    prices2 = {n: s.where(d._local_day(s.index) < D, s * 7 + 999) for n, s in prices.items()}
    macro2 = macro.copy()
    macro2.loc[macro2.index.tz_localize(None) > D - pd.Timedelta(days=d.MACRO_LAG)] = 1e6
    climate2 = {}
    for n, c in climate.items():
        c2 = c.copy()
        c2.loc[d._local_day(c2.index) > D - pd.Timedelta(days=d.CLIMATE_LAG)] = 1e6
        climate2[n] = c2
    other = d.build_panel(prices2, macro2, climate2)
    columns_ = panel.columns.drop("vol")                     # volatility of D is the target
    pd.testing.assert_frame_equal(panel.loc[:D, columns_], other.loc[:D, columns_])
    assert not np.allclose(panel.loc[D, "vol"], other.loc[D, "vol"])  # the test really changed D


def test_threshold_uses_train_only(base):
    _, panel = base
    cutoff = pd.Timestamp("2020-04-01")
    altered = panel.copy()
    altered.loc[altered.index.get_level_values(0) > cutoff, "vol"] *= 100
    _, a = d.label_crisis(panel, cutoff)
    _, b = d.label_crisis(altered, cutoff)
    pd.testing.assert_series_equal(a, b)


def test_no_backward_fill():
    prices, macro, climate = make_data()
    macro.loc[:"2020-02-29", "eu_ets_proxy"] = np.nan
    gap = d._local_day(prices["FR"].index) == pd.Timestamp("2020-04-10")
    prices["FR"] = prices["FR"].where(~gap)
    panel = d.build_panel(prices, macro, climate)
    assert panel.loc[:"2020-03-02", "eu_ets_proxy"].isna().all()
    assert panel.loc[("2020-04-10", "FR"), ["vol"]].isna().all()     # missing does not become zero
    labelled_panel, _ = d.label_crisis(panel, "2020-05-01")
    assert np.isnan(labelled_panel.loc[("2020-04-10", "FR"), "crisis"])


def test_lambda2():
    full = np.ones((4, 4)) - np.eye(4)
    assert d.lambda2(full) == pytest.approx(4 / 3)
    full[0, :] = full[:, 0] = 0
    assert d.lambda2(full) == pytest.approx(0)
