"""Tests of the holdout scripts with ARTIFICIAL data and a fake client: they only check the code."""
from importlib import import_module

import numpy as np
import pandas as pd

d = import_module("07_panel")
e = import_module("22_extensions")
h = import_module("26_download_holdout")
x = import_module("27_holdout")


def series(area_seed, noise, start="2018-07-01", end="2018-12-31 23:00"):
    idx = pd.date_range(start, end, freq="1h", tz="UTC")
    rng = np.random.default_rng(area_seed)
    common = np.random.default_rng(0).normal(0, 1, len(idx))
    return pd.Series(50 + noise * (common + rng.normal(0, 1, len(idx))), index=idx)


def test_holdout_end_to_end(tmp_path):
    zones = list(d.ZONES)
    prices = {z: series(i + 1, i + 1) for i, z in enumerate(h.HOLDOUT_ZONES)}
    load = {z: 1000 + series(i + 20, 5) for i, z in enumerate(h.HOLDOUT_ZONES) if z != "DE_LU"}
    load["DE_AT_LU"] = 3000 + series(50, 5, end="2018-09-30 21:00")
    load["DE_LU"] = 2000 + series(51, 5, start="2018-09-30 22:00")
    load["PT"] = load["PT"].loc[:"2018-10-15"]              # mostly missing in the test period
    load["PL"] = load["PL"].loc["2018-10-15":]                  # no training row at the first test month
    x.main(prices, load, out_dir=tmp_path, start="2018-07-01", end="2018-12-31", first_date="2018-11-01")
    assert list(d.ZONES) == zones and list(e.ZONES) == zones          # zone list restored
    text = (tmp_path / "holdout.txt").read_text(encoding="utf-8")
    for title in ["H1 and H2", "H3", "H4", "zones", "years"]:
        assert f"=== {title} ===" in text
    assert "not testable" in text                                     # PT excluded
    pred = pd.read_parquet(tmp_path / "predictions_holdout_q85.parquet")
    assert set(pred.index.get_level_values("zone")) == set(h.HOLDOUT_ZONES) - {"PT"}
    assert pred.notna().all().all()
    poland = pred.xs("PL", level="zone").index
    assert poland.min() == pd.Timestamp("2018-12-01")          # November removed for every model
    assert "removed for all models" in text


def test_load_features_do_not_cross_the_german_split():
    with x.holdout_zones():
        load = {"DE_AT_LU": 3000 + series(1, 5, end="2018-09-30 21:00"),
                "DE_LU": 2000 + series(2, 5, start="2018-09-30 22:00")}
        idx = pd.MultiIndex.from_product([pd.date_range("2018-09-20", "2018-11-30"), ["DE_LU"]],
                                         names=["delivery_date", "zone"])
        out = x.add_features(pd.DataFrame(index=idx), load)["load_level"].droplevel("zone")
    assert out.loc["2018-09-20":"2018-09-30"].notna().all()
    assert out.loc["2018-10-01":"2018-10-21"].isna().all() and out.loc["2018-10-23":].notna().all()


def test_download_resumes_and_hides_the_key(tmp_path, capsys):
    class Client:
        calls, fail = 0, True

        def query_day_ahead_prices(self, area, start, end):
            self.calls += 1
            if self.fail and start.month == 2:
                raise RuntimeError("https://example.org/?securityToken=SECRET")
            return pd.Series(1.0, index=pd.date_range(start, end, freq="1h"))

    client = Client()
    args = (client, "prices", "FR", pd.Timestamp("2015-01-06"), pd.Timestamp("2015-04-01"), tmp_path, 0)
    assert h.fetch(*args) is None
    client.fail, before = False, client.calls
    s = h.fetch(*args)
    assert client.calls == before + 1 and s.index.is_unique        # only February asked again
    assert len(s) == len(pd.date_range("2015-01-06", "2015-04-01", freq="1h", tz=d.TZ)) - 1
    assert "SECRET" not in capsys.readouterr().out
