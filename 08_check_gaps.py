"""Show where the gaps in the panel are. Usage: python 08_check_gaps.py"""
import pandas as pd

p = pd.read_parquet("data/processed/causal_panel.parquet")
dates = p.index.get_level_values("delivery_date")
print("Period:", dates.min().date(), "to", dates.max().date())

vol = p["vol"].unstack("zone")
print("\nDays without volatility, by zone:")
print(vol.isna().sum().sort_values(ascending=False).to_string())

def intervals(missing_one, name):
    d = missing_one.index[missing_one.to_numpy()]
    if len(d) == 0:
        return
    block = (d.to_series().diff().dt.days != 1).cumsum()
    g = d.to_series().groupby(block).agg(["min", "max", "size"])
    print(f"\n{name}: {len(d)} days missing in {len(g)} intervals (5 largest)")
    print(g.nlargest(5, "size").to_string(index=False))

for zone in vol.isna().sum().nlargest(3).index:
    intervals(vol[zone].isna(), f"vol {zone}")

by_day = p.groupby(level="delivery_date")
for col in ["lambda2", "eu_ets_proxy"]:
    intervals(by_day[col].apply(lambda x: x.isna().all()), col)
