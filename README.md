# Do neighbouring markets help anticipate electricity price-volatility crises?

Replication code for the paper by George Augusto Noronha Morcerf
([ORCID 0009-0007-9877-4643](https://orcid.org/0009-0007-9877-4643)).

The paper forecasts, before the day-ahead auction, whether delivery day *D* will be a
price-volatility crisis in 14 European bidding zones, with ERCOT (Texas) as an external check.
Scripts are numbered in execution order.

## Data

No data are stored in this repository. Each source has its own terms of use.

| Source | Content | Script |
|---|---|---|
| ENTSO-E Transparency Platform (API key required) | day-ahead prices | `01_download_entsoe.py`, `02_complete_entsoe.py` |
| ENTSO-E Transparency Platform (API key required) | day-ahead load forecast | `21_download_load.py` |
| ERCOT (manual download) | day-ahead settlement point prices, HB_BUSAVG | `03_build_ercot.py` |
| NASA POWER | weather | `04_fetch_climate.py` |
| Yahoo Finance | fuels, carbon proxy (KRBN), EUR/USD, VIX | `05_fetch_macro_fuels.py` |

For ERCOT, place the historical DAM load-zone and hub price files (`.xlsx` or `.csv`) in
`data/raw/ood_markets/ercot_manual/`.

Providers may revise their series, so a new download can give slightly different numbers.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Set the ENTSO-E key as an environment variable. Never write it in the code.

```bash
export ENTSOE_API_KEY=your-key   # Windows PowerShell: $env:ENTSOE_API_KEY="your-key"
```

## Run

Run from the repository root, following the numbers.

```bash
# data
python 01_download_entsoe.py
python 02_complete_entsoe.py
python 03_build_ercot.py
python 04_fetch_climate.py
python 05_fetch_macro_fuels.py
python 06_check_ercot.py

# panel (08 is an optional check of gaps; 09_models.py is a library, not run directly)
python 07_panel.py
python 08_check_gaps.py

# tests 10 and 11 (artificial data, they check the code only)
python -m pytest -q

# evaluation
python 12_evaluation.py
python 13_robustness.py
python 14_texas.py
python 15_tables.py
python 16_network.py
python 17_grid.py
python 18_economic_value.py
python 19_robustness_no_controls.py
python 20_final_diagnostics.py

# extensions (see EXTENSION_PROTOCOL.md); 23 is a test file run by pytest
python 21_download_load.py
python 22_extensions.py
python 24_reference_reruns.py    # robustness with the reference model; 25 is its test
```

## Holdout 2017-2019

Rules in `HOLDOUT_PROTOCOL.md`, fixed before the data were downloaded.

```bash
python 26_download_holdout.py    # ENTSO-E key required
python 27_holdout.py             # writes results/holdout.txt; 28 is its test
```

## Exploratory diagnostics (Addendum 2 of EXTENSION_PROTOCOL.md)

```bash
python 29_diagnostics.py         # after 22_extensions.py; writes results/diagnostics.txt; 30 is its test
```

Module names start with a digit, so the scripts load each other with `importlib.import_module`.

## Model names in the code

The reference model of the paper is `har_cal_load` (HAR, calendar and load), in scripts 22 and 24.
`_cal` adds the calendar, `_load` the load forecast, `reg` is the volatility regression.

First-stage scripts (12 to 20):

`har` is the HAR logit, `_nb` adds the neighbour signal and `_nb_l2` adds algebraic connectivity.
`har_ctrl` is the logit with controls. The meaning of `gbm` depends on the file:

| Files | Tree without controls | Tree with controls |
|---|---|---|
| `12_evaluation.py`, `13_robustness.py`, `16_network.py`, `18_economic_value.py` | not included | `gbm` |
| `17_grid.py`, `20_final_diagnostics.py` | `gbm_noctrl` | `gbm` |
| `19_robustness_no_controls.py` | `gbm` | not included |

## Reported results

`reported_results/` holds the outputs behind the paper (`extensions.txt`, `reference.txt`,
`holdout.txt`, `diagnostics.txt` and the reliability figure). `holdout_primeira_execucao.txt` is the partial output of the
first holdout run, which stopped with an error (see Amendment 1 of `HOLDOUT_PROTOCOL.md`). Your own runs are written to `results/`, which is not versioned, so the two can
be compared.

## Where the paper's numbers come from

| Paper | Output |
|---|---|
| Descriptive table | `tables/descriptive.tex` |
| Main results, thresholds, zones, recalibration | `results/extensions.txt` |
| Holm correction, controls, networks, years, economic value, calibration, Texas | `results/reference.txt` |
| Holdout 2017-2019 | `results/holdout.txt` |
| Zone diagnostics, overlap and noise in W (exploratory) | `results/diagnostics.txt` |

The other scripts (12 to 20) produce the first-stage specification, without calendar and load. Their outputs are in
`reported_results/first_stage/`.
