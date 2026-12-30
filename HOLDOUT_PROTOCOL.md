# Holdout protocol: 2017-2019

Written on 2026-12-29, **before any data earlier than 2020 was downloaded or analysed in this
project**. It was written after all results on 2020-2026 were known, and the hypotheses come from them.
Publish this file, with scripts 26 to 28, before running `26_download_holdout.py`: the commit date
is the evidence of the order.

## Data

- Day-ahead prices and day-ahead load forecasts from ENTSO-E, 2015-01-06 to 2019-12-31.
- Training from 2015; test from 2017-01-01 to 2019-12-31; monthly expanding walk-forward.
- 13 zones. AT is left out: before October 2018 it had no price separate from Germany (DE_AT_LU).
- DE_LU uses DE_AT_LU until 2018-09-30. Load variables are computed within each of the two
  segments, so the first weeks of October 2018 are missing for DE_LU.
- A zone is excluded from training and evaluation if the load variables are missing on more than
  20% of its test days. This depends on availability only and is decided before any model is run.
  An excluded zone still enters the network and the neighbour signal through its prices.
- Missing values are never filled. Prices are used as returned by ENTSO-E.

## Frozen specification

The 13 models of `22_extensions.py`, with the same predictors, hyperparameters, network (7 days,
threshold 0.20) and crisis definition (zone quantile of past data). Nothing is tuned or added.
No controls. Primary quantile q = 0.85; q = 0.80 and 0.90 are reported.

## Hypotheses, at q = 0.85

- **H1, neighbours.** The Brier gain from adding the neighbour signal to the model with HAR,
  calendar and load is below 1%. Logit and tree are judged separately.
- **H2, algebraic connectivity.** The same, for adding connectivity to the model with neighbours.
- **H3, regression.** The volatility regression beats the reference logit: positive gain with
  Diebold-Mariano p < 0.05 for both Brier score and log loss.
- **H4, zones.** In the reference logit, neighbours help in CH and DK_1 and hurt in ES and PT.

## Decision rules

- H1 and H2: *confirmed* if the upper bound of the one-sided 95% interval of the gain (Newey-West)
  is below 1%; *rejected* if the lower bound is above 1%; *inconclusive* otherwise. The margin of 1%
  was chosen after seeing 2023-2026. A non-significant difference alone confirms nothing.
- H3: *confirmed* as stated above; *contradicted* if both gains are negative with p < 0.05;
  *not confirmed* otherwise.
- H4, zone by zone: *confirmed* if the gain has the predicted sign with Holm-adjusted p < 0.05
  over the testable zones; *contradicted* if it has the opposite sign with adjusted p < 0.05;
  *not confirmed* otherwise. An excluded zone is *not testable*.

## Reporting

All results are reported, whatever they are. The first complete run of `27_holdout.py` is the one
reported. If a programming error is found, the correction and both sets of results are disclosed.

## Amendment 1 (2026-12-30): zone without training observations

The first run of `27_holdout.py` stopped with an error after writing part of `results/holdout.txt`.
That partial output had not been opened when this amendment was written; only the location of the
missing forecasts was inspected.

- Cause: PL had no training observation in March 2017, so the regression had no residual for it
  and returned no probability (15 zone-days, 17 to 31 March 2017, q = 0.85).
- Correction: a zone-day without a forecast from every model is removed for all models. The number
  removed is reported for each quantile.
- No model, predictor, hypothesis or decision rule changes.

The partial output of the first run is kept as `holdout_primeira_execucao.txt` and will be
published with the final results.
