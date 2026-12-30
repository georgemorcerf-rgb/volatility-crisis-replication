# Extension protocol

Written on 2026-12-28, after the results of the previous design were known and
**before any result of the extensions below**. It does not make the 2023-2026 test period
untouched; it fixes what will be run and how it will be read.

## New information (known before the auction on D-1)

- Calendar of D: day of week, national public holiday (Sundays excluded), annual sine and cosine.
- ENTSO-E day-ahead total load forecast for D (Regulation 543/2013, Art. 6(2)(b): published at
  least two hours before gate closure), as two scale-free variables: log of the daily mean and
  log of the standard deviation of hourly changes, each relative to its mean over D-28 to D-1.
  Caveat: the platform may hold later revisions of the forecast.
- Wind and solar forecasts are not used, because they may be published after the auction.

## Models (all on the same rows)

persistence; logit: `har`, `har_cal`, `har_cal_nb`, `har_cal_load`, `har_cal_load_nb`,
`har_cal_load_nb_l2`; HistGBM without controls: `gbm`, `gbm_cal_load`, `gbm_cal_load_nb`,
`gbm_cal_load_nb_l2`; continuous benchmark: `reg_cal_load`, `reg_cal_load_nb` (linear
regression of log volatility, crisis probability from the training residuals of each zone).
Hyperparameters are the same as before; nothing is tuned.

## Reading rules

1. The reference model of the paper becomes `har_cal_load`, whatever its rank. All models are reported.
2. "Neighbours add value" only if, over the model with calendar and load, the pooled Brier gain
   is positive with p < 0.05 at q = 0.85 and positive at q = 0.80 and 0.90. Logit and tree are
   judged separately. The same rule applies to algebraic connectivity.
3. A difference between model classes is claimed only if DM p < 0.05 for both Brier and log loss.
4. Recalibrated probabilities (Platt, fitted on past out-of-sample forecasts, evaluated from 2024)
   are a secondary analysis.
5. Data after 2026-11-30 are neither downloaded nor evaluated until the specifications are frozen.

## Addendum 1 (2026-12-28): re-runs with the reference model

Written after the results of `22_extensions.py` and before any result of `24_reference_reruns.py`.

1. Controls, networks, zones, years, Clark-West, economic value and calibration are repeated with
   calendar and load in every model. All are reported. They are robustness analyses: they cannot
   turn a claim that failed the main rule into a positive one.
2. "The result on neighbours does not depend on the network" is stated only if no construction
   meets rule 2 at q = 0.85 (positive Brier gain with p < 0.05) for the reference logit or the tree.
3. Economic value: a model "has more value" than the reference only if the 90% interval of the loss
   difference excludes zero at three or more of the five cost ratios.
4. Texas is used as an external check of the regression result, with calendar but no load forecast:
   logit and regression with HAR and calendar, q = 0.85. It is confirmed only if the regression gain
   is positive with p < 0.05 for both Brier score and log loss. q = 0.80 and 0.90 are reported.

## Addendum 2 (2026-12-30): exploratory diagnostics

Written after all results, including the 2017-2019 holdout, were known, and before
`29_diagnostics.py` was run. Both analyses are exploratory and answer referee-type questions.
They do not change any earlier verdict. Sample 2023-2026, q = 0.85.

**A. Calibration and economic value by zone**, from the saved forecasts of `22_extensions.py`.
The reference action is the better constant action given each zone's own crisis frequency in the
test period. Loss differences against the reference logit have 90% moving block bootstrap intervals,
not adjusted for multiplicity, so about one in ten would exclude zero by chance.

**B. Why the neighbour signal adds little.**
- Redundancy: the share of the variance of the signal explained, zone by zone, by the zone's own
  HAR, calendar and load predictors. Reported descriptively, without a threshold.
- Estimation noise in W: two signals that depend less on a noisy W replace the 7-day one, namely
  correlation weights over the previous 365 days (fewer at the start of the sample) and equal weights
  for all other zones. Logit and tree with calendar and load, same test rows.
- Reading: noise in W is supported as an explanation only if a replacement gives a positive Brier
  gain over the reference model of the same class with p < 0.05. Otherwise there is no evidence
  that noise is the reason.
