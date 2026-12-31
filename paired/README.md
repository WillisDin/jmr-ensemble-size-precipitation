# Paired changes in skill and contributions to loss

From a writable archive root, the first command uses only supplied data. To use the other two commands, restore station inputs and observed outcomes as described in EDITION.md, with dependencies as in the main README. Choose unused output names.

```sh
python -B paired/check.py
python -B paired/run.py . rebuilt_pairs
python -B paired/attribution.py . rebuilt_attribution.csv
```

All case losses are threshold-weighted continuous ranked probability scores in millimeters, using common valid cases at each lead. The rule archived identifies the unchanged forecasts of the preprint. Original is a separate refit using the original observations. The other rules are defined in models/README.md. All seven refits use the common 100 index sets and their own observations and thresholds. In skill.csv, L denotes the regression and R the empirical ensemble. The columns dL and emp_expected give the simulated regression increment and the expected empirical increment from the unordered pairs formula in Section 2.3. Their quotient gives the reported loss ratio.

We average losses over draws before dividing. The same-size change skill_pp equals 100 × (L51/R51 − L11/R11). The fixed-reference change skill_fixed_pp replaces R11 by R51. Their difference is skill_rawpart_pp. An additional sensitivity, skill_expected_pp, replaces R11 by R51 + emp_expected. This last quantity uses the expected raw loss inside a ratio.

Each weather interval uses the same weights for all forecasts and 5000 circular block draws within each initialization year and quarter. The number after weather gives the block length in days. Only weather7_draws also resamples the member sets with replacement. Fits, thresholds and stations stay fixed. The two further lengths and the joint resampling use the archived model only.

The Dutch series uses 28 complete 51-member forecasts each day, before masking missing observations. For each lead the cut is the 730-day median of either the station-mean precipitation forecast or the mean of station sample standard deviations. Values at or above the median enter the upper group. The no_cases rows exclude both complete episodes without changing the cut. Intervals concern the difference in loss increments between groups. The amount and spread partitions overlap, so these checks are related. Dates refer to the ends of accumulations. January and August denote complete episodes, while Jan_case and Aug_case denote single dates.

The allocation in attribution.csv averages all six substitution orders. The above_fraction column is represented as a row and refers to observed local exceedances. The spread_minus_half rows subtract half the net increase from the spread contribution. The allocation describes the fitted model and the sampling design. The separate spread folder tests an additive correction.
