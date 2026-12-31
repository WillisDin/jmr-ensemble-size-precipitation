# Correcting the average change in the log spread predictor

This retrospective sensitivity test asks whether a single additive correction to the spread predictor reduces the score increase from 51 to 11 members. It uses the frozen CSG coefficients, the original thresholds and the 100 archived unrestricted subsets at each lead. Each score is evaluated on the individual subset before averaging. The 84,111 station–dates per lead have equal weight.

## Reproduction

Use the archive's Python environment and restore the EUPPBench inputs as described in the main README. Run from the archive root with a fresh output directory.

```sh
python -B spread/run.py . rebuilt_spread
python -B spread/check.py rebuilt_spread
```

To check only the supplied tables, run `python -B spread/check.py`. This requires NumPy and pandas. A full run also needs SciPy, the archive modules `package/m2_replay.py` and `rank/rank_weather.py`, and the reference tables `mechanism/trajectory.csv` and `mechanism/by_draw.csv`. The full run compares all 200 uncorrected draw scores and spread contributions with those reference values.

## Design

For each lead and held-out initialization quarter in 2017–2018, take the mean of `w51 − w11` over all retained station–dates and draws in the other seven quarters. Here `w = ln(1 + s/r)`, with sample standard deviation `s` (divisor `m − 1` for `m` members) and scale `r = max(1 mm, u)`. The offset uses forecasts on the analysis panel and the historical thresholds. No verifying amount or score enters its calculation. It can use quarters later than the test quarter. This is a retrospective diagnostic with overlapping training samples.

Three input rules leave the subset mean and dry fraction unchanged.

* `original` uses the observed 11-member predictor.
* `add` uses `max(0, w11 + offset)`. Every estimated offset was positive. The pure location shift can imply positive spread even for an all-dry ensemble.
* `bounded` also caps the shifted value at `ln(1 + sqrt(11) a11/r)`, where `a11` is the subset mean. For nonnegative amounts the sum of squares cannot exceed the squared sum, so the sample standard deviation cannot exceed `sqrt(11) a11`. This keeps all-dry subsets at zero spread. The bound is a sensitivity check. At the upper endpoint only one member can be wet when the mean is positive, so the capped predictor and dry fraction need not represent a feasible joint sample.

## Tables

`quarter.csv` gives held-out counts, training counts, offsets and means by rule. The zero offset in the original row denotes no adjustment. `summary.csv` gives weighted overall estimates and 2.5th and 97.5th percentiles of 5,000 paired seven-day circular block resamples within initialization quarters. Stations, forecasts, fitted coefficients, offsets and the 100 draws are fixed. The same dates are resampled for every rule and term. Estimates and ratios use sums over retained station–dates divided by the appropriate counts or sums in each replicate. The intervals measure weather variation conditional on this panel and the estimated adjustments. They exclude uncertainty from re-estimating the offsets or redrawing subsets.

* `loss` is the mean threshold-weighted CRPS of the 11-member CSG forecast in mm. `total` subtracts the unaltered 51-member score.
* `spread` is the contribution in mm from replacing the full spread input by the chosen subset spread input, averaged over the six orders of replacing the mean, dry fraction and spread. The four combinations of full or reduced mean and dry fraction receive weights 2, 1, 1 and 2 out of 6, respectively. The corrected predictor is computed from the subset once and treated as one input in each order.
* `last` isolates the change from replacing spread last, with the other two inputs already at their subset values. The change in this term between rules equals the change in total loss. The six-order contribution can change by a different amount because of interactions. Mixed inputs are numerical substitutions and may not describe an actual ensemble.
* `bias`, `mse` and `rmse` summarize the signed error, mean squared error and root mean squared error of the chosen dimensionless spread predictor relative to `w51`. The latter is a reference forecast input. `limited` is the fraction of draw–case combinations for which the ceiling lowered the shifted predictor, recorded as zero for rules without a ceiling.
* For `total`, `spread` and `last`, `_reduction` subtracts the revised value from its original value in mm. `_fraction` divides that reduction by the original value of the same term. Positive values indicate a reduction. A negative value indicates that the term increased.

Correcting the mean error does not reconstruct individual 51-member predictors. A remaining loss can reflect input variability, nonlinear effects, interactions and other forms of miscalibration. The experiment cannot establish a causal decomposition or a bound on what other corrections could recover.
