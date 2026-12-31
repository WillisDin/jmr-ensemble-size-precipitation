# Two six-hour scores for the Dutch cases

This retrospective analysis asks whether the comparison at +48 h changes when the preceding six-hour period is examined as well. All scores use 51 members. The two windows share an initialization at 0000 UTC. The +42 h window runs from 1200 to 1800 UTC and the +48 h window from 1800 UTC to midnight. Dates in cases.csv refer to that midnight, so the row for 10 August 2018 compares the two periods on 9 August.

## Reproduce

Use Python 3.12, NumPy, SciPy and Zarr 2.x. Run the following command from the archive root, supplying the parent of the 20 EUPPBench v1.0 station Zarr stores and a fresh destination. See data_access/README.md. The standard extracted station files only include the +24 and +48 h slices, so the original stores are needed here even with the research archive. No network access occurs during the run. Four worker processes fit the validation models.

```sh
python -B window/run.py . /path/to/station-root rebuilt_windows
```

## Fitting and checks

The +42 h analysis uses archived historical verification times ending at 1800 UTC in 1997–2016, with 4074 distinct dates. It repeats the original historical training procedure across all five files. Within each of five consecutive four-year validation folds, both the type 8 historical 95th percentiles and the regression are estimated using the other 16 years. Country intercepts use the largest penalty within 0.1% of the minimum mean scaled continuous ranked probability score across the five folds. The candidate penalties 0, 0.01, 0.1 and 1 gave means of 0.11824293, 0.11824068, 0.11836248 and 0.11850787, respectively. The selected penalty was 0.01. All 20 validation fits and the final fit converged. The full training sample contained 463,260 station–dates at 116 sites. validation.csv and final.csv give the fit diagnostics and parameters. Fold 0 indicates the final fit. thresholds.csv compares the historical thresholds retained for the two periods.

The +48 h model retains its own historical thresholds and original coefficients. Both scores use the day of year at the corresponding verification time, negative observations set to zero, and the intersection of Dutch sites with observations in both windows. The +42 h scores and the +48 h scores are computed with two equivalent gamma formulas. The script checks counts, observed and forecast means in both windows and +48 h score differences against events/results/dutch_dates_per_lead.csv over all 730 dates. The tolerance is 0.0000001 mm for the archived summaries.

## Interpretation

D is the regression score minus the finite-size-adjusted raw score, in millimeters. Negative values favor regression. D_equal_window_mean_mm is the arithmetic mean of two six-hour threshold-weighted scores expressed as differences. Each period uses its own historical thresholds. This quantity cannot be interpreted as the score for accumulated precipitation over 12 hours.

cases.csv covers the two dates used for the maps and the second August verification date. groups.csv summarizes 20,094 paired Dutch station–dates by station–date weighting. The selected group comprises 54 dates on which observed and forecast network means, summed over the two windows, both reached at least 3 mm. The late group has a wetter first window in the observations and a wetter second window in the forecast. The early group has the opposite ordering. The late_no_Aug10 group excludes the date ending at midnight on 10 August 2018. These comparisons were selected after observing the events and serve as descriptive diagnostics only.
