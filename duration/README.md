# Dutch accumulation duration and date sensitivity

Run the checks from the archive root with NumPy and pandas.

```sh
python -B duration/check.py .
```

The checks use only the archived tables. They verify the fold counts, penalty choice and convergence flags, reproduce the station-weighted aggregates and leave-one-date-out results from daily summaries, and reconcile the Dutch 50-member and 11-member scores with the external comparison. A check of fit diagnostics does not repeat optimization.

## Refit and rescore

Use the archive environment with SciPy and Zarr 2.x. Supply the directory containing the 20 EUPPBench v1.0 station stores described in [data_access](../data_access/README.md). The two original lead slices alone lack the earlier six-hour amounts. Choose a new output directory.

```sh
python -B duration/run.py . /path/to/station-root /path/to/new-results
```

The script reads station stores directly, uses four fitting processes with one numerical thread each and writes eight CSV files. The precipitation inputs, reference fits and member draws remain unchanged.

## Design

For each 0000 UTC initialization, add precipitation over the six-hour intervals ending at +18 and +24 h, or at +42 and +48 h. Sum within the same member, run and station. Use the corresponding pair of observations, retaining complete pairs. Set small negative precipitation amounts to zero before addition. The summed amounts verify at 0000 UTC on the next or second day. Each pair spans 1200 to 0000 UTC.

Fit a separate censored shifted gamma model for each 12-hour target. The fitting panel covers five countries and 4,074 historical dates per lead ending in 1997–2016. Recompute the local 95th percentile from training totals with the median-unbiased quantile estimator in each of five four-year validation folds. Select the largest country penalty within 0.1% of the minimum mean validation score over folds. Refit on all historical cases with the corresponding full-training thresholds. Both leads selected 1. The historical ensembles have 11 members.

- `validation.csv` and `final.csv` report the 40 validation fits and two full fits. Fold 0 denotes the full fit.
- `thresholds.csv` gives the 12-hour thresholds and training counts at the 116 eligible stations per lead.
- `daily.csv` and `windows.csv` report 51-member Dutch results, including the control. L denotes the regression loss, R the adjusted ensemble loss and D their difference L − R in mm. The score concerns excess above each target's own threshold. The previous and last windows are six hours long. Only the +48 h comparison includes an existing fit for the previous window (+42 h). The previous-window score fields for +24 h are empty. The total always uses a separate 12-hour fit. Means across dates weight each station-date equally.
- `leave_one_out.csv` gives the extremes and number of sign changes when omitting each verification date in turn. Date selection uses the original full sample. The selected group requires Dutch mean 12-hour totals of at least 3 mm for both observations and the ensemble mean. This retrospective criterion selects 54 dates at +48 h and 55 at +24 h.
- `transfer.csv` and `draws.csv` repeat the final six-hour comparison for the 50 perturbations and the same 100 fixed 11-member draws as the external analysis. Draw numbers start at zero. A reversal requires opposite signs of D for that draw and the full set of perturbations. The fixed raw column compares the reduced regression against the 50-member adjusted score.

Aug10 denotes 10 August 2018 at 0000 UTC. The corresponding initializations are 9 August at +24 h and 8 August at +48 h. Jan13 denotes 13 January 2017 at 0000 UTC. Deleting Aug10 changes only the verification sample. It leaves the historical fit, thresholds and draws fixed.

The +48 h final six-hour difference changes sign only when 10 August 2018 is omitted, both across all dates and among the 54 selected dates. The 12-hour difference stays negative under every single-date omission. On 10 August, the mean 12-hour forecast was 18.22 mm and the observed amount was 11.10 mm. The forecast shifted precipitation toward the later interval and overestimated the total. Changing duration also changes the target, thresholds and fitted distribution. These comparisons cannot isolate a causal contribution of timing or amount. The omission ranges describe influence and do not provide sampling intervals.
