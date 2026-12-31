# Where the increase in upper-tail loss occurs

This retrospective diagnostic uses the original forecasts, 116 sites, 730 daily initializations in 2017–2018, and 100 archived uniform subsets of 11 from 51 at each lead. The forecast labels use the complete 51-member ensemble. The full forecast would need to be available before using these labels. They are not a prescription for allocating members before running an ensemble.

## Reproduction

Run from the archive root. The first command uses the supplied date labels and daily score totals in either edition. The second requires the six station extracts and two augmented score panels described in EDITION.md, and a new destination.

```sh
python -B regimes/check.py
python -B regimes/run.py . rebuilt_regimes
```

Python 3.12, NumPy and pandas suffice for the first command. The second also uses SciPy and PyArrow. It replays the regression scores of all 100 draws and the complete ensemble from the station data. The independent check uses the stored daily totals and direct resampling indices. Small differences reflect rounding and the precision of the archived arrays.

## Three definitions of a selected date

Each record in results/daily_flags.csv corresponds to an interval ending at 0000 UTC on valid_utc. The three labels in results/counts.csv answer different questions. All station–date counts refer to the cases with complete verification data.

| Date rule at a cutoff of five | +24 h days | +24 h cases | +48 h days | +48 h cases |
|---|---:|---:|---:|---:|
| At least five observed exceedances | 221 | 25,444 | 220 | 25,328 |
| Forecast sum at sites with observations | 187 | 21,526 | 184 | 21,177 |
| Forecast sum at all 116 sites | 188 | 21,641 | 184 | 21,177 |

- observed_ge5 counts gauges with an observed total strictly above the local historical 95th percentile. This is the event rule in package/influence.py. It gives 116 maximal runs at each lead. The script checks all start and end dates against package/tables/unrestricted.csv.
- forecast_valid_ge5 reproduces the historical active row of mechanism/decompose.csv. It sums raw member exceedance probabilities only over cases with observations. This label is separate from the observed episodes.
- forecast_all_ge5 uses the forecasts at all 116 sites, including sites without observations that day. Only this last definition enters results/groups.csv. On 28 May 2018 at +24 h, 244 member–site exceedances at verified sites became 260 across all sites. That single date explains the 115 extra cases.

For the last rule the sum is the expected number of exceedances under the raw ensemble. We sum integer votes and compare against 51 times the cutoff. Votes are counted using strict exceedance at each site. Summing station probabilities as floating-point numbers in the earlier package/tables/forecast_days.csv classified the sole +48 h boundary case, 8 February 2017, just below three. It has exactly 153 votes and belongs to the upper group here. The legacy_ge3 column documents that difference. At five and seven both conventions agree.

## Quantities and intervals

For cutoffs of three, five and seven, high includes equality. Every verified case on a date enters the same group. The labels stay fixed across all 100 subsets. The group means weight each station–date equally.

- change is the average regression loss at 11 members minus that at 51, in mm.
- expected_emp is the exact expected increase in empirical raw loss in mm, averaging over uniform member sampling. At each station–date it equals (1/11 − 1/51) times the sum of absolute differences of the 51 member excesses over unordered pairs divided by (51 × 50).
- ratio divides change by expected_emp. loss_fraction divides change by the full-input regression loss in the same group. Both are ratios of means. The smaller raw loss increment in the low group affects the ratio.
- net_share divides the sum of regression loss increments in the group by the net sum across all cases. It measures the contribution to the net increase, not the share of the full score.
- change_contrast, ratio_contrast and fraction_contrast subtract the low group from the high group for change, ratio and loss_fraction, respectively.

The lo and hi columns give 2.5th and 97.5th percentiles from 5000 paired fixed-site resamples of circular seven-day blocks within each initialization year and quarter, seed 20261027. The final block is truncated to the original quarter length. Groups share day multiplicities and all denominators are recomputed. Intervals are pointwise, conditional on fits, thresholds, station network and member draws. Concentration of the absolute increment does not imply that the fractional loss increase is larger on days with greater forecast activity.
