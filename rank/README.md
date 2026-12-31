# Sensitivity of ensemble rankings to the weather sample

This retrospective diagnostic uses the same 100 archived subsets, sites, thresholds, coefficients and verification cases as the corresponding member comparison. It only varies the initializations included in each weather resample. The loss is the threshold-weighted continuous ranked probability score in millimeters. Write D for the regression loss minus the adjusted raw loss and L for the regression loss alone.

## Replay

Run these commands separately from the archive root in a working copy. The first checks the original scores, counts and stored histograms with NumPy and pandas. The second reconstructs scores from station inputs with NumPy, pandas and SciPy and requires a new output directory.

```sh
python -B rank/check_counts.py
python -B rank/rank_weather.py . rank_replay
```

The replay requires the archived or restored station inputs in `package/inputs_local/evidence/`, `external/stations.npz` and the record mask in `qc/tables/`. The lightweight edition requires restoration of the source inputs before this second step. The replay reads `package/m2_replay.py` and `models/csg.py` for the existing scoring and station routines. It performs no downloads and holds the fits fixed.

The run checks every subset and full score against the source tables before summarizing the resamples. It also compares fixed-site interval endpoints with the archived seven-day results where those were originally reported. Small floating-point differences are expected. Compare the counts and quantiles directly and use an absolute tolerance of 1e-9 mm for scores.

## Calculation

- EUPP1718 covers 730 daily initializations in 2017–2018 and 51 members including the control. The subsets are the original uniform selections of 11 from 51, sampled separately for each lead. The frozen fit uses the archived parameters. The report fit uses the Belgian report requirement in both training and verification. The latter has fewer eligible cases.
- WB2021 covers 365 Dutch initializations in 2021 and 50 perturbations. The same 100 uniform subsets apply to both leads. Both fits use the same Dutch verification records and thresholds. The report requirement changes only the historical fit in this comparison.
- Each time sample draws 7-day blocks of consecutive initializations with replacement within each year and quarter. Wrap blocks at quarter boundaries and truncate the last block to retain the original number of days. Draw 5000 replicates with NumPy default_rng seed 20261027. Calendar weights are identical across fits for a given archive. Apply each set of day weights to all sites, all 100 subsets and the full ensemble. Divide weighted sums by the weighted count of valid station–dates.
- Recompute full D in each replicate. A reversal occurs only if the product of full D and subset D in that replicate is strictly negative. A loss increase occurs if subset L exceeds the full L. Summarize each count out of 100, keeping the paired forecast scores together. The mean loss change averages the 100 subset losses and subtracts the full loss.
- These are descriptive sensitivity checks. The sign rule is discontinuous at a tie, so the resampled counts do not provide calibrated confidence limits or probabilities for future storms. The draws share the same weather and cannot serve as independent weather observations. The exercise conditions on the sites, historical fits and member selections.

## Results

`results/rank_sensitivity.csv` gives original-case values and the distribution of counts over weather samples. `no_reversal` and `all_reversed` are the numbers of weather samples with zero and 100 reversals, respectively. Negative-D columns count replicates favoring the regression on the full and mean reduced comparisons. `positive_loss_change` and `positive_D_change` count positive changes in the corresponding mean scores across the 100 subsets. Quantiles use the smallest integer whose cumulative frequency reaches the indicated percentile. `results/rank_histogram.csv` stores all count frequencies from 0 through 100.

At +48 h, the EUPP1718 frozen fit gave 99 reversals in the observed sample. Of 5000 weather resamples, 1689 gave none and 140 gave all 100. The median was 22. The WB2021 frozen and report fits gave 2 and 93 reversals in the observed sample and medians of 7 and 20 over weather resamples. For every archive, fit and lead, the average regression loss increased in all 5000 resamples. This describes the direction of the average loss change across 100 draws. Individual draws can improve.
