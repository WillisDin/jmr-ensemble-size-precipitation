# Size-matched analog libraries

This supplementary, retrospective analysis repeats the size-matched 2017–2018 CSG comparison using the 100-neighbor analog forecast. The historical thresholds, station scales, feature weights, search by national file, outcome normalization and equal forecast weights follow the original analysis. The library in this comparison contains operational cases outside the test fold. Comparing this design against the historical-library result also changes the years, sample size and source of the forecasts.

For each lead time, each of the eight initialization year-quarters forms one test fold. The library excludes that entire quarter and seven days on either side where available. Only the training records supply analog outcomes. Other quarters can include later dates. The experiment measures retrospective transfer across quarters with overlapping training sets. It cannot establish prospective performance.

The 51-member library uses all members on every training day. Each of three 11-member libraries uses a daily subset shared across stations, with the CSG training selections from seeds 201731, 201732 and 201733 plus the lead time in hours. Within each fold and file, ties at the neighbor cutoff use a reproducible random priority independent of outcomes. The generator uses 20261229 plus the lead in hours and the zero-based file index, with library rows ordered by date and then station. The same priority applies to all four libraries on that fold. A direct check of distances and the pairwise score formula covers one query per lead, fold, file and library.

Each reduced library processes the original 100 uniform test draws. The reported loss averages the scores across libraries and draws before the skill calculation. The CSG and raw scores come from the daily sums in [the training comparison](../training/README.md). The analysis uses every original station–date once per lead for the pooled means. All methods share the same test dates, sites, lead times, member selections and thresholds.

For each lead, 5000 paired replicates draw circular seven-day blocks of initializations within year-quarters. All methods share the same day weights from the original training experiment. Each replicate recalculates ratios and differences. The pointwise 95% percentile intervals condition on stations, thresholds, training libraries, fitted coefficients and member selections. They represent weather variability, without retraining in each replicate.

## Reproduction

Run from the archive root. Either archive supports verification from the daily scores using Python, NumPy and pandas.

```sh
python -B analog7/check.py
```

The following commands require SciPy, the restored EUPPBench extracts under `package/inputs_local`, and a fresh output directory. Add `--parallel` to the first command to run the two leads in separate processes.

```sh
python -B analog7/compute.py . replay_analog7
python -B analog7/check.py . --results replay_analog7 --write-new
python -B analog7/check.py . --results replay_analog7
```

## Tables

- `results/daily.csv` reports station counts and the daily sums of the analog scores. The column `a0` uses the full-input library. Each other score column carries the training seed and averages across all 100 test draws.
- `results/summary.csv` reports pooled statistics for the average of three scores (`avg11`) and for each library separately. The columns ending in `_lo` and `_hi` give the interval endpoints. Losses are in mm, skills in percent and skill changes in percentage points. The reduced-minus-full loss change is `dL_mm`. The column `ratio` divides that change by the analytical expected raw loss increase and expresses the result as a fraction. The change in skill against the same-size raw forecast is `change_pp`. The change against the 51-member empirical reference is `change_fixed_pp`. Paired contrasts subtract the matched CSG change from the analog change.
- `results/quarters.csv` gives the eight fold estimates at each lead for the matched CSG and analog comparisons.
