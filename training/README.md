# Training conditions, skill and spatial weighting

This retrospective comparison uses the same unscreened 84,111 station–dates, historical thresholds and 100 uniform subsets of 11 members for each lead. The member selection for a given draw stays the same across all stations and dates. All three conditions use the same censored shifted gamma regression. Scores measure upper-tail loss in millimetres. Lower loss is better.

## Reproduction

Run from the archive root. The first command works offline in either edition with Python, NumPy and pandas. It reconstructs all paired intervals from the daily sums and checks the national totals, quarterly means and grid weights against the supplied CSV files. It also compares the scores with the historical and cross-fitted reference tables.

```sh
python -B training/check.py
```

The following commands require SciPy and the restored station extracts described in the archive instructions. Use a fresh output directory. The calculation reuses the archive's model and resampling code. It needs no network access, geographic data service or projection library.

```sh
python -B training/run.py . replay_training
python -B training/check.py . --results replay_training
```

The replay reads the five national station files in `package/inputs_local/evidence/`, historical coefficients and member selections in `package/inputs_local/`, thresholds in `models/thresholds.csv` and 64 fitted coefficient vectors in `matched/results/fits.csv`. It checks date and station alignment, training and holdout counts, and all 100 historical subset scores per lead. It converts metres to millimetres in double precision. The lightweight check allows 10⁻⁷ mm for comparisons with older daily means stored at different precision and 10⁻¹⁰ for the summary comparisons. Verifying individual site assignments or recomputing individual scores requires the full replay.

## Training and verification

| Label | With 51 forecast members | With 11 forecast members |
| --- | --- | --- |
| `frozen` | Historical 11-member reforecast fit | Same historical fit |
| `matched` | Held-out 51-member fit | Mean loss from three held-out 11-member fits |
| `fixed51` | Held-out 51-member fit | Same fold's 51-member fit |

The two operational comparisons use the eight initialization year-quarters of 2017–2018. For each lead and omitted quarter, the archive contains one fit on all 51 members and three fits on daily 11-member selections. The latter use base seeds 201731, 201732 and 201733 plus the lead in hours. Training excludes the test quarter and the seven adjoining days on each side where available. Other quarters can occur after the test dates. These retrospective folds do not represent a past-only forecasting sequence. See [the training procedure](../matched/README.md) for estimation details.

Each test date enters only its own held-out fold. The three 11-member scores receive equal weight after scoring each fitted distribution. Averages over member draws precede skill calculations. Neither replay nor resampling refits coefficients. Differences between the historical and operational fits also reflect different training periods and samples.

For each lead, 5000 replicates draw circular seven-day blocks of initializations independently within each year-quarter, using NumPy's default random generator with seed 20261027. The last block is trimmed to preserve each quarter's length. The same day indices apply to every station, member draw, fit and reference. Each retained station–date has unit weight. Each replicate divides the resampled totals by its own sample count and recomputes all ratios and paired contrasts. The `_lo` and `_hi` columns give the 2.5th and 97.5th percentiles. These pointwise intervals condition on sites, fitted coefficients, training selections, test draws and thresholds. They describe weather variability with overlapping training folds held fixed.

## Tables and units

- `results/summary.csv` gives the six lead-by-training comparisons. `L51_mm` and `L11_mm` are mean regression losses. Their reduced-minus-full difference is `dL_mm`. The raw empirical forecast losses are `raw51_mm` and `raw11_mm`. The second averages actual subset losses.
- `expected_emp_mm` is the analytical increase in empirical raw loss under uniform sampling without replacement. For each case, take the mean absolute difference between distinct full-ensemble members' positive excesses over the local threshold, divide by two, then multiply by (1/11 − 1/51). The column `ratio` divides the mean regression loss change by this mean analytical increase. It is a fraction. A value of 0.37 means 37%.
- `D51_mm`, `D11_mm` and `D11_fixed_mm` subtract the applicable raw reference from regression loss. Their references use 51, 11 and 51 members, respectively. Negative values favor the regression. The corresponding skill levels `skill51_pct`, `skill11_pct` and `skill11_fixed_pct` equal 100 times one minus the ratio of the two mean losses. The columns `change_pp` and `change_fixed_pp` subtract full-input skill from each reduced-input skill, in percentage points.
- `results/contrasts.csv` gives the first training condition minus the second. Ratio differences use percentage points, so a difference of 0.05 in the fractional ratio appears as 5. Each difference uses paired replicates.
- `results/daily.csv` contains station counts and sums of scores by initialization date. `fit51_full` and `fit51_reduced` use the same 51-member training fit. `fit11_reduced` averages the three 11-member training fits. The `frozen51` and `frozen11` columns both use the historical fit.
- `results/sensitivity.csv` gives descriptive point estimates by national source file, initialization quarter and spatial weighting for the historical and matched fits. File labels retain the provider grouping, including the Luxembourg station in the Belgian file. Counts denote contributing station–dates and distinct stations. The `cells` field is zero for non-grid rows.
- `results/cells.csv` contains the station–date means of the indicated loss terms in each occupied grid cell. Each grid result first averages the loss terms equally over occupied cells and then calculates the loss change and ratio. No unobserved area is imputed.

## Grid convention

The grid follows the equirectangular approximation in `mechanism/analyze.py`. For longitude λ in degrees east and latitude φ in degrees north, the projected coordinates in kilometres are x = 111.2 λ cos(50°) and y = 111.2 φ. The two cell indices are floor((x + Δx)/200) and floor((y + Δy)/200). The unshifted grid `x0_y0` has 14 occupied cells. Three sensitivity grids add 100 km to x, y or both. These nominal 200 km squares give equal weight to occupied projected cells. The approximation does not preserve area exactly. The earlier spatial bootstrap in the archive uses the same tiling with a different weighting estimand.
