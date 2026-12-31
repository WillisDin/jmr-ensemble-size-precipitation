# Belgian reporting sensitivity across three forecasts

These retrospective checks apply the two coverage rules specified in [plan.md](plan.md) to all three forecasts at 24 and 48 h. They retain 2017–2018 initializations and the original 100 draws of 11 from 51. Every method within a rule uses the same inputs, verifying cases, empirical reference, observation threshold and lead-specific historical dates. The primary 24-h comparison in the preprint uses its original sample and uncertainty calculation.

## Coverage and training

* **archived** reconstructs the original analysis with 116 sites. All three forecasts and both raw scores are checked against Table 2 material.
* **report** requires a matched numerical midnight report at 28 Belgian sites in both training and verification. The source amount still comes from EUPPBench. The mask accepts all duration codes, as in the corresponding Table 3 rule. Luxembourg station 06590 has no matching feed and is unchanged in this test.
* **drop29** removes all 29 sites in the Belgian file, including 06590, in training and verification. It leaves 87 sites in the other four files.

The CSG forecasts use the original coefficients in the archived comparison and the existing separately tuned historical fits in models/direct_fits.csv and models/drop29_fits.csv for the other rules. See [refit documentation](../models/README.md). The scripts recompute the site thresholds from 1997–2016 with the type-8 quantile and check them against each fitted model. They construct one historical analog library and one scaling factor per file and lead from the eligible historical station–dates. The report screen changes the Belgian library, threshold estimates and multiplier. Its nearest-neighbor tie breaking uses the same seed and candidate order convention with the shortened pool. No other file depends on that library or factor. Removing Belgium therefore leaves four unchanged analog and scaling fits. CSG shares coefficients across files and is separately refitted for each rule. The table calculations here promote source forecasts to double precision before conversion to millimeters, matching the original three-method comparison. Earlier CSG-only refit scoring converted the single-precision forecasts to millimeters before promotion. The check allows for this rounding difference.

## Reproduction

Run all commands from a fresh archive root. The first check uses only Python, NumPy and pandas. It independently recomputes block intervals by indexing the daily score vectors, checks all 100 original member draws, and verifies the consistency of the reported quantities across files.

```sh
python -B reporting/check.py
```

A full replay uses SciPy, the five country arrays and historical coordinate NPZ file under package/inputs_local/evidence, and qc/tables/record_mask.csv.gz. See [EDITION.md](../EDITION.md) for input availability. The program opens two worker processes and writes a new directory. The final command uses an alternative implementation of the two analytic empirical loss increments with historical panel functions from models/csg.py.

```sh
python -B reporting/recompute.py . reporting_rebuilt
python -B reporting/stats.py . reporting_rebuilt
python -B reporting/local_effect.py . reporting_rebuilt
python -B reporting/check.py . reporting_rebuilt
python -B reporting/manual.py . reporting_rebuilt
```

## Output guide

* [Training](results/training.csv) lists counts, historical totals and multipliers. Rows with report equal to one use the numeric report screen. The other four files are identical in all designs.
* [File and day sums](results/file_daily.csv.gz) and [member draw sums](results/file_draws.csv.gz) contain scores aggregated over sites. Suffixes f and r mean full and mean reduced losses, respectively. Raw expected and scaled_exp are the expected increments under uniform input subsetting without replacement.
* [Summary](results/summary.csv) gives loss in mm, changes in skill in percentage points and score ratios as fractions. Columns L_full, L_11 and delta give mean scores over 51 and 11 inputs and their difference (11 minus 51). Columns skill_pp and fixed_pp use, respectively, a same-size and a full-size empirical reference. Each skill is a ratio of mean scores. The same_exact_raw column replaces only the reduced empirical reference by its analytic expectation. For scaled members, expected_input_skill_pp also replaces the scaled empirical loss by its exact conditional expectation. The paired Monte Carlo standard error mc_skill_pp holds cases and models fixed.
* Intervals use 5000 common resamples of circular seven-day initialization blocks within each calendar-year quarter. Model fits, stations and input selections remain fixed. Suffixes lo and hi give pointwise 2.5th and 97.5th percentiles. Columns ending in vs_archive pair the screened and original estimates on sampled dates. The sample composition, thresholds and training change together. These contrasts cannot establish which missing reports correspond to zero precipitation.
* [File-specific point estimates](results/by_file.csv) are descriptive and may have different signs from pooled results. The archived Belgian file includes the Luxembourg site.
* [File-specific scaling intervals](results/scale_files.csv) were added after inspecting the pooled sensitivity results. They use the same time blocks to show within-file differences. The report-minus-archive change at the Belgian file pairs dates and allows coverage, thresholds and scaling factors to change jointly. The unchanged files have the same point estimates under all rules. These local results are exploratory. No simultaneous confidence levels are implied.
