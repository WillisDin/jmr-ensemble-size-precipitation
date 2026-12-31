# Archive workflow used for the manuscript

The commands below document the workflow for the original internal reproduction archive. See [the public-edition notes](EDITION.md) for the files in this release and the original inputs required for a full replay.


Wanfeng Ding, Pengxin Lin, Kaicheng Huang and Hanif Bhuiyan  
*Ensemble Size and the Apparent Skill of Postprocessed Six-Hour Precipitation Forecasts*  
Corresponding author Wanfeng Ding

## Author contributions

Wanfeng Ding proposed comparing additional postprocessing methods and extending verification to later years and new stations. He coordinated the revision of the manuscript. Pengxin Lin contributed to the original station-based evaluation of six-hour precipitation forecasts and interpreted the results for heavy precipitation. Kaicheng Huang checked the pairing of forecasts with observations by station and valid time and reviewed the sampling of ensemble members. Hanif Bhuiyan helped interpret the differences between the results for later years and those for the 51 new German stations.

## Relation to the preprint

The [EarthArXiv preprint](https://doi.org/10.31223/X53N65) lists Pengxin Lin, Kaicheng Huang and Wanfeng Ding in that order. The additional analyses are retrospective. The article explains the design and conclusions. Its short technical supplement gives derivations and sensitivity checks. This archive contains the numerical materials.

## Check the tables and rebuild the figures offline

In a fresh, writable copy of the extracted folder, run the following commands at the archive root. Both commands use only the files supplied here. Python 3.12, NumPy and pandas suffice for the tables. The figures also require Matplotlib.

```sh
python -B check.py
(cd figures && python -B plot.py && python -B plot5.py)
```

The first command checks the loss increments, decomposition, reversal counts, paired refits and verification sample sizes. It generates Tables 1–4 and S1–S7 from the stored estimates and compares every header and body cell with `article_tables/`. The output goes to `rebuilt_tables/`. A repeated run also checks the existing output. Table 4 gives the later test at the full network and at its 51 sites absent from model fitting. Table S5 compares thresholds. Table S6 gives annual and reporting contrasts. Table S7 uses the same full-input analog forecast as its starting point for three output rules. The sources for S6 and S7 are year7/annual.csv, reporting/results/summary.csv and independent/common_start.csv. Scores use millimeters, with the factor of 10⁻³ indicated where applicable.

The second command writes Fig1, Fig2, Fig3, Fig4, Fig5 and FigS1 in the `figures/` folder, each in EPS, PDF and 720-dpi PNG at 120 mm width. The script uses a noninteractive backend. It replaces earlier graphics with those names. Filenames omit the spaces and periods used in the captions.




## Sensitivity analyses for the revised comparison

* [Reporting coverage](reporting/README.md) checks the three methods after requiring Belgian reports and after excluding the entire Belgian file.
* [Output size](issuance/README.md) holds the historical neighbors fixed for each input, comparing two ways of issuing a finite set of forecasts from the same analog distribution.
* [Direct comparison](independent/README.md) keeps the full-input forecast identical across output rules and compares the two sets of 11 outputs using the same inputs and reference.
* [Analytical reference](support/README.md) replaces the sampled empirical reference by its conditional mean, with a parallel calculation for memberwise scaling. These analyses followed the first three-method comparison.

* [Size-matched analog libraries](analog7/README.md) use the same operational folds and training member sets as CSG.
* [Annual comparisons](year7/README.md) give paired results with three block lengths and individual initialization deletions.
* [Weather contrasts](weather7/README.md) compare the relative increase in CSG loss between days with high and low forecast exceedance counts.
* [Figure 1 intervals](points/README.md) show pointwise uncertainty at each ensemble size.

The additional checks use supplied numerical results only. Raw-input recomputation requires the source files identified in the individual instructions.

## Three distribution forecasts and new years

- [Historical analogs](alternative/README.md) pool station–dates within historical files. [Regional analysis](regional/README.md) gives the three-method comparison for Europe in Table 2 and the independent-year analysis in Table 4. It also explains the overlapping 2021 sample, the held-out German network, block lengths, case counts and all single-run omissions.
- [Dutch station selection](knmi/README.md) and [German station selection](dwd/README.md) document coverage and alignment. The derived German totals are attributed to Deutscher Wetterdienst, Climate Data Center, under CC BY 4.0. See the two records for data definitions and provider notices.

## Reproducing the expanded analyses

- [Full-ensemble check](baseline/README.md) gives the 26 regression coefficients in [parameters.csv](baseline/results/parameters.csv), their meaning in Eqs. (1)–(3), and the calculation of both CSG rows in Table 1. The short check uses daily sums and the original parameter records. Recalculation from the source forecasts requires the six station inputs.
- [Paired analysis](paired/README.md) supplies the empirical-reference changes, screen-specific ratios for Table 3, Dutch spreads, allocation and block-length checks.
- [Training](training/README.md) gives the matched training results in Section 3.4, paired differences, all five source files, eight quarters and equal-weight grids. The resampling holds fitted models fixed.
- [Weather groups](regimes/README.md) distinguishes the observed count used in Fig. 2 from both forecast counts. The new analysis uses the forecast probabilities across all 116 sites. The observed and available-site groups have different purposes.
- [Duration](duration/README.md) checks the earlier Dutch results, the omission of single days and the 12-hour experiment. Rebuilding the adjacent windows needs the 20 complete EUPPBench stores, including forecast steps 18 and 42 h, in either edition. No interpolation of missing six-hour periods is used.
- [Spread](spread/README.md) evaluates a mean adjustment to log spread.

The root check runs the eighteen lightweight checks without downloading data. Use the linked instructions to reproduce the experiments from source inputs in a separate working directory. All estimates, splits and sensitivity analyses added after the preprint are retrospective.

## How to trace a result

- `package/inputs_local/inputs/outputs/models/` contains the two sets of frozen CSG coefficients. M2 denotes censored, shifted gamma regression. RAW denotes the raw ensemble on the same member set. The file label `fair` denotes the finite-member adjustment. The expectation over uniform subsets conditions on the full ensemble.
- `package/inputs_local/results/` contains the score panels, subset scores, daily components and member selections. The index of the control is 0. Each of the 100 selections per lead is held fixed across the panel. `package/tables/` contains the frozen-forecast checks. See `model_scores.csv` under `results/` for Table 1 and `raw_design_expectations.csv` under `tables/` for Table S1.
- `models/overview.csv` and `models/joint_overview.csv` summarize the seven separate refits per lead in Tables 3 and S4. The archived coefficients remain fixed in the primary comparison. See `models/README.md` for the masks, denominators and experiments on adapting the model to smaller inputs.
- `mechanism/size.csv` supplies Fig. 1. The 100 nested member sequences are in `mechanism/trajectory.csv`. Each sequence has a common 11-member anchor and reaches the full 51-member forecast. `mechanism/spatial.csv` supplies Table S2. `mechanism/decompose.csv` supplies Table S3. The latter averages over all six orders of changing the three predictors. The active-day rows here sum empirical probabilities over sites with observed outcomes. The separate forecast-based analysis in `package/tables/forecast_days.csv` counts eligible forecast sites without requiring an observed outcome.
- `package/tables/unrestricted.csv` supplies Fig. 2 and all 116 episode omissions per lead for the frozen forecast. Each omission uses the full-ensemble ranking on the retained sample. For the separate refits in Table 3 the dates 10 and 11 August 2018 are removed together without reclassifying the episodes.
- `events/results/` contains hourly profiles, six-hour station means and selected station-level observations and forecasts for Figs. 3 and 4. `events/data/era5_*.npz` supplies the reanalysis in Fig. S1. `figures/outlines.json` contains clipped Natural Earth boundaries.
- `qc/tables/` holds the Belgian record-availability masks and exception counts. The `explicit6` screen adds a duration code. The Luxembourg station in the Belgian file is outside the RMI match.
- `external/reference/scores.csv` supplies the daily 2021 comparison. Use `mode=plan`. The screened fit uses `fit=report` and the historical fit uses `fit=frozen`. Members are numbered 1 to 50 in this calculation. The control is excluded. The same valid station–dates enter the full and reduced means. The separate cross-check of the station extraction uses 24 initializations in 2018.

## Replay individual analyses

Read [EDITION.md](EDITION.md) first. Additional source inputs must be restored for the analyses below. Each section of EDITION.md lists its own inputs. The original environment used Python 3.12, NumPy 2.3.5, SciPy 1.18.1, pandas 3.1.2, PyArrow 27.0.0, Zarr 2.18.7 and Matplotlib 3.11.2. Optional retrieval uses additional software described in the individual folders.

Run the appropriate commands from the archive root of a disposable copy. Use new output directories. The mechanism scripts replace derived CSVs in their own folder. The event scripts write to `events/replay/`. The external scripts check their results against `external/reference/`. Several scripts read the stored reference coefficients, estimates or masks even when separate replay folders exist. These commands therefore check specific stages of the analysis. Changing a dataset requires explicit propagation to each later stage.

```sh
python -B package/reproduce.py replay_original
python -B qc/audit.py package/inputs_local replay_qc
python -B models/run_models.py package/inputs_local qc/tables replay_models --jobs 4 --knmi external/knmi_replacement.csv.gz
(cd mechanism && python -B analyze.py && python -B curve.py && python -B calibrate.py)
(cd events && python -B case_diagnostics.py data replay && python -B dutch_two_windows.py data replay && python -B verify.py results replay)
(cd external && python -B run_offline.py)
```

The estimates may differ in their last digits across numerical libraries. The member draws share the same weather sample. The availability experiments describe sensitivity to data coverage.

## Sources and terms

Provider terms apply separately. Retain their notices and consult the relevant terms before redistribution. The [EUPPBench station archive](https://doi.org/10.5281/zenodo.7708362) supplies the original forecast and station data. See `package/archive_license.txt`, `data_access/README.md`, `events/README.md` and `qc/README.md` for national services, observations and transformations. The ECMWF ensemble forecasts from the TIGGE archive via WeatherBench 2 were subsetted, differenced and converted to millimeters. See `external/DATA_NOTICES.md` and `external/LICENSE_TIGGE.txt`. The [ERA5 single-level fields](https://doi.org/10.24381/cds.adbb2d47) contain modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any use of that information. Outlines are clipped from [Natural Earth](https://www.naturalearthdata.com/) 1:10m Admin 0 Countries, public domain. The maps show station locations.

## Additional verification of processor loss

Section 3.4 reports changes in the regression’s own score. Table 3 reports changes in loss, the ratio and counts of reversals under the adjusted reference. See `models/report_loss.csv` for the original-design and report-screened separate refits. For each of 100 fixed uniform subsets, the calculation uses the same sites and dates at 11 and 51 members. The two masks retain all cases or omit the network observations ending on 10 and 11 August 2018. The intervals resample verification weeks and stations within national files in 5000 paired replicates. Scores and differences are in millimeters.

The lightweight check calculates each mean from the archived contrasts and subset scores. To verify all intervals with the station inputs in place (see EDITION.md), run `python -B models/report_loss.py` from this directory. The program prints the eight rows and checks the subset means. It uses the stored fits and verifies both leads without re-estimating coefficients. The check also counts the 2021 Dutch subsets with increased processor loss and reversed rankings using `external/reference/draw_stats.csv` and `external/reference/scores.csv`, then compares the signs of station errors in Fig. 4. The shares of the total loss increases attributed to exceedance cases in Section 3.2 use the unrounded values in `mechanism/decompose.csv`. For each lead, divide the product of the exceedance count and its mean CSG change by the product of the all-case count and its mean CSG change.


## Additional tests of the ranking and the loss

`extra/thresholds.csv` gives the eight rows of Table S5, using the original model for 2017–2018 and the same member selections at each lead. The columns named `above_strict` and `above_tol_1em9` are secondary counts based on y > t and y > t + 1e-9 mm, respectively. Apparent ties can differ at floating-point precision. Both are diagnostics only. The continuous score integrates over all cases. The 0-mm limit gives ordinary CRPS. The fixed 5- and 10-mm limits change only the integration threshold. See `extra/thresholds_plan.md`. The script `extra/ties.py` reproduces the original episode deletions and tests the effect of ignoring excesses no greater than 1e-9 mm when labeling station events. See `extra/ties.csv`.

`rank/results/` gives weather-resampling distributions of counts with member IDs fixed. See `rank/README.md` for the full, paired design. The weather summaries describe sensitivity to resampling days and must not be read as probabilities for new storms. Running `check.py` verifies stored counts and score identities offline. The additional commands below require the station arrays and the Dutch inputs described in `EDITION.md`. Run from the archive root, using new destinations.

```sh
python -B extra/thresholds.py . rebuilt_thresholds.csv
python -B rank/rank_weather.py . rebuilt_weather
python -B extra/ties.py . rebuilt_ties.csv
```

In the numerical edition the complete station inputs must be restored first. The member index files and fixed fits are included. The stored precision of the archived data can affect the last few decimal places when millimeters are calculated before or after conversion to double precision. Compare scores with an absolute tolerance of 1e-9 mm.

## Loss ratios, reporting and matched training

The primary analysis retains the 11-member historical training fit. These four extensions are retrospective.

- `extra/ratios.csv` compares the mean change in CSG loss across the archived 100 draws with the expected change in empirical raw loss under uniform sampling. For the full set the mean empirical minus adjusted raw score times (N/m − 1) gives this denominator exactly. Each fixed-site resample recalculates both means. The columns lo and hi use the same 5000 paired weather resamples as the ranking diagnostic. The separate Monte Carlo error, mcse, measures variability of the estimated ratio across random member selections, conditional on the weather. It is the standard deviation of the 100 subset loss increments divided by 10 and by the analytical denominator. The column adj_mean uses the actual raw subsets. The column adj_centered substitutes the expected adjusted raw score, leaving the model numerator estimated over 100 draws.
- [Training on the operational quarters](matched/README.md) records 64 fits and their convergence checks, the losses in each omitted quarter and the results for three training sequences.
- [Belgian neighbors](belgium/README.md) describes the historical and operational matches for the comparison of missing reports with recorded zeros. It requires historical station extracts and RMI reports for a full replay.
- [Adjacent six-hour windows](window/README.md) describes the separate +42 h fit and its comparisons with +48 h at the same sites. The +42 h slice requires the 20 original EUPPBench station Zarr stores, even in the author archive. They are not included here.

After restoring the requisite inputs, run these commands from the archive root, using new destinations.

```sh
python -B extra/ratios.py . rebuilt_ratios.csv
python -B belgium/neighbors.py . rebuilt_belgium
python -B matched/run.py . rebuilt_matched
python -B window/run.py . /path/to/station-root rebuilt_windows
```
