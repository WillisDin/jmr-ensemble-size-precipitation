# Reproducing the historical refits

This directory provides the retrospective sensitivity analyses for the six-hour precipitation study. The previously reported model and its fixed-parameter replay are separate. Here every historical fold is independently fitted. All stations from a file use that file’s original group for the intercept and station bootstrap, including code 6590 in the Belgian file when present. A model comparison always uses the same station-dates on both sides.

## Running the analysis

The supplied results were computed with Python 3.12, NumPy 2.3.5, SciPy 1.18.1 and pandas 3.1.2 in the study environment. They do not call the original project code or any network service. Put these scripts together. Point the command at the unchanged original evidence, the observation audit tables, and a **new** results directory. The last argument enables the additional Dutch sensitivity.

```sh
python3 -B run_models.py INPUTS_LOCAL QC_TABLES NEW_RESULTS --jobs 4 --knmi KNMI_REPLACEMENT.csv.gz
```

The first six rules can also run without the KNMI replacement table. The following data are required.

- `INPUTS_LOCAL/evidence/` holds the five country files ending in `_steps24_48.npz` and `official_reforecast_coordinates.npz`.
- `INPUTS_LOCAL/inputs/outputs/models/` contains `step24_m2_summary.json` and `step48_m2_summary.json`. The archived mean cross-validation losses are read only after fitting the folds. No earlier coefficient or test score initializes a historical fit.
- `INPUTS_LOCAL/results/` contains `step{24,48}_{original_unrestricted,control10}_subsets.json`, four files in total.
- `QC_TABLES/` contains `station_mask.csv` and `record_mask.csv.gz`. The latter is an availability table with station ID, midnight validity date and reporting duration code for records with a numeric rainfall amount. The input station observations continue to come from the original country arrays.
- The optional KNMI table contains unique `station_id`, `valid_date` and nonnegative `amount_mm` entries. Only existing finite observations at the same key can be replaced. Original missing cases remain missing.

The code opens generated CSVs in exclusive-create mode. A new run uses new checkpoint and detail directories. Do not reuse checkpoints with another source or configuration. Scores and differences are in millimetres except the dimensionless, scale-normalized objective and the relative CV gap in percent. Regressions are numerical fits, so small differences between numerical libraries or processor architectures are expected.

## Where to find each result

| File group | Contents |
|---|---|
| `overview.csv` and `joint_overview.csv` | Compact index by rule and lead. Columns ending in lo and hi give the same paired percentile limits as the contrast tables. Min and max for adaptation refer to the three training seeds. |
| `cv_folds.csv`, `cv_choices.csv`, `fits.csv` | Original station rule and 300-record stress test. Folds include station counts, sample counts, objective, validation loss, convergence and parameters. Choices include the archived benchmark averages for comparison. |
| `rmi_cv_*.csv`, `rmi_fits.csv` | Historical start dates of public Belgian series. Verification cases are unchanged. |
| `thresholds.csv`, `contrasts.csv`, `rank.csv`, `subsets.csv`, `adapt.csv` | Station thresholds, full comparisons and nested member tests, summary and draw-level rankings, and adaptation draws for the three rules above. |
| `direct_*.csv` | Both direct availability tests. Rule `report` retains records with a numeric paired report. Rule `explicit6` also requires period code 1. At 28 sites, the rule is applied to training, fold validation and final verification. Other sites remain unchanged. |
| `drop29_*.csv` | Full exclusion of the 29 stations in the Belgian file, including code 6590. The remaining 87 sites use four file groups. |
| `joint_*.csv` | The direct availability rule with matched, trace-adjusted KNMI totals in training and verification. The counts file records both changes to signed amounts and changes after the original zero clipping. In `joint_coverage.csv`, `source` counts all available Dutch records and `eligible` additionally requires a historical station q95. |
| `draws.csv` | The 100 control-plus-ten draws and their nested control-plus-four selections for size adaptation. These are separate from the archived 11-member draws. |
| `crossed_targets.csv`, `direct_crossed_targets.csv`, `joint_crossed_targets.csv` | Paired decompositions. The first two include a fixed-penalty comparison. The direct comparison also identifies the effect of changing the evaluation denominator. The joint comparison isolates observed-amount, threshold and forecast changes. |
| `audit.csv`, `expectations.csv` and joint counterparts | Verification of objectives, directional derivatives, model selection and draw counts. The expectations tables distinguish exact RAW design means from Monte Carlo means. |

## Interpretation and numerical checks

The original 116-station design is independently refitted here using all eligible training data. The original archived fit remains the source of the preprint’s primary result. The independent optimizer gives slightly different coefficients. Do not combine one fit’s point estimate with another fit’s interval.

The fitting code reads original valid dates in 1997–2016. It derives station percentiles, scaling and the long-zero exclusion separately in each training fold. Four consecutive years are held out in each of five folds. No weather from 2017 onward enters the tuning objective. On the screened panel the five training folds retain 101, 100, 101, 99 and 99 sites. The final fit retains 99. The nominal 116 and 99 thus refer to final verification.

For each fit, a deterministic training-only pilot of 10,000 rows gives starting values and an approximate curvature matrix. An invertible coordinate change preconditions the full-data optimization. It does not regularize the fitted parameters beyond the stated penalty. Shape derivatives use a symmetric relative step of 10⁻⁵. Scale and shift derivatives use homogeneity and the gamma survival function. The optimizer uses L-BFGS-B with maximum 160 iterations, transformed-gradient tolerance 8 × 10⁻⁷ and relative loss tolerance 10⁻¹². Every reported full fit and fold fit must converge with a maximum absolute gradient below 10⁻⁵ in its free coordinates. Pooled fits share a single intercept. The drop-29 fit omits the absent group from the penalty and coordinate basis. Its empty parameter slot is retained for file compatibility.

Each score contrast uses 5,000 paired draws of verification calendar weeks and stations with replacement within the retained file groups. Weeks run from Monday to Sunday. A draw uses the product of week and station multiplicities and divides by its actual eligible station-date count. The 95% intervals condition on training, membership rules and selected draws. They do not include repeated fitting or uncertainty in the observational screen. They are pointwise across retrospective tests.

For `rank.csv`, a reversal counts an 11-member M2-minus-RAW point difference with opposite sign to that panel’s 51-member contrast. The fraction is descriptive of the selected subsets, which share forecasts and dates. The change column subtracts the full-51 comparison. The intervals around a subset mean and around its change from full-51 answer different questions.

For adaptation, `unchanged5_vs_11` compares an unchanged 11-trained model on five versus 11 inputs. `matched5_vs_unchanged5` isolates refitting on the **same five inputs**. `matched5_vs_11` measures the residual difference after matching. Each matched score is the average loss across three separately fitted models. Each test draw is held fixed across dates. The reported Monte Carlo standard error is the sample standard deviation of paired test-draw contrasts divided by 10. Per-seed results show sensitivity to the historical member draw. A 51-member historical reforecast was unavailable. This experiment cannot establish what a genuine 51-member refit would do.

The exact RAW design expectation averages member-to-observation and unordered member-pair distances using their inclusion probabilities. For uniform 11-of-51 selection the adjusted RAW expectation equals the full adjusted score. For a fixed control and ten random perturbations there are ten control–perturbation pairs and 45 perturbation–perturbation pairs. The `hybrid_contrast_mm` column subtracts this exact RAW expectation from a sampled M2 mean. It is a numerical sensitivity diagnostic. It does not replace the paired bootstrap contrasts or supply an exact expectation for the nonlinear model.

All extra rules are retrospective. Incomplete public coverage is insufficient to identify erroneous source observations. Changing station eligibility, observational coverage or a threshold changes the comparison itself. The matched-threshold and case-selection tables provide separate contrasts on a common denominator. Attribution depends on the order of the changes. See `PLAN.md` for the timing and scope of these tests.


## Counting Dutch observations

The historical benchmark contains 28 Dutch stations with a training threshold. A further station, code 340, has 334 and 335 verification records at +24 and +48 h but no historical threshold. It is excluded from all benchmark scoring. Code 242 contributes no records to either period. The 28 eligible sites contribute 20,093 and 20,094 verification station-dates, respectively. Their complete six-hour joins change 3,298 and 3,293 values relative to clipping the archived six-hour total at zero. This count excludes trace-only windows for which both conventions give zero. In training, 110,518 matches at each lead change 17,747 and 17,609 values after clipping. The original values at unmatched stations and times are retained.
