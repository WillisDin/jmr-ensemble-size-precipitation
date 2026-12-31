# Analogue ensembles for six-hour precipitation

This extension asks whether the cost of reducing forecast inputs and the paired changes in benchmark-relative skill occur with a second type of postprocessing. A historical observation distribution replaces the parametric distribution of the censored shifted gamma regression (CSG). This is a retrospective comparison. [PLAN.md](PLAN.md) records the choices made before scoring the alternative. The main CSG comparison retains its original status.

## Reproduction

Run the following command from the archive root with NumPy and pandas. It re-estimates all point values and intervals from the stored totals, checks the 100 draws and compares the CSG results with the archived reference calculations. It needs no network access.

```sh
python -B alternative/check.py
```

For a complete run, use the Python environment specified in the root README with SciPy and PyArrow. The numerical edition first requires the six input files and two augmented score panels described in EDITION.md. The archive must also contain the original fitted coefficients and member selections. Use an unused output directory.

```sh
python -B alternative/run.py . rebuilt_analog --parallel
python -B alternative/check.py . --results rebuilt_analog
```

The optional parallel mode runs two leads in separate processes with two search threads each. Omitting the flag requests a single process and search thread. The archive itself is read only. In addition to the output tables, the script checks 16 sampled predictions per lead and both neighborhood sizes against a direct search of all training records and an explicit pairwise score computation.

## Training and prediction

The principle of using historical precipitation forecasts to select verifying amounts follows [Hamill, Scheuerer and Bates (2015)](https://doi.org/10.1175/MWR-D-15-0004.1). The distance, scale, grouping and neighbor counts below define this implementation.

1. For each lead, take all 4074 eligible verification dates in 1997–2016. The 11-member reforecasts and observations provide 463,537 and 463,536 station–dates at 24 and 48 h. The station thresholds u and scales r = max(1 mm, u) are identical to those used in the historical CSG experiment. Retain all eligible reports and apply the same handling of small negative amounts as in the main analysis.
2. For each forecast, form the vector (x, 0.5 w, 0.1 sin t, 0.1 cos t), with x = ln(1 + a/r), w = ln(1 + s/r), a the ensemble mean, s the sample standard deviation and t = 2π times the day of year at the end of accumulation divided by 365.25. These fixed weights emphasize mean precipitation while allowing spread and season to affect the search.
3. Search by Euclidean distance across the source file of the target station. The five EUPPBench station files define the pools. This grouping permits transfers to other sites in the same area using the corresponding file index and each target site's own historical threshold. Within a pool, each historical station–date is a candidate. Several neighbors may represent the same weather event. Neighbor count is not an estimate of independent sample size.
4. The SciPy k-d tree finds exact nearest neighbors without coordinate rounding. An outcome-independent priority breaks ties at the cutoff. Each file uses a NumPy random permutation seeded by 20261229 plus lead hours plus the zero-based index in Austria, Belgium, France, Germany, Netherlands order. Identical query vectors can reuse results without approximating distances.
5. Take the 100 closest observations. Divide each by the historical scale for its own site and multiply by the target scale. The forecast places equal mass on the resulting 100 amounts. A sensitivity check takes the closest 50. Finite empirical probabilities change in steps of 1/k as neighbors change, with k fixed across 51- and 11-member inputs. Both the predictors and the neighbor selection can change as input members are removed. Neither the forecast size nor an outcome from the verification period is used to choose k.
6. For threshold-weighted CRPS in mm, replace observations and predicted amounts by the positive parts of their excesses above the target threshold. Use ordinary empirical CRPS for the forecast distribution. The finite-member correction concerns the separate adjusted raw benchmark. It does not enter the analogue forecast loss.

## Comparison and uncertainty

The evaluation includes all 84,111 station–dates per lead in the original panel and the same 100 uniform subsets of 11 members. The 2017–2018 runs supply the verification forecasts. The analogues are selected anew from the unchanged reference sample for each forecast and subset. The historical distributions and thresholds are held fixed in every resample. Intervals describe the specified weather or weather-and-site sampling schemes, conditional on training and on the subsets.

* `results/draws.csv` lists mean losses for 51 members (draw −1) and all 100 reduced sets (0–99). Model columns a100 and a50 identify the number of historical analogues. The empirical and adjusted raw scores are emp and adj. The historical regression is csg.
* `results/daily.csv` contains sums for each initialization and lead. The field n counts cases, expected sums the analytical increases for the empirical raw forecast and other fields sum forecast losses. Suffixes 51 and 11 denote full and averaged subset forecasts. The 11-member columns average losses over draws before aggregation.
* `results/weekly.csv` uses identical quantities summed by Monday–Sunday verification week and station, keeping partial boundary weeks. Stations and files are zero-indexed in the order of the original evidence. Missing station–week cells contribute zero to both numerator and denominator.
* `results/summary.csv` reports point values and pointwise percentile intervals from 5000 resamples. The weather7 scheme uses circular seven-day blocks within initialization year and quarter, holding sites fixed. The week_site scheme jointly resamples calendar verification weeks and stations within files with replacement. Each replicate shares weights across all forecasts and recomputes the denominators.
* L51 and L11 are mean losses in mm. dL is L11 minus L51. Ratio is the fraction of the analytical expected raw empirical increase represented by dL. Skill levels are percentages relative to the empirical ensemble of the same size, except for skill11_fixed, which retains the 51-member raw forecast. Changes in skill are in percentage points. D51 and D11 are postprocessed minus adjusted raw loss. The two columns of paired method contrasts are represented as rows full_minus_csg and loss_change_minus_csg, with the comparator listed first. Smaller sensitivity to member removal can coexist with a larger full-input loss.

## Reusing the estimator

From the restored archive root, import `Analog` from `alternative.analog` and initialize `model = Analog(root, lead)`. Then `model.score(x, y, u, doy, country)` returns one score per case. Inputs are an array of nonnegative member amounts in mm with shape (cases, members), and four one-dimensional arrays of equal length for observation in mm, threshold in mm, day of year at the verification end time and zero-based file index. Match cases and apply quality controls before calling the function. This interface searches the historical library only. New observations enter solely in the scoring step.
