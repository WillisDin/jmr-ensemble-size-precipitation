# Three postprocessors on matched meteorological cases

Run from the extracted archive root. Work in a fresh copy with write access. The retrospective extension design is in [design.md](design.md). Initialization year defines each sample. The six-hour total ends at the stated lead.

## Offline checks

```sh
python -B regional/check.py
python -B regional/summarize.py regional/scores rebuilt_inference
python -B regional/boundary.py regional/scores rebuilt_inference/boundary.csv
```

The check reconstructs Table 2 estimates from European daily totals, then Table 4 and the regional sensitivities from station scores. It verifies the pairing of dates and sites. The first row of each weight matrix gives the observed estimate. The other 5000 rows provide percentile intervals. Contiguous blocks wrap within each initialization quarter, with one set of dates for all sites and all methods. The seven-day European analysis is distinct from the original week-by-station comparison. For the regional sensitivity with station resampling, station multiplicities within the three network groups multiply the date weights.

* [European scores](europe/comparison.csv) combine the [historical analogs](../alternative/README.md) with the historical regression and a single positive multiplier per national file and lead. The scaled forecast retains one output per input. Its expected loss increment follows by recomputing the pairwise term after multiplying precipitation and then thresholding.
* [Station list](results/stations.csv) is in array order. The station column in each compressed case file is a zero-based row index. Labels NL, DE and newDE denote original Dutch, original German and added German sites. The automatic-check flag retains Dutch observations and removes German records lacking the additional quality check. The four-column source key is initialization, lead, object generation and URL in [sources.csv](results/sources.csv).
* [Case accounting](scores/qc.csv) gives available reports and usable matched cases. The case files retain derived scores in mm. Suffixes f and r denote full and mean over 100 reduced inputs. The expected column is the analytic raw increment. The scaled_exp column is its counterpart for scaled members. [Subsets](../external/reference/subsets_1based.csv) use perturbation numbers 1–50. [Alignment](scores/bridge.csv) uses 24 dates in 2018 outside the multi-year evaluation.
* In [summary.csv](inference/summary.csv), select sample extra_years or extra_new, scheme dates and block 4 for Table 4. The latter sample is nested in the former. Both exclude 2021. The all_years sample includes that year once. The original 365-run 2021 Dutch experiment is separate. The suffixes lo and hi give the two percentile limits. D subtracts the full adjusted raw score. The ratio is a fraction of the exact expected empirical increment. Skill columns give percentage points. [Leave-one ranges](inference/leave_one.csv) omit one initialization at a time.

[Cross-lead overlap](inference/boundary.csv) is an additional sensitivity analysis after examining the extension. The first initialization in 2019 and the first in 2022 supplied +24 h valid dates already seen at +48 h in earlier analyses. The same-lead comparisons have no such overlap. This check removes those two initializations at +24 h and leaves the main design unchanged.

## From original inputs

Use Python with NumPy, pandas and SciPy. For full retrieval install liblz4. The author archive contains the historical inputs, the KNMI extract and the cumulative forecast cube. The numerical supplement requires restoration of EUPPBench and external/stations.npz as described in [EDITION.md](../EDITION.md) and [external](../external/README.md). Follow [KNMI](../knmi/README.md) and copy the rebuilt observations.csv.gz to knmi/private/ in your working copy. [DWD](../dwd/README.md) describes the derived six-hour totals and their licence. Regenerate the forecast cube if needed. The remote transfer uses about 40.4 GB of compressed byte ranges and stores only the relevant subdomain. Check the generations against the included source list before comparing versions.

```sh
python -B regional/fetch.py 12 newfields
python -B regional/extract.py . newfields rebuilt_grid
```

Run the following after restoring inputs. For the author edition use regional/private instead of rebuilt_grid. The last argument to score.py gives the number of tree-query workers. For a complete rerun also rebuild the analog results following their own instructions and use that directory in place of alternative/results.

```sh
python -B regional/control.py . rebuilt_control
python -B regional/european.py alternative/results rebuilt_control rebuilt_control/comparison.csv
python -B regional/score.py . rebuilt_grid . rebuilt_scores 2
python -B regional/summarize.py rebuilt_scores rebuilt_inference
```

We acknowledge the TIGGE archive and the European Centre for Medium-Range Weather Forecasts. The WeatherBench 2 data were spatially subset, differenced and converted to mm. See [provider terms](../external/DATA_NOTICES.md) and [TIGGE licence](../external/LICENSE_TIGGE.txt). Keep the author data separate. These archives confer no additional redistribution rights.

## Variation across random member selections

As an additional diagnostic, run the following at the archive root after the three-method analyses.

```sh
python -B regional/mc.py . rebuilt_mc.csv
```

The [Monte Carlo check](inference/mc.csv) holds the cases fixed. The full score has no member-selection error. For loss the standard error equals the sample standard deviation across draws divided by the square root of 100. For the skill change with a varying reference, let L and R be loss and empirical raw score for a draw, and l and r their means across draws. The delta method applies the same calculation to −100(L − lR/r)/r. This paired estimate allows L and R to covary. These standard errors concern the numerical approximation from 100 draws. The paired block intervals quantify a different source of variation.
