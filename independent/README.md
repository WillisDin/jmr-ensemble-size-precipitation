# Independent checks and a common starting forecast

The experiment in [issuance](../issuance/README.md) compares issuance policies applied at **both** input sizes. A policy issuing uniform random subsets and a policy issuing midpoint quantiles generally give different full-input scores. Their two skill changes each measure the effect of reducing input and output size under the corresponding policy. Their difference includes both starting forecasts. To isolate output selection at 11 inputs, [common_start.csv](common_start.csv) uses the very same full-input forecast as the original experiment, with all 100 analog outcomes issued, then compares two ways of issuing 11 outcomes. All cases and references stay paired.

## Calculation

The archived daily sums are reaggregated using precomputed sums of contiguous circular blocks within each quarter, plus any partial final block. This reconstruction checks the existing changes, their paired contrasts and the paired 95% percentile intervals from 5000 date resamples. No new selection of days, stations, input members, models or analogs is made. The same 100 reduced inputs define a forecast-specific set of 100 neighbors for each case. Random output thinning is **without replacement**, averaged analytically. For each reduced input, the quantile and random output forecasts use the same 100 neighbors. Thresholds and weights are the same for these two rules.

Let L100 be the original full-input analog score and R the corresponding raw empirical score. For a reduced-input analog score L11 and its raw empirical reference r, the change is 100(L100/R − L11/r) percentage points. The paired difference between quantile and random selection is 100(Lrandom − Lquantile)/r. It uses the same reduced-case mean r and is independent of the common starting forecast. The ratio is formed after averaging scores. This comparison concerns the marginal predictive distribution at each site and does not evaluate spatial coherence.

## Columns

* The paired rows use the same 100 input selections as the paper. The analytical rows replace only the reduced raw empirical reference by its exact expectation. The analog score still averages over the supplied input selections.
* full100_skill is the common starting skill. The r11_skill and q11_skill columns give skills with random and midpoint-quantile issuance, respectively. Skills are percentages.
* random_change and quantile_change are changes from the common forecast. quantile_minus_random is their difference. fullrule_difference gives the difference in full-size skills, quantile minus random, under the two separate policies in issuance/summary.csv. All these quantities are percentage points.
* original_change retains all 100 outputs at both sizes. random_vs_100 and quantile_vs_100 compare reducing the number of issued outcomes to 11 at fixed reduced inputs, in percentage points.
* random_loss_delta and quantile_loss_delta measure the change in loss in mm from full inputs and 100 outputs. quantile_loss_advantage is random loss minus midpoint-quantile loss, in mm. The fixed_ref_pp columns hold the initial empirical reference fixed and measure change in percentage points. Suffixes lo and hi denote pointwise uncertainty limits.

## Reproduction

From the extracted archive root, with NumPy and pandas, run

```sh
python -B independent/check.py
```

The script verifies the common starting scores, both issuance policies and their intervals, and 138 more paired intervals and estimates in the reporting and analytical reference diagnostics. To rebuild the common-start CSV alone, use `python -B independent/common_start.py .` in a new copy with that file absent. When present the script checks it in place.

A separate direct-CDF check needs SciPy and the restored original inputs in the working archive, including regional/private/cumulative.npz, dwd/local/obs.npz, knmi/private/observations.csv.gz, package/inputs_local/evidence and the two lead-specific member selection files. These are already in the author archive. Run

```sh
python -B independent/integrate.py . .
```

The check reconstructs three days per lead and verification panel, spanning small, intermediate and high aggregate raw losses. The sample is for numerical verification only. It covers 1440 cases, one full and 100 reduced inputs per case. It integrates the empirical CDF on the intervals between outcomes, splitting intervals at the verifying observation, and uses CDF rounding for midpoint quantiles. The integral of the hypergeometric variance of the subsample CDF supplies the expected random-thinning cost. It compares daily grouped totals for those dates with [daily.csv](../issuance/daily.csv).
