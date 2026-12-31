# Output-size comparison using the same historical analog forecast

[Design](plan.md) and [estimated effects](summary.csv). This additional diagnostic uses all cases, the same forecast subsets as in Tables 2 and 4, and the same seven-day or four-run blocks. The later comparison excludes 2021. The regional source table still retains that year for audit.

For each input, the original distribution assigns equal mass to 100 historical station–dates. Define b as the sum of absolute differences in threshold excesses over all unordered pairs of the 100 outcomes divided by 9900. If k outcomes are selected uniformly without replacement, expected empirical loss is L100 + (1/k − 1/100)b. The adjustment follows from the pair inclusion probability in Section 2.3 and evaluates the empirical forecast as issued. The second randomization is integrated out. The selection of the 100 neighbors is unchanged. This experiment does not search for the best k outputs.

In daily.csv, n is the number of cases. The remaining value columns are sums over cases for each initialization, group and lead. Columns bf and br give b for the full input and the 100 reduced inputs averaged over member selections. The lf and lr columns give the corresponding analog scores at 100 outputs. Columns rf and rr contain the empirical raw scores and expected contains their analytical expected increment. The script checks each of the original analog score sums against the supplied European or regional results before it writes the panel.

In summary.csv, fixed100, fixedN and matched are changes in same-size skill in percentage points. For fixedN, N is 51 in Europe and 50 in the extension. In the matched experiment 11 inputs give 11 outputs. The output_effect column is matched minus fixedN, with the 11-input analog forecast held fixed. Added loss is in mm. The paired rows use the original reference draws. The analytical rows use the exact expected empirical raw loss in the denominator. Neither procedure integrates over the 11-member inputs of the analog forecast. Suffixes lo and hi give the 2.5th and 97.5th percentiles from 5000 paired resamples.

Run from a fresh copy of the archive root. Verification from supplied daily scores needs only NumPy and pandas.

```sh
python -B issuance/check.py
```

Full reconstruction of the two panels also needs SciPy, historical station inputs and regional forecast and observation files in the paths in the author archive. For the numerical edition restore those files following EDITION.md and regional/README.md and place the cumulative cube in regional/private/. The final argument is the number of query workers.

```sh
python -B issuance/recompute.py . new_issuance 3
python -B issuance/stats.py . new_issuance/daily.csv new_issuance/summary.csv
```

The qf, qr and q11 columns give loss for midpoint quantiles with N outputs at full input, N outputs at reduced input and 11 outputs at reduced input. For k outputs the jth selected value is the smallest amount with cumulative probability at least (2j − 1)/(2k), for j from 1 to k. Ties in the original amounts remain ties. The quantile_fixed and quantile_matched columns give the two changes in same-size skill. Their difference is quantile_output_effect. The paired_methods column gives the change under matched random selection minus the change under matched quantiles, each with its own full-size forecast. This isolates the choice of output rule for the same two sets of analog forecasts.

## Low-probability exceedances

This additional diagnostic uses the same sets of 100 nearest neighbors for all 100 draws of 11 inputs. The highest of 11 midpoint quantiles selects the 96th sorted amount. In [events.csv](events.csv), small counts station–date and input-draw combinations where one to four neighbors exceed the threshold. Positive counts combinations with any such neighbor. Wet counts the combinations with observed exceedance and wet_small gives their overlap with small. The total counts each case 100 times. The suffix tol uses an excess strictly greater than 1e-9 mm.

[Event summaries](event_summary.csv) report small_pct as a percentage of all combinations, observed_pct as the observed event frequency among these small probabilities, and share_wet_pct as the fraction of all observed exceedance combinations they contain. The scores bs100, bs11 and bs_random are means of binary squared probability errors across all combinations for the 100-outcome distribution, its 11 midpoint quantiles, and a uniform random subset of 11. For the random subset the expected squared error equals the full 100-outcome error plus p(1−p) × 89/(11 × 99), with p the frequency of exceedance among the 100. Daily sums enter the same paired block resampling as the continuous scores. The draws do not add weather cases. This calculation concerns marginal probabilities and is not a test of spatial dependence.

Recompute the diagnostic with `python -B issuance/events.py . new_event_summary.csv` from the archive root. The source calculation in recompute.py produces the daily analog and event files together.
