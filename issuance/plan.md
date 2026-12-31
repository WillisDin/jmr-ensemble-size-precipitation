# Sensitivity to issued ensemble size within the analog method

Retrospective test after the v6 study. We chose this comparison before calculating its results. The three forecasts in v6 differ in more than output size. To hold the method fixed, retain the 100 nearest analog outcomes selected separately for each original full or reduced input. Compare the following ways of issuing the analog distribution for each case.

1. Always issue all 100 analogs, as in Tables 2 and 4.
2. Issue N randomly selected outcomes at both input sizes. N equals 51 in Europe and 50 in the later sample.
3. Issue N at full input size and 11 with reduced inputs. Sample uniformly without replacement from the same set of 100, irrespective of rank or outcome.

The contrast between 3 and 2 isolates the reduction in output size given 11 inputs. Compare skills computed from mean scores. In 2 and 3, use the exact mean empirical loss over the random output selection, retaining the original 100 input draws for the 11-input prediction. Use the very same empirical reference, cases, training and temporal block schemes as the existing tables. Also replace the empirical reference by its exact conditional expectation as a check. Report both leads, the original European sample, the later years excluding 2021, and the nested subset of 51 new sites. No change to the original adjusted-score test or evaluation years. A change of sign illustrates a representation effect within this method. Uniform random thinning is a controlled experiment, not a default for issuing the best 11 forecasts.

## Additional comparator for output selection

After seeing the sensitivity to uniform output sampling at +24 h, we added a deterministic alternative before computing any quantile scores. Use the same 100-neighbor distribution and issue the midpoint quantiles (2j−1)/(2k), j = 1,...,k. Use the lower inverse empirical CDF, taking the ceiling of 100 times the probability as the one-based rank. Compare fixed N and matched k as above. This separates the number of values in an output from the way those values represent the distribution. Include the alternative regardless of sign. All intervals, input selections and denominators are as above. Both experiments are retrospective.

## Low probabilities after issuing 11 quantiles

This diagnostic was added after examining the output scores. The highest midpoint uses rank 96 among 100 sorted values. Across all valid station–dates and the same 100 subsets of 11 input members, count how often 1 to 4 analog amounts strictly exceed the local threshold, and how often observed rain exceeds it on these forecasts. Repeat with a tolerance of 1e-9 mm. Compare binary probability score means for these output rules on all cases, using exact hypergeometric sampling variance for random outputs. All counts include the input draws with equal weights. They do not count independent weather events. The timing and selection of forecasts, threshold definition for the original score and primary test remain unchanged.
