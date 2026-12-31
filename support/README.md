# Analytical check of the changing reference

This retrospective sensitivity analysis addresses the effects of approximating the mean over 11-member selections by 100 draws. Its estimand is skill computed from mean scores. The calculation does not average individual draws' skill ratios.

## Reproduction

In a fresh working copy, use Python 3 with NumPy and pandas. Supply the archive root (containing regional and alternative) and a new output file.

```sh
python -B support/expected_skill.py . recomputed.csv
```

The script reconstructs the published same-size skill changes from European daily scores and regional station records. It compares every estimate and its two interval limits with the original tables in the archive, including the analytic scaling diagnostic. The check uses 5000 paired calendar-quarter circular block replicates at fixed sites. Each block contains seven European daily runs or four regional runs spaced four days apart.

## Columns

- sampled uses the 100-draw mean of each reduced score.
- exact_ref_only replaces the reduced empirical reference with its analytical conditional mean. The estimated postprocessed score remains unchanged.
- exact_available also replaces reduced memberwise scaling loss with its analytical conditional mean. CSG and historical analogs retain the same 100-draw mean as in the first calculation. This check removes selection error in both terms for scaled members only.
- fixed_ref_component and change_ref_component sum to exact_available. Suffixes lo and hi give pointwise percentile bounds. All five quantities use percentage points.
- raw_pct and own_pct are relative loss changes in percent using the same convention as exact_available. Loss increments are in mm.

For a full empirical score R with N inputs and its adjusted score A, use R11 = R + (N/11 − 1)(R − A). For the scaled ensemble the same identity applies after scaling and then thresholding. Let L and L11 denote the postprocessed scores at full size and 11 inputs. The fixed-reference component is 100(L − L11)/R. The effect of switching the reference for the reduced forecast is 100 L11(1/R − 1/R11). A rise in same-size skill requires L11/L < R11/R. The benchmark effect can be the only positive term and still be too small to offset the loss of accuracy.

## Results

Changes in same-size skill, in percentage points, using exact_available. The European archive contains 51 original members and the regional archive contains 50 perturbations. Regional rows pool 2019, 2020 and 2022. The 51 additional stations are a subset of the 126.

| Sample | Lead (h) | CSG | Historical analogs | Memberwise scaling |
|---|---:|---:|---:|---:|
| Europe | 24 | +1.801 | +2.358 | −0.104 |
| Europe | 48 | +2.421 | +2.855 | −0.092 |
| 126 sites | 24 | +1.680 | +1.992 | −0.365 |
| 126 sites | 48 | +1.798 | +2.358 | −0.434 |
| 51 additional sites | 24 | +1.753 | +2.280 | −0.378 |
| 51 additional sites | 48 | +1.910 | +2.629 | −0.456 |

All 18 pooled estimates retain their original signs. Their pointwise intervals exclude zero. The largest absolute shift from the original estimates is 0.109 percentage points. The direction also holds in each additional year at the full network and at the new sites. At the new sites alone, the intervals for CSG at 48 h in 2019 and analogs at 24 h in 2022 include zero. The 2021 sample is supplied separately for reference and does not enter the pooled regional comparisons.

For CSG at 48 h at the 126 sites, the fixed-reference change of −1.270 points and the reference change of +3.068 points give a net +1.798 points. For scaling at the same sites and lead the respective changes are −3.619 and +3.185, giving −0.434 points. These numbers describe an accounting identity with the reference changed last. The deciding empirical comparison is the proportional loss increase.

The Monte Carlo error in a difference between the matched sampled estimator and the partly analytical estimator differs from the error in the matched estimator alone. Matched draws induce covariance, which the reference replacement removes. This check assesses sensitivity and does not supersede the paired comparisons or the original adjusted-score test.
