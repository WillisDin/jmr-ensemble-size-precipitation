# Reproducing the two historical CSG rows of Table 1

The regression uses 13 coefficients at each lead. The full forecast contains one control and 50 perturbed members. The stored fits use 11-member reforecasts and historical observations from 1997–2016. Both leads use all 84,111 retained station–dates.

## Offline check in either edition

Run from the archive root. This command uses only the Python standard library.

```sh
python -B baseline/check.py
```

The check compares all 26 coefficients and their labels with the original parameter order, checks the transformations and dates, recomputes the three score means from 730 daily sums and counts at each lead, and prints both Table 1 rows. The two original parameter files are `package/inputs_local/inputs/outputs/models/step24_m2_summary.json` and `step48_m2_summary.json`. Their `final_fit.params` arrays supply the frozen coefficients.

The check compares the reconstructed means with `results/scores.csv` and the formatted rows with `results/table1.csv`. When present, the archive's daily full-ensemble tail scores, `package/inputs_local/results/model_scores.csv` and `article_tables/Table_1.csv` provide additional checks. The tolerance for the archive's unrounded scores is 10⁻⁹. All six displayed values must agree at six decimal places.

| Lead (h) | Forecast | twCRPS (mm) | CRPS (mm) | Brier score |
| --- | --- | --- | --- | --- |
| 24 | CSG | 0.136098 | 0.315476 | 0.029422 |
| 48 | CSG | 0.143561 | 0.338425 | 0.032259 |

## Recompute from the station inputs

Run the following commands at the archive root with NumPy and SciPy installed. Use a fresh directory for each replay. The research archive includes the six input arrays in `package/inputs_local/evidence/`.

```sh
python -B baseline/run.py . replay_baseline
python -B baseline/check.py . --results replay_baseline
```

For the numerical supplement, first follow [the station-data instructions](../data_access/README.md) to obtain and extract the EUPPBench v1.0 station Zarr stores. The command below creates the six required NPZ files. Replace the example input path with the directory containing the station stores. Run this once before the two commands above.

```sh
python -B data_access/prepare.py /path/to/station-root package/inputs_local/evidence
```

The replay reads only the six NPZ files and the two model JSON files. It reconstructs thresholds and computes all three scores from the forecasts and observations. It requires no augmented score panels, downloads or refitting. Its output contains aggregate scores and model parameters. The numerical edition alone can check the arithmetic and fitted values. Reproducing the prediction and scoring steps requires the station inputs.

## Coefficients for Eqs. (1)–(3)

`results/parameters.csv` contains one row per coefficient in equation order. The `lead_h` field is the end of the six-hour accumulation in hours after initialization. The `equation` and `symbol` fields identify the manuscript terms. The zero-based `json_index` locates the raw value `parameter` within `final_fit.params`. The `source_file` field gives the national archive group or `all` for shared terms. The fields `term`, `transform` and `effective_value` give the role, transformation and signed coefficient used in the linear predictor, or the positive shift for Eq. (3).

| JSON index | Symbol | Equation | Interpretation |
| --- | --- | --- | --- |
| 0–4 | α₁ to α₅ | 1 | Mean intercepts for the Austrian, Belgian, French, German and Dutch files, in that order |
| 5–6 | β₁, β₂ | 1 | Coefficients of sin(t) and cos(t) |
| 7–8 | β₃, β₄ | 1 | Coefficients g(β₃) for log mean x and −g(β₄) for dry fraction z |
| 9 | γ₀ | 2 | Variance intercept |
| 10–11 | γ₁, γ₂ | 2 | Coefficients g(γ₁) for x and g(γ₂) for log spread w |
| 12 | δ | 3 | Shift d = g(δ) + ε |

Here g(b) = ln(1 + exp(b)) and ε = 10⁻⁶. After summing the signed terms in each of Eqs. (1) and (2), apply g and add ε to obtain the dimensionless mean μ and variance v. Use the raw parameters with the printed equations, or the effective coefficients directly in the linear predictors. Applying g twice to a slope would change the model. The Belgian file includes a station in Luxembourg.

## Calendar, precision and scores

The historical sample uses the official reforecast valid times in 1997–2016. For each lead this selects 4,074 dates. Clipping negative observations to zero and taking the type-8 local 95th percentile, including dry days, gives threshold u at 116 stations. The script compares these thresholds with the stored values. The five source files contribute 4, 29, 8, 47 and 28 stations, respectively.

The 730 daily 0000 UTC initializations span 2017–2018. Verification is 24 or 48 hours later. The seasonal phase t uses the verification day of year, starting at one, multiplied by 2π/365.25. Set r = max(1 mm, u). For ensemble mean a and sample standard deviation s with divisor 50, the predictors are x = ln(1 + a/r), w = ln(1 + s/r) and the fraction z of zero members. Forecasts at or below −0.1 mm would exclude the case. None occur. Lesser negative magnitudes are set to zero.

The original full-ensemble implementation computes the mean and sample standard deviation with contiguous 32-bit member amounts in millimetres. The replay preserves that order and precision. Thresholds, model calculations and scores use double precision. The archive's `package/m2_precision_check.py` documents the small effects of alternative member reductions.

In millimetres the latent gamma shape is μ²/v and scale is rv/μ. For CRPS, subtract the shift rd, censor at zero and verify against the nonnegative observation y. For twCRPS, use the shift rd + u and verify against max(0, y − u). The Brier score is the squared difference between the gamma survival probability at rd + u and the indicator of y > u.

`results/daily.csv` gives the lead, initialization date, verification date, valid count n and the three **sums** across available stations. Each mean equals the total of the daily sums divided by the total count. This weights each station–date equally. The two CRPS columns use millimetres and the Brier score is dimensionless.
