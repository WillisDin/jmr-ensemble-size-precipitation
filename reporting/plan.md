# Sensitivity to record availability across three forecast types

The manuscript reported a three-forecast comparison using the original European records, and separate CSG sensitivity fits. The following two checks were chosen after that analysis and before computing the new analog and scaled-member estimates. Neither changes the original primary criterion.

* Apply the report rule to Belgium in the historical and evaluation records. Use the previously fitted CSG coefficients for this rule, rebuild the historical analog pool and multiplier, and retain the EUPPBench amount only where the matched station and date has a numeric report. Keep Luxembourg code 06590 outside the report requirement.
* Exclude the entire 29-station file from training and evaluation. Use the four-file CSG refit, and keep the four corresponding analog pools and factors. File-specific pools and multipliers cross no national file boundaries.

At each lead use identical verification rows, training masks, site-specific thresholds, reference scores and 100 member selections across methods. Use seven-day blocks of initializations within calendar quarter and year, fixed sites and paired resampling, as in Table 2. Compare empirical same-size and fixed-reference skill changes and changes in upper-tail loss. Also check the exact member-pair expectation for scaling and the unscaled benchmark. Compare the signs and uncertainty under both rules without choosing observations or forecasts by the resulting score.
