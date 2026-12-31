# Retrospective size-matched training

This diagnostic asks how the CSG loss changes when both the number of members at prediction time and the number used to fit the coefficients change together. It was designed after inspecting the previous scores. It uses the unscreened 2017–2018 operational forecasts for both refitting and held-out scoring. It does not recreate a 51-member historical archive or an operational sequence of strictly past-only fits.

Run from the archive root. The first command needs only the stored results, Python 3.12, NumPy and pandas. The second adds SciPy and the EUPPBench station extracts described in the archive instructions. It requires a fresh output path. It runs three single-threaded workers by default. Use `--jobs 1` for serial replay.

```sh
python -B matched/check.py
python -B matched/run.py . rebuilt_matched
```

## Method

- Hold out one initialization year-quarter at a time in 2017 and 2018. Omit the seven days immediately preceding and following the quarter from estimation where those days exist in the record. Every initialization is evaluated once. Within a lead, each fit uses exactly the same training observations as its paired alternative. Every model is evaluated on all 84,111 station–dates across the eight folds. The two leads are analyzed separately.
- Use the original historical local 95th percentiles, scaling factors, regression specification and penalty of 0.1. Estimate the coefficients anew by minimizing penalized mean CRPS in scaled units in each training fold with the solver from `models/csg.py`. Use the original historical coefficients for initialization. Estimate numerical curvature on a training-only sample. No operational observations from held-out days enter fitting or initialization.
- Fit all 51 members once per fold. Fit 11 members three times per fold, selecting 11 indices uniformly without replacement from all 51 each day. Use one network-wide selection per initialization. Independent seeds are 201731, 201732 and 201733 plus the lead in hours. The same per-day selections are reused if a date enters different training folds. At prediction time score each model with both all 51 members and the original 100 subsets of 11. Average the subset scores, then average scores over training seeds. These are averages of separate scores, without mixing distributions.
- Compute upper-tail scores in millimeters for all station–dates, weighting each retained site and day combination equally. Compare scores within each case. For the pointwise conditional intervals, keep the held-out predictions, fits, sites and selected members fixed. Resample seven-day circular blocks of initializations separately within each year-quarter, sharing the day weights between sites and models and trimming each last block. Use the 2.5th and 97.5th percentiles across 5000 replicates with seed 20261027. Overlapping training folds and the retrospective choice of design limit interpretation. In particular, the intervals exclude refitting uncertainty.
- As a separate check, the same scoring loop evaluates frozen historical coefficients and verifies the original 51- and 11-input scores to within 1e-9 mm against `mechanism/size.csv`.

## Results

In `results/summary.csv`, seed 0 denotes the average of losses across the three 11-member training sequences. In `results/fits.csv`, seed 0 labels the single 51-member fit. The remaining seeds are the base values, before adding the lead. `results/quarter.csv` gives held-out results by initialization quarter, averaged across training seeds. All losses and contrasts below are in millimeters.

- `Lx_y` means the upper-tail score with x training members and y prediction inputs.
- `matched` is L11_11 minus L51_51. This is the size-matched comparison.
- `fixed51` and `fixed11` give the change from 51 to 11 prediction inputs with the indicated training size held fixed.
- `refit11` is L11_11 minus L51_11 and `refit51` is L51_51 minus L11_51. A negative value favors training matched to prediction size.
- The matched contrast equals fixed51 plus refit11. It also equals fixed11 minus refit51.
