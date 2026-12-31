# Two North Sea cyclone cases and a Dutch timing diagnostic

**Numerical edition.** All figure tables and ERA5 plotting data are supplied. Rebuild the other files under data/ before attempting the station-level replay below. See the source-retrieval commands further down and start with the public station stores described in ../data_access/. Descriptions of source slices refer to the restored copy.

These are retrospective diagnostics of the original fixed M2 model and adjusted RAW score. The cases were selected for their unusually large and opposing +48 h contributions to the station total. Neither the cases nor groups selected on observed precipitation provide independent estimates of forecast skill.

## Offline replay after restoring station inputs

Run from this directory in a Python environment with NumPy, pandas, SciPy and PyArrow. The bundled tables use UTC throughout. The following commands write a fresh set of results.

```sh
python case_diagnostics.py data replay
python dutch_two_windows.py data replay
python verify.py results replay
```

The original replay used Python 3.12 with NumPy 2.3.5, pandas 3.1.2, SciPy 1.18.1 and PyArrow 27.0.0. Online extraction also used Zarr 2.18.7 and numcodecs 0.15.2. No network is needed for the replay. The case routine verifies station keys, observed outcomes, RAW exceedance probabilities and adjusted RAW scores against the supplied case slices. It reads the original M2 scores and probabilities from the parent analysis. It does not refit M2. The timing diagnostic reads archived station scores for both leads and two-window ensemble means.

## Timing and units

The forecasts were issued at 00 UTC. A case date denotes the **end** of the target window. For 13 January 2017, the target is 18 UTC on 12 January through 00 UTC on 13 January. For 10 August 2018, the target is 18 UTC on 9 August through 00 UTC on 10 August. The earlier issue is +48 h and the later issue is +24 h. Seven contiguous precipitation windows from each issue end at offsets −18, −12, −6, 0, 6, 12 and 18 h relative to the same target. This gives forecast steps 30–66 h for the earlier issue and 6–42 h for the later issue. Station means have equal weights. They are neither integrated water volumes nor area-weighted averages.

The EUPPBench arrays store precipitation in metres. For the original scoring convention we multiply by 1,000 and set negative Dutch six-hour observations to zero after accumulation. Dutch KNMI hourly RH uses **0.1 mm units**. A value of −1 records a trace below 0.05 mm. Hour HH is the UTC end of the preceding hour, including 24 for the next midnight. Direct signed summation of hourly codes divided by ten matches the untruncated EUPPBench values in all 385 matched Dutch station windows. That numerical match reproduces a trace-code artefact. It gives no physical meaning to negative precipitation. We also sum after replacing trace codes with zero and use 0.05 mm per trace as an upper envelope. This is a check against the underlying station source, not a second independent observing network. The archived scores and thresholds are unchanged. Belgian meteorological reports at 06 and 18 UTC can cover twelve hours. Only Dutch stations are used in the multi-window comparison. The Belgian SYNOP 00 UTC report nominally covers 17:50–23:50 UTC. The Belgian data file also contains Luxembourg.

## What changed in the two cases

* In January, a depression moved eastward across the Channel and the southern Netherlands. KNMI documented a spiral precipitation band and a transition from rain to wet snow. For 27 Dutch stations the mean six-hour amount was 11.79 mm. The +48 h forecast averaged 5.33 mm. Every member's **station mean** fell below the observed mean. All 27 sites exceeded their local training q95. RAW and M2 expected 14.29 and 9.94 exceedances, respectively. The +24 h forecast raised its mean to 8.50 mm. It still underestimated the observed amount. Station-mean hourly precipitation peaked in the hour ending at 21 UTC on 12 January.
* In August, a frontal wave deepened and moved north. At 28 Dutch stations the preceding and target windows contained 8.61 and 2.49 mm on the original convention. The +48 h forecast gave 6.57 and 11.65 mm. Of 51 member trajectories, 37 placed the largest station mean in the target window. All 51 in the +24 h issue placed it one window earlier, as observed. Both total amount and timing contributed to the initial mismatch. The hourly observation peak occurred in the hour ending at 15 UTC on 9 August. The +48 h forecast expected 19.33 exceedances under RAW and 14.43 under M2, versus 7 observed. M2 reduced an overprediction. The earlier timing of the observed peak remains clear after accounting for trace amounts.
* ERA5 mean sea-level pressure supports these differing tracks. Every three hours, we identify the lowest local minimum below 1,010 hPa inside 46–59°N and 6°W–18°E by comparing each grid cell with an 11 × 11 neighbourhood on a 0.25° grid. This regional diagnostic is specific to these events. It does not identify forecast cyclone positions. We compare forecast and ERA5 total column water vapour (TCWV) at identical grid coordinates, using the station network as weights. At 18 UTC in January all 51 forecast mean columns were drier than ERA5 in the +48 h issue. The member rank correlation between mean TCWV and the next six-hour precipitation was 0.833. In August it was −0.110. The rank correlations describe the finite members, which have shared initial conditions and perturbation structure. TCWV alone cannot establish a cause, and ERA5 is a reanalysis.

## Two-window check across the verification period

For each of 730 initializations in 2017–2018 and each lead, we match stations with valid forecasts and observations in **both** adjacent windows, 12–18 and 18–00 UTC. The target score is always evaluated at 00 UTC. Each day has 27 or 28 stations. We compare which of the two station-mean amounts was larger, separately in the observations and in the 51-member mean. We retain dates for which both two-window totals reached 3 mm and repeat the analysis at 1 and 5 mm. The totals are sums of the two station means. Ties are retained separately. Group names give the observed wetter window first, followed by the predicted wetter window. Observed exceedances use lead-specific historical station thresholds.

At +48 h, 54 days met the 3 mm criterion. On five days the observed earlier window was wetter while the forecast favoured the target. The station-weighted M2 minus adjusted RAW twCRPS difference was −0.52024 mm across 136 station-days and −0.07390 mm after omitting the August case. In the reverse group, eight dates comprising 219 station-days, the mean also favoured M2 (−0.03728 mm). The January case belonged to the 15 days when both observed and predicted maxima occurred in the target window. The group mean was +0.07832 mm, falling to +0.01451 mm after removing January's case. Only seven of these 15 days had a positive difference. The signs of these group means persisted at 1 and 5 mm, but the small counts, post hoc thresholds and influence of individual dates preclude a general rule about storm timing. This comparison of two windows does not establish the time or track of a cyclone, or the timing of every local maximum.

## Files and reconstruction

- `data/case_fields.npz` contains arrays indexed by case date, lead, offset, station and, for forecasts, member. The arrays are `obs_m`, `ens_m`, `t2m` (K) and `tcwv` (kg m⁻²). Temperature and TCWV are available here for the Belgian and Dutch files. The station index is zero-based and follows `data/case_stations.csv`. Use the country and national identifier for external matches.
- `data/era5_*.npz` contains UTC time, latitude, longitude, mean sea-level pressure (Pa), 10 m eastward and northward winds (m s⁻¹), 2 m temperature (K) and TCWV (kg m⁻²). The time axis runs from 12 h before to 6 h after the target end in 3 h steps. Fields are stored on the original grid. The raw KNMI downloads can contain an extra day, so the script explicitly selects 48 h centred on each case date.
- `results/target_station.csv` and `target_domain.csv` give forecast, observation and score contrasts at the target. Sums of probabilities are expected counts, with no independence assumption. Positive differences indicate larger M2 losses. The Dutch time series, individual peak times, reanalysis and hourly checks are reported separately. The peak times are based on each member's station mean over seven windows.
- `results/dutch_groups.csv` contains daily and station-day means, daily medians, signs, case deletions and a range of leave-one-date-out daily means. The primary timing description uses `panel=per_lead` and `drop_cases=False`. The common panel uses 729 overlapping dates. `dutch_paired_leads.csv` fixes the +48 h selection and compares the later issue on those same dates, including dates that would fail the +24 h rainfall filter. Optional corrected window totals in `dutch_two_windows.py` only reassign dates and do not alter the source scores.

## Restoring event inputs

The two archived ERA5 files are already in `data/`. Keep them for the original comparison. To refresh them, run `python -B fetch_era5.py newdata` in a separate copy. The commands below run from `events/` after the sibling `package/inputs_local/` evidence and matched outcomes are in place. The station downloader reads selected ranges of the EUPPBench station ZIP. It requires curl and a fresh cache. The extraction scripts use Zarr 2.x and check station identities and forecast steps.

```sh
python -B fetch_station.py cache
python -B fetch_knmi.py data
python -B extract_events.py ../package/inputs_local cache cache data
python -B extract_dutch.py ../package/inputs_local cache data
```

Then run the offline replay at the top of this file.

## Data and weather reports

- Demaeyer et al. (2023), [EUPPBench v1.0](https://doi.org/10.5194/essd-15-2635-2023), [station data on Zenodo](https://doi.org/10.5281/zenodo.7708362). ECMWF forecast data © ECMWF 2021 (CC BY 4.0). Observations are from the contributing national providers listed in `EUPPBench_LICENSE.txt`. The original arrays were subsetted and transformed as described above.
- [Copernicus Climate Change Service ERA5 hourly single-level data](https://doi.org/10.24381/cds.adbb2d47), via the [Google ARCO-ERA5 collection](https://github.com/google-research/arco-era5). Contains modified Copernicus Climate Change Service information, accessed 29 December 2026. Neither the European Commission nor ECMWF is responsible for use of these data.
- Royal Netherlands Meteorological Institute (KNMI), [station-hour observations and variable definitions](https://www.daggegevens.knmi.nl/klimatologie/uurgegevens), [12–13 January 2017 snow event](https://www.knmi.nl/kennis-en-datacentrum/achtergrond/sneeuw-op-12-en-13-januari-2017), [9 August 2018 windstorm and rainfall](https://www.knmi.nl/kennis-en-datacentrum/achtergrond/code-oranje-voor-zeer-zware-windstoten-op-9-augustus-2018).
- Royal Meteorological Institute of Belgium, [SYNOP precipitation period definitions](https://opendata.meteo.be/documentation/?dataset=synop&lang=en).
