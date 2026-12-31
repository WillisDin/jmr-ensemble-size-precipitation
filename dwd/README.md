# Germany • hourly observations and station transfer

## Source and reuse

**Deutscher Wetterdienst (DWD), Climate Data Center.** *Hourly station observations of precipitation for Germany*. Dataset identifier urn:x-wmo:md:de.dwd.cdc::obsgermany-climate-hourly-precipitation. See the [historical data](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/precipitation/historical/), [station register](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/precipitation/historical/RR_Stundenwerte_Beschreibung_Stationen.txt) and [English product description, v24.03](https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/hourly/precipitation/DESCRIPTION_obsgermany_climate_hourly_precipitation_en.pdf). The description identifies the [Creative Commons Attribution 4.0 International licence](https://creativecommons.org/licenses/by/4.0/). The historical files, accessed on 29 December 2026, include archive updates through 2025. The description version identifies the document and does not date the observations or the station files.

The derived DWD products here retain that attribution. Changes comprise subsetting, conversion of timestamps and missing values, aggregation to six-hour totals, station and cell matching, quality masks, count summaries and percentile estimation. DWD has not endorsed this analysis. The licence of these hourly observations does not establish permission to redistribute forecast fields or other data products. The original site list, comparison records and historical calendars draw on EUPPBench v1.0 as documented in the main archive (doi 10.5281/zenodo.7708362).

## Procedure

The design in [plan.md](plan.md) predates the new score calculations. For the original German sample we kept the 47 DWD IDs in the main model and retained the original EUPPBench station coordinates and lead-specific thresholds. We excluded all 51 German IDs in the source file from the additional group, including four without a fitted threshold. We applied geographical and record-span criteria to the historical directory inventory. Of 59 additional candidate stations, 51 passed all coverage checks.

The rectangle, inclusive, covers 47.40–53.44°N and 6.50–14.90°E. The historical station file must span 1 January 1997 through 2 January 2023. At least 90% of the target windows must be complete in each of four sets of verification dates.

* All 7305 calendar days in 1997–2016
* The 4074 distinct historical verification days for the 24 h lead
* The 4074 distinct historical verification days for the 48 h lead
* All 2191 calendar days in 2017–2022

The two additional January 2023 dates are available for boundary initializations and do not enter the completeness rule. For each lead we estimated new-site thresholds from the corresponding historical dates only. We used dry and wet cases together and the median-unbiased sample quantile at 0.95 (type 8). The original model used no observations from the additional stations for regression training. Local historical gauge information is needed to define the station thresholds. This is a test of station transfer with known local climatology.

The EUPPBench comparison assigned the original coordinates by DWD identifier. Additional sites use the latest registered coordinates in the retrieved inventory. The DWD location history for 2017 through 2 January 2023 was checked against those positions for every retained ID. No nearest 0.25-degree cell changed during this period. The 51 additional sites occupy 50 distinct forecast grid points and share none with the 116 original sites across the five files. Locations can be near one another and share weather. Disjoint cell indices do not ensure statistical independence.

## Hourly amounts and time alignment

The DWD parameter metadata identify R1 in millimetres and times in UTC. We read only the historical directory. Each station must have unique timestamps. A six-hour total ending at midnight sums the reports labelled 19, 20, 21, 22, 23 and 00 UTC. A missing hour or a value of −999 invalidates the window. Sums use integer tenths of a millimetre before conversion to millimetres. We applied no trace recoding. The main totals use all available nonnegative reports. Quality code QN_8 describes processing. Among the six target hours of each verification date, the available R1 values carried code 1 for formal checks or code 3 for automatic checks and correction. The supplementary mask requires code 3 throughout the six hours. For these sites the mask removes 8396 otherwise complete German station–dates, with end dates from 8 October 2020 through 1 January 2021 inclusive. Restricting the sample in this way changes the mix of weather.

The score-independent alignment check uses all 730 initializations in 2017–2018 and all 47 matched stations. The nominal six-hour windows reproduce all 34,144 and 34,143 EUPPBench records available at 24 and 48 h, respectively, to within 0.00001 mm. The correlation fell below 0.920 under either one-hour offset. The overlap check tests time and unit conventions. DWD and EUPPBench can share upstream observations.

## Files

* [inventory.csv](inventory.csv) records dates, coordinates and source names for the 1494 station archives visible at retrieval. [Source listing](results/sources.csv) gives the 106 download URLs and byte sizes.
* [Selection](results/selection.csv) gives archive coverage, QC and location checks for every candidate. The column distance_km is the maximum approximate distance between the working coordinates and positions listed over the verification interval. The fields absent, missing, formal, automatic and valid count target-window hours over all 2193 dates, including the two boundary days.
* [Sites](results/sites.csv) orders the 98 verified stations and records their coordinates, group and thresholds in millimetres. [Grid](results/grid.csv) gives nearest cell coordinates for all original and retained additional sites. A coordinate exactly halfway between two grid values selects the lower value.
* [Timing](results/timing.csv) tests nominal end times and six offsets against the six-hour EUPPBench observations. [Overlap](results/overlap.csv) gives the zero-lag comparisons by station.
* The derived local/obs.npz contains station_id, dates, y_mm and y_auto_mm. The two arrays are ordered by UTC end date and site. The derived local/history.npz contains station_id, dates, y_mm for all candidates and indices24 and indices48 pointing to each historical calendar. Missing windows are NaN. Editions omitting these files can recreate them with the commands below.

## Reproduction

From the archive root, the offline check uses NumPy and pandas. It tests the stored counts and comparisons, station IDs and grid separation. If the derived time series are present, it additionally recalculates training thresholds and checks the verification files.

```sh
python -B dwd/check.py
```

For a new extraction use an unused working directory and provide the original EUPPBench station inputs as described in the main archive. The first command requires network access and curl. The second reads all 106 historical archives and creates two new output folders. Its calculations require the original EUPPBench station files and calendar, the model threshold table, and the DWD archive inventory.

```sh
python -B dwd/fetch.py new_dwd_inputs
python -B dwd/run.py . new_dwd_inputs new_dwd_results new_dwd_local
```

The historical directory is revised periodically. A current archive may change name or coverage. Recorded releases can therefore differ from fresh downloads. To prepare an inventory for a separate update, provide a saved DWD historical directory listing and the corresponding register. Use an unused output file. Reassess eligibility and update the version-specific checks before applying the method to another release.

```sh
python -B dwd/inventory.py listing.html RR_Stundenwerte_Beschreibung_Stationen.txt new_inventory.csv
```
