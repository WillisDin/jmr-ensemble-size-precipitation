# Dutch observations for the 2019–2022 extension

Source: KNMI (Royal Netherlands Meteorological Institute). KNMI was not involved in this derived analysis and does not necessarily endorse its conclusions.

The KNMI [hourly archive](https://www.knmi.nl/nederland-nu/klimatologie/uurgegevens) and [hourly download service](https://daggegevens.knmi.nl/klimatologie/uurgegevens) supplied the RH field. The [provider's reuse notice](https://www.knmi.nl/copyright) identifies CC0 as the default for its website content, subject to stated exceptions and third-party rights. Keep source attribution and the statement above with derived results. This notice covers the KNMI contribution only. Forecast licensing is separate. The [service information](https://daggegevens.knmi.nl/klimatologie/info) describes validation of the observations. Historical values can change on later retrieval. Shifts in observing equipment and station location limit homogeneity. This verification does not estimate climate trends.

## Observation clock, units and screening

The station file labels hours in universal time. Hour 19 of day d ends at 1900 UTC. Hour 24 ends at 0000 UTC on d + 1. The download service can return an extra calendar day. Each script retains only its assigned dates before it concatenates downloads. Each total requires all six hourly RH values (hours 19 through 24) and uses their sum times 0.1 mm. A trace (−1 for less than 0.05 mm) contributes zero. Blank hours remain missing. The check verifies all 30 EUPPBench coordinate pairs against every monthly KNMI header. The 28 sites with both historical thresholds defined retain those thresholds. These sites extend verification in time, so the Dutch subset is not a geographically new network.

The observation coverage check covers all 1461 possible daily initializations from 1 January 2019 to 31 December 2022. At +24 h the first and last accumulation end dates are 2 January 2019 and 1 January 2023. At +48 h they are 3 January 2019 and 2 January 2023. The station file stores the union of those dates. The first-day overlap across different leads at the boundary with the earlier test is intentional. Successive initialization periods do not overlap at a given lead. The 2021 subset repeats the earlier transfer check and is counted once. Each lead has 40,895 observed cases before forecast screening. The check compares all 10,220 positions per lead in 2021, including seven missing amounts, with the earlier station array in the author edition. The numerical edition compares counts and summaries.

The plan in [plan.md](plan.md) was written before scoring the extension. The KNMI hourly catalog included 21 codes beyond the 30 EUPPBench sites. Four had complete six-hour observations on at least 90% of the initialization dates at both leads. Historical coverage for these four land sites was evaluated over all 7305 accumulation end dates in 1997–2016, including 31 December 1996 as the first evening. None reached 90%. The best coverage was 6494 of 7305 days at Berkhout (249). The screen therefore added no Dutch station. The historical calculation stops here, without training additional Dutch thresholds. Historical coverage fields for sites failing the first screen are blank. The scripts do not use forecast performance to decide eligibility.

The forecast experiment uses a systematic subsample of 366 runs from this date range. See the [design](../regional/design.md).

## Files

- [sites.csv](results/sites.csv) gives EUPPBench IDs, coordinates, and original historical thresholds for the two leads in mm.
- [coverage.csv](results/coverage.csv) summarizes the number and availability of observations by initialization year and lead, before any forecast checks. The column `above` compares stored amounts strictly against the threshold, matching the original archive. The column `above_epsilon` counts only amounts exceeding the threshold by more than 10⁻⁹ mm. At +48 h in 2021 one comparison at Heino was sensitive to the stored representation of 3.3 mm. Neither count changes the continuous score.
- [candidates.csv](results/candidates.csv) lists the additional KNMI codes, coordinates, names, counts and reasons for exclusion.
- `private/observations.csv.gz`, in the author edition or regenerated from KNMI, contains `station_id,date,y_mm`. Date identifies 0000 UTC at the end of the accumulation. To retain binary precision use `pandas.read_csv(path, parse_dates=['date'], converters={'y_mm':lambda x: float(x) if x else np.nan})`. A value can be blank. This file preserves all dates for each retained site.

## Reproduction

Run from the extracted archive root with Python 3.12, NumPy and pandas 3.1. The first command checks the supplied tables offline in both editions. When the derived observation file and the original Dutch station array are both present, it also compares every 2021 amount and missing-value flag.

```sh
python -B knmi/check.py
```

For an optional source refresh use an empty local cache and a new output folder. Both retrieval commands require curl and network access. The source files are 49 monthly or partial-month files with stns=ALL and 20 annual eligibility checks with stns=215:249:257:377. A file containing metadata only is possible for historical dates before the stations began reporting. A later retrieval may use revised observations or a revised station catalog. Treat differences as material for review, keeping the original outputs intact.

```sh
python -B knmi/fetch.py knmi/cache
python -B knmi/historic.py knmi/cache/hist
python -B knmi/run.py . knmi/cache rebuilt_knmi
python -B knmi/check.py . --results-root rebuilt_knmi
```

The regenerated station file is `rebuilt_knmi/private/observations.csv.gz`. The other outputs are in `rebuilt_knmi/results`. Raw hourly downloads remain outside the distributed archives.
