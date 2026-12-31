# Belgian observation coverage

The masks in `tables/` match a station and valid time to a numeric precipitation amount in the RMI reports. They leave the original amounts unchanged. For the separate national report audit, first rebuild the station evidence and the two outcome panels as explained in [EDITION.md](../EDITION.md). Use a fresh extracted copy. From `qc/`, replace the path to the original station Zarr stores before running the following commands.

```sh
python -B retrieve.py data metadata
python -B retrieve.py data rmi
python -B retrieve.py data noaa
python -B extract.py /path/to/station-root ../package/inputs_local data/eupp_6h.csv.gz
python -B audit.py ../package/inputs_local ../replay_qc
```

Retrieval needs curl, network access and pandas. Respect the RMI request limits. The fourth command reads the local Zarr 2.x stores and generates both `data/eupp_6h.csv.gz` and `data/eupp_forecast_6h.csv.gz`. The last command is the audit command in the archive README expressed relative to this folder. It reads `data/` next to the script and needs a new output directory. Run it only once per destination.

The [Royal Meteorological Institute of Belgium](https://opendata.meteo.be/termsandconditions) provided the station and SYNOP data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The calculations use a subset of fields and report times, sort records and retain the distinction between zero and missing amounts. See the [RMI definitions](https://opendata.meteo.be/documentation/?dataset=synop&lang=en), [NOAA NCEI Integrated Surface Database](https://www.ncei.noaa.gov/products/land-based-station/integrated-surface-database) and [EUPPBench station data](https://doi.org/10.5281/zenodo.7708362). The [Chinese notes](Notes_zh.md) give additional station examples, attribution and the full provider links.
