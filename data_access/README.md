# Rebuilding the station precipitation inputs

`prepare.py` reads local EUPPBench **v1.0** station Zarr stores and builds the six raw NPZ inputs used by the numerical supplement. It performs no network access or statistical fitting. Observation screening, unit conversion, training thresholds, fitted coefficients, and score tables belong to later stages of the analysis.

## Data and usage

1. Obtain `EUPPBench-stations.zip` (18,324,361,137 bytes) and `LICENSE` from [Demaeyer et al., EUPPBench station data, v1.0](https://doi.org/10.5281/zenodo.7708362). Retain the data providers' attribution and comply with the archive terms. See also the [EUPPBench data paper](https://doi.org/10.5194/essd-15-2635-2023).
2. Extract the ZIP with its directory structure intact, including hidden Zarr metadata. Set the first argument to the folder directly containing `stations_ensemble_forecasts_surface_postprocessed_austria.zarr` and the other country stores. The study uses the station products as distributed. There is no grid interpolation or independent nearest-grid-point selection.
3. Run the script with a new destination directory. In the example below, replace the paths with local paths. The tested environment was Python 3.12, NumPy 2.3.5, and Zarr 2.18.7.

```sh
python3 -m pip install "numpy==2.3.5" "zarr==2.18.7"
python3 prepare.py /path/to/station-root /path/to/package/inputs_local/evidence
```

The script opens every source array in read-only mode. It stages and reopens all six files before publishing the directory. If the authors' NPZ inputs are already available, choose a separate, unused output path and compare the contents in the same run.

```sh
python3 prepare.py /path/to/station-root /path/to/new-evidence \
  --compare /path/to/package/inputs_local/evidence
```

Comparison checks every key, data type, shape, value, and NaN position. Compression and ZIP timestamps may differ. A mismatch or incomplete store raises an error and leaves the requested output directory unpublished.

## Country files and axes

The five files follow `{country}_steps24_48.npz`. The country tokens and station counts are `austria` (4), `belgium` (29), `france` (8), `germany` (51), and `netherlands` (30). Keep all 122 original positions. Country designates the archive group, which can include a station across a national border. The later analysis sample is smaller.

Each source directory follows `stations_{product}_surface_postprocessed_{country}.zarr`. The four products supply the following `tp6` fields, where S is the number of stations in the country file.

| Product | NPZ key | Output dimensions in order | Shape |
|---|---|---|---|
| `ensemble_forecasts` | `forecast_tp_m` | station_id, number, time, step | S × 51 × 730 × 2 |
| `forecasts_observations` | `forecast_obs_tp_m` | time, step, station_id | 730 × 2 × S |
| `ensemble_reforecasts` | `reforecast_tp_m` | station_id, time, number, year, step | S × 209 × 11 × 20 × 2 |
| `reforecasts_observations` | `reforecast_obs_tp_m` | time, year, step, station_id | 209 × 20 × 2 × S |

- Read `_ARRAY_DIMENSIONS` for each variable. Select +24 and +48 h from the 6, 12, …, 120 h lead grid (zero-based positions 3 and 7) and remove a singleton `surface` axis if present. Store the resulting axis names in the matching `*_dims` array. The field is the six-hour precipitation ending at the selected lead. Retain the values in metres, including negative entries, zeros and NaNs, without differencing or summation.
- Preserve the released station order and check it against all four products. Read `station_id`, `station_name`, `station_latitude`, `station_longitude`, `station_altitude`, and `model_altitude` from the ensemble forecast product. Keep member number 0 first and the perturbed members in increasing source order.
- Decode initialization times from each array's coordinate units. Save `forecast_time_ns` and `reforecast_outer_time_ns` as integer nanoseconds since the Unix epoch. Forecast initializations span 1 January 2017 through 31 December 2018. Verification at the last initializations extends into 2019.

## Historical dates and the sixth file

The historical arrays have **209 outer times × 20 year positions**. The legacy field `reforecast_lag_years` contains the labels 1 through 20 in source order. Subtracting these labels from the outer dates would misdate the records. Use the three-dimensional `valid_time` coordinate from the ensemble reforecasts. For example, the first outer time at +24 h runs from 3 January 1997 to 3 January 2016 in ascending year order.

`official_reforecast_coordinates.npz` retains the full `year` and `step` grids, the selected step indices, dimension names, original valid-time units, and the selected `valid_time` in NumPy `datetime64[ns]` with shape 209 × 20 × 2. The Austrian coordinates are saved after cross-country consistency checks. Keep all 4,180 slots per lead during extraction. Downstream, select actual verification dates in the half-open interval [1997-01-01, 2017-01-01), yielding 4,074 distinct dates per lead before station-level screening. Apply the same date indices to the ensemble and observation arrays.

## What was verified

The final extraction used the original v1.0 station ZIP on Zenodo and read the required objects with HTTP byte ranges. ZIP member names, decompressed sizes and native CRC values were checked. All archive fields required by prepare.py were present in the extracted station directory. The six new NPZ files were compared with the archived study inputs using the --compare option. The comparison checked field names, data types, shapes, values and missing positions. See public_comparison.csv for the complete inventory.

All 20 two-lead precipitation arrays matched. This includes 11,219,120 historical member entries and 10,282,160 other entries (historical observations, operational members and operational observations). The check covers the 21,501,280 entries used to construct the station inputs before masks. It does not cover unused variables in the complete ZIP. It checks transcription and provenance. Observational coverage is a separate issue addressed by the RMI and KNMI experiments.
