#!/usr/bin/env python3
"""Build the six station NPZ inputs from the extracted EUPPBench v1.0 Zarr files.

python3 prepare.py STATION_ZARR_PARENT NEW_EVIDENCE_DIR [--compare EXISTING_EVIDENCE_DIR]

No download, unit conversion, masking, interpolation, fitting or model selection.
Requires NumPy and Zarr 2.x. Source stores and comparison files are read-only.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr


SITES = {"austria": 4, "belgium": 29, "france": 8, "germany": 51, "netherlands": 30}
STORES = {
    "forecast": "ensemble_forecasts",
    "forecast_obs": "forecasts_observations",
    "reforecast": "ensemble_reforecasts",
    "reforecast_obs": "reforecasts_observations",
}
AXES = {
    "forecast": ("station_id", "number", "time", "step"),
    "forecast_obs": ("time", "step", "station_id"),
    "reforecast": ("station_id", "time", "number", "year", "step"),
    "reforecast_obs": ("time", "year", "step", "station_id"),
}
STATIC = ("station_id", "station_name", "station_latitude", "station_longitude",
          "station_altitude", "model_altitude")
LEADS = np.array([24, 48], dtype=np.int16)
# Missing counts in the two observation slices of the released benchmark.
MISSING = {"austria": (28, 583), "belgium": (0, 0), "france": (84, 6354),
           "germany": (6173, 43191), "netherlands": (2944, 18388)}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def field(store, name):
    path = store / name
    if not (path / ".zarray").is_file():
        raise FileNotFoundError(f"Missing Zarr v2 array {path}")
    a = zarr.open_array(str(path), mode="r")
    require("_ARRAY_DIMENSIONS" in a.attrs, f"Missing dimensions in {path}")
    require(a.nchunks_initialized == a.nchunks, f"Incomplete chunks in {path}")
    return a


def ordered(array, axes, data=None):
    """Return data in the specified semantic order. Never infer an axis from its size."""
    dims = tuple(array.attrs["_ARRAY_DIMENSIONS"])
    require(len(dims) == len(axes) and set(dims) == set(axes),
            f"Expected dimensions {axes}, found {dims}")
    if data is None:
        data = array[:]
    return np.transpose(data, [dims.index(name) for name in axes])


def vector(store, name, dimension=None):
    a = field(store, name)
    return ordered(a, (dimension or name,))


def time_values(a, data):
    """Decode integer CF units used in the v1 station archive without inferring lag years."""
    units = a.attrs["units"]
    unit, origin = units.split(" since ", 1)
    table = {"hours": "h", "days": "D", "seconds": "s"}
    require(unit in table and np.issubdtype(data.dtype, np.integer),
            f"Unexpected time encoding {units} and dtype {data.dtype}")
    require(a.attrs.get("calendar", "standard") in ("proleptic_gregorian", "gregorian", "standard"),
            "Unexpected calendar")
    return np.datetime64(origin, "ns") + data.astype(f"timedelta64[{table[unit]}]")


def indices(store):
    a = field(store, "step")
    require(a.attrs.get("units") == "hours", f"Unexpected step units in {store.name}")
    steps = ordered(a, ("step",))
    np.testing.assert_array_equal(steps, np.arange(6, 121, 6))
    ix = np.flatnonzero(np.isin(steps, LEADS))
    np.testing.assert_array_equal(steps[ix], LEADS)
    return steps, ix.astype(np.int64)


def slice_steps(a, ix):
    pos = tuple(a.attrs["_ARRAY_DIMENSIONS"]).index("step")
    selection = [slice(None)] * a.ndim
    selection[pos] = ix
    return a.oindex[tuple(selection)]


def precipitation(store, kind, ix, n):
    a = field(store, "tp6")
    dims = tuple(a.attrs["_ARRAY_DIMENSIONS"])
    axes = AXES[kind]
    values = slice_steps(a, ix)
    if "surface" in dims:
        pos = dims.index("surface")
        require(values.shape[pos] == 1, f"Non-singleton surface in {store.name}")
        values = np.squeeze(values, axis=pos)
        dims = dims[:pos] + dims[pos + 1:]
    require(len(dims) == len(axes) and set(dims) == set(axes),
            f"Unexpected tp6 dimensions {dims} in {store.name}")
    values = np.transpose(values, [dims.index(name) for name in axes])
    historical = "reforecast" in kind
    sizes = dict(station_id=n, time=209 if historical else 730,
                 number=11 if historical else 51, year=20, step=2)
    require(values.shape == tuple(sizes[name] for name in axes), f"Wrong shape in {store.name}")
    dtype = np.float64 if kind.endswith("_obs") else np.float32
    require(values.dtype == dtype, f"Unexpected tp6 precision in {store.name}")
    require(not np.isinf(values).any(), f"Infinite tp6 in {store.name}")
    return values


def country_arrays(root, country):
    locations = {kind: root / f"stations_{suffix}_surface_postprocessed_{country}.zarr"
                 for kind, suffix in STORES.items()}
    n = SITES[country]
    static = {name: vector(locations["forecast"], name, "station_id") for name in STATIC}
    for name, v in static.items():
        require(v.shape == (n,), f"Wrong station dimension for {country} {name}")
        require(not v.dtype.hasobject, f"Unexpected object type for {name}")
    require(len(np.unique(static["station_id"])) == n, f"Repeated site code in {country}")
    times = {}
    records = {}
    official = {}
    for kind, store in locations.items():
        np.testing.assert_array_equal(vector(store, "station_id"), static["station_id"])
        steps, ix = indices(store)
        t = field(store, "time")
        time = time_values(t, ordered(t, ("time",)))
        historical = "reforecast" in kind
        count = 209 if historical else 730
        require(time.shape == (count,) and np.all(time[1:] > time[:-1]),
                f"Unexpected initialization times in {store.name}")
        times[kind] = time
        if historical:
            year = vector(store, "year")
            np.testing.assert_array_equal(year, np.arange(1, 21))
        if not kind.endswith("_obs"):
            np.testing.assert_array_equal(vector(store, "number"),
                                          np.arange(11 if historical else 51))
            vt = field(store, "valid_time")
            dimensions = ("time", "year", "step") if historical else ("time", "step")
            dates = time_values(vt, ordered(vt, dimensions, slice_steps(vt, ix)))
            if historical:
                require(dates.shape == (209, 20, 2), "Unexpected reforecast time shape")
                require(np.all(dates[:, 1:, :] > dates[:, :-1, :]), "Year labels out of order")
                require(np.all(dates[:, :, 1] - dates[:, :, 0] == np.timedelta64(24, "h")),
                        "Unexpected interval between verification dates")
                for j in range(2):
                    v = dates[:, :, j]
                    keep = (v >= np.datetime64("1997-01-01")) & (v < np.datetime64("2017-01-01"))
                    require(keep.sum() == len(np.unique(v[keep])) == 4074,
                            "Historical verification dates differ from v1")
                official = dict(year=year, step=steps, valid_time=dates.astype("datetime64[ns]"),
                                year_dims=np.asarray(["year"]), step_dims=np.asarray(["step"]),
                                valid_time_dims=np.asarray(dimensions),
                                valid_time_units=np.asarray(vt.attrs["units"]),
                                selected_step_indices=ix)
            else:
                np.testing.assert_array_equal(time, np.arange(np.datetime64("2017-01-01"),
                                                              np.datetime64("2019-01-01")))
                np.testing.assert_array_equal(dates, time[:, None] + LEADS.astype("timedelta64[h]"))
        panel = precipitation(store, kind, ix, n)
        expected = MISSING[country][int(historical)] if kind.endswith("_obs") else 0
        require(int(np.isnan(panel).sum()) == expected, f"Unexpected missing count in {store.name}")
        records[kind + "_tp_m"] = panel
        records[kind + "_dims"] = np.asarray(AXES[kind])
    for key in ("forecast", "reforecast"):
        np.testing.assert_array_equal(times[key], times[key + "_obs"])
    records.update(forecast_time_ns=times["forecast"].astype("datetime64[ns]").astype(np.int64),
                   reforecast_outer_time_ns=times["reforecast"].astype("datetime64[ns]").astype(np.int64),
                   reforecast_lag_years=official["year"].astype(np.int16), step_hours=LEADS, **static)
    return records, official


def equal(actual, expected, label):
    require(set(actual.keys()) == set(expected.keys()), f"Array inventory differs for {label}")
    for key in actual.keys():
        a, b = actual[key], expected[key]
        require(a.dtype == b.dtype, f"Different dtype in {label}/{key}: {a.dtype} versus {b.dtype}")
        np.testing.assert_array_equal(a, b, err_msg=f"{label}/{key}")


def save(path, payload, comparison):
    with path.open("xb") as f:
        np.savez_compressed(f, **payload)
    with np.load(path, allow_pickle=False) as saved:
        equal(saved, payload, path.name)
        if comparison is not None:
            with np.load(comparison / path.name, allow_pickle=False) as reference:
                equal(saved, reference, path.name)


def build(root, output, comparison=None):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose an unused evidence directory: {output}")
    require(root.is_dir(), f"Not a station Zarr root: {root}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix="eupp-prep-") as scratch:
        stage = Path(scratch) / "evidence"
        stage.mkdir()
        shared = None
        for country, n in SITES.items():
            record, coord = country_arrays(root, country)
            if shared is None:
                shared = coord
                forecast_time = record["forecast_time_ns"]
                reforecast_time = record["reforecast_outer_time_ns"]
            else:
                equal(coord, shared, f"{country} reforecast coordinates")
                np.testing.assert_array_equal(record["forecast_time_ns"], forecast_time)
                np.testing.assert_array_equal(record["reforecast_outer_time_ns"], reforecast_time)
            save(stage / f"{country}_steps24_48.npz", record, comparison)
            print(f"{country}: {n} stations verified", flush=True)
            del record
        save(stage / "official_reforecast_coordinates.npz", shared, comparison)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
    print(f"Saved six NPZ files in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Extracted parent of the station .zarr directories")
    parser.add_argument("output", type=Path, help="A new evidence/ directory")
    parser.add_argument("--compare", type=Path, help="Optional reference evidence/ with six NPZ files")
    args = parser.parse_args()
    build(args.root, args.output, args.compare)
