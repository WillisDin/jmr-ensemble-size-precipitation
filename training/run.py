"""Rescore archived fits and bootstrap three training comparisons without refitting."""
import argparse
import json
import os
from pathlib import Path
import sys
from itertools import product, combinations

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

SCHEMES = {"frozen": ("frozen51", "frozen11"),
           "matched": ("fit51_full", "fit11_reduced"),
           "fixed51": ("fit51_full", "fit51_reduced")}
SEEDS = [0, 201731, 201732, 201733]
DATES = pd.date_range("2017-01-01", periods=730)
QUARTER = DATES.to_period("Q").astype(str).to_numpy()


def load_panel(root, lead, csg):
    src = root / "package/inputs_local"
    table = pd.read_csv(root / "models/thresholds.csv", dtype={"q95_mm": str})
    rows = table[(table.lead == lead) & (table.rule == "original")].sort_values("index")
    np.testing.assert_array_equal(rows["index"], np.arange(122))
    u = rows.q95_mm.astype(float).to_numpy()
    assert np.isfinite(u).sum() == 116
    parts, obs, lat, lon, country = [], [], [], [], []
    step = lead // 24 - 1
    for k, name in enumerate(csg.COUNTRIES):
        with np.load(src / f"evidence/{name}_steps24_48.npz") as z:
            assert z["step_hours"][step] == lead
            np.testing.assert_array_equal(z["station_id"], rows.station_id[rows.country == name])
            np.testing.assert_array_equal(z["forecast_time_ns"].astype("datetime64[ns]"),
                                          DATES.to_numpy(dtype="datetime64[ns]"))
            # Convert metres in double precision before multiplying by 1000.
            parts.append(z["forecast_tp_m"][..., step].transpose(2, 0, 1).astype(float) * 1000.)
            obs.append(z["forecast_obs_tp_m"][:, step, :].astype(float) * 1000.)
            lat.extend(z["station_latitude"])
            lon.extend(z["station_longitude"])
            country.extend([k] * len(z["station_id"]))
    np.testing.assert_array_equal(np.array(csg.COUNTRIES)[country], rows.country)
    x, y = np.concatenate(parts, axis=1), np.concatenate(obs, axis=1)
    assert x.shape == (730, 122, 51) and np.isfinite(x).all() and x.min() > -.1
    d, site = np.where(np.isfinite(y) & np.isfinite(u))
    assert len(d) == 84111 and np.unique(site).size == 116
    phase = (DATES + pd.Timedelta(hours=lead)).day_of_year.to_numpy()[d] * (2*np.pi/365.25)
    hist = json.loads((src / f"inputs/outputs/models/step{lead}_m2_summary.json").read_text())
    assert hist["step_hour"] == lead and hist["final_fit"]["success"]
    frozen = np.array(hist["final_fit"]["params"])
    draws = np.array(json.loads((src / f"results/step{lead}_original_unrestricted_subsets.json").read_text()))
    assert draws.shape == (100, 11) and draws.min() == 0 and draws.max() == 50
    assert np.all(np.diff(np.sort(draws, axis=1), axis=1) > 0)
    return (np.maximum(x[d, site], 0), np.maximum(y[d, site], 0), u[site],
            np.array(country)[site], phase, d, site, np.array(lat), np.array(lon), frozen, draws)


def panel_scores(root, lead, csg):
    x, y, u, country, phase, day, site, lat, lon, frozen, draws = load_panel(root, lead, csg)
    fits = pd.read_csv(root / "matched/results/fits.csv")
    fits = fits[fits.lead == lead]
    assert len(fits) == 32 and fits.converged.eq(True).all() and fits.gradient_inf.max() < 1e-5
    n = len(day)
    columns = ("frozen51", "frozen11", "fit51_full", "fit51_reduced", "fit11_reduced",
               "raw51", "raw11", "expected_emp")
    out = {key: np.zeros(n) for key in columns}
    subset_totals = np.zeros((len(draws), 2))
    held_out = np.zeros(n, dtype=int)
    for quarter in pd.unique(QUARTER):
        ids = np.flatnonzero(QUARTER == quarter)
        select = QUARTER[day] == quarter
        train = (np.arange(730) < ids[0]-7) | (np.arange(730) > ids[-1]+7)
        fold = fits[fits.quarter == quarter].sort_values("seed")
        np.testing.assert_array_equal(fold.seed, SEEDS)
        np.testing.assert_array_equal(fold.train_size, [51, 11, 11, 11])
        for key, value in (("n_days_train", train.sum()), ("n_train", train[day].sum()),
                           ("n_days_test", len(ids)), ("n_test", select.sum())):
            assert fold[key].eq(value).all()
        coefficients = fold[[f"p{i}" for i in range(13)]].to_numpy()
        assert np.isfinite(coefficients).all()
        held_out[select] += 1
        xx, yy, uu, cc, phi = (v[select] for v in (x, y, u, country, phase))
        ref = np.maximum(0., yy-uu)
        scale = np.maximum(1., uu)
        for i, members in enumerate([np.arange(51), *draws]):
            a = xx[:, members]
            m = a.shape[1]
            data = csg.inputs(a, yy, uu, cc, phi)
            def score(p):
                shape, theta, shift, _, _ = csg.predict(p, data)
                edge = shift*scale+uu
                return csg.crps(shape, theta*scale/edge, 1., ref/edge, np.flatnonzero(ref))*edge
            # The half mean pairwise distance below excludes self-pairs.
            z = np.sort(np.maximum(a-uu[:, None], 0.), axis=1)
            dist = (z @ (2*np.arange(m)+1-m))/(m*(m-1))
            empirical = abs(z-ref[:, None]).mean(1)-dist*(m-1)/m
            hist = score(frozen)
            fit51 = score(coefficients[0])
            if i == 0:
                out["frozen51"][select] = hist
                out["fit51_full"][select] = fit51
                out["raw51"][select] = empirical
                out["expected_emp"][select] = dist*(1/11-1/51)
            else:
                # Average scores across the three fold-specific fits, never coefficients.
                fit11 = np.mean([score(p) for p in coefficients[1:]], axis=0)
                for key, v in (("frozen11", hist), ("fit51_reduced", fit51),
                               ("fit11_reduced", fit11), ("raw11", empirical)):
                    out[key][select] += v/len(draws)
                subset_totals[i-1] += (hist.sum(), empirical.sum())
    assert np.all(held_out == 1) and np.isfinite(np.array(list(out.values()))).all()
    ref = pd.read_csv(root / "package/inputs_local/results/member_subset_scores.csv")
    ref = ref[(ref.lead == lead) & (ref.design == "original_unrestricted")].sort_values("replicate")
    np.testing.assert_array_equal(ref.replicate, np.arange(100))
    np.testing.assert_allclose(subset_totals/n, ref[["m2", "raw_empirical"]], atol=1e-9, rtol=0)
    return out, day, site, country, lat, lon


def interval(row, name, values):
    low, high = np.quantile(values[1:], [.025, .975])
    row.update({name: values[0], name+"_lo": low, name+"_hi": high})


def summarize(lead, daily, weights, tables):
    # Row zero retains the original sample. The other rows share day weights.
    totals = weights @ daily.to_numpy(dtype=float)
    values = dict(zip(daily.columns, totals.T))
    means = {k: v/values["n"] for k, v in values.items()}
    r, s, e = [means[k] for k in ("raw51", "raw11", "expected_emp")]
    assert min(r.min(), s.min(), e.min()) > 0
    estimates = {}
    for name, (full, reduced) in SCHEMES.items():
        a, b = means[full], means[reduced]
        levels = 100*(1-a/r), 100*(1-b/s), 100*(1-b/r)
        stats = dict(L51_mm=a, L11_mm=b, dL_mm=b-a, expected_emp_mm=e, ratio=(b-a)/e,
                     raw51_mm=r, raw11_mm=s, D51_mm=a-r, D11_mm=b-s, D11_fixed_mm=b-r,
                     skill51_pct=levels[0], skill11_pct=levels[1], skill11_fixed_pct=levels[2],
                     change_pp=levels[1]-levels[0], change_fixed_pp=levels[2]-levels[0])
        estimates[name] = stats
        row = dict(lead=lead, training=name, n=int(values["n"][0]))
        for key, v in stats.items():
            interval(row, key, v)
        tables["summary"].append(row)
        print(lead, name, "ratio", row["ratio"], "skill change", row["change_pp"], flush=True)
    for second, first in combinations(SCHEMES, 2):
        row = dict(lead=lead, first=first, second=second)
        for key, label in (("dL_mm", "dL_difference_mm"), ("ratio", "ratio_difference_pp"),
                           ("change_pp", "change_difference_pp"), ("change_fixed_pp", "change_fixed_difference_pp")):
            diff = estimates[first][key]-estimates[second][key]
            interval(row, label, diff*100 if key == "ratio" else diff)
        tables["contrasts"].append(row)


def sensitivity(lead, scores, day, site, country, lat, lon, names, tables):
    # Use the archive's equirectangular grid and all four half-cell offsets.
    east = 111.2*lon*np.cos(np.deg2rad(50.))
    north = 111.2*lat
    data = np.column_stack([scores[k] for k in ("frozen51", "frozen11", "fit51_full",
                                               "fit11_reduced", "expected_emp")])
    def append(group, label, n, stations, cells, v):
        for training, col in (("frozen", 0), ("matched", 2)):
            a, b, e = v[col], v[col+1], v[-1]
            assert e > 0
            tables["sensitivity"].append(dict(lead=lead, training=training, group=group,
                level=label, n=n, stations=stations, cells=cells, L51_mm=a, L11_mm=b,
                dL_mm=b-a, expected_emp_mm=e, ratio=(b-a)/e))
    for group, ids, labels in (("country", country, dict(enumerate(names))),
                               ("quarter", QUARTER[day], {q: q for q in pd.unique(QUARTER)})):
        for key, label in labels.items():
            use = ids == key
            append(group, label, int(use.sum()), np.unique(site[use]).size, 0, data[use].mean(0))
    for dx, dy in product((0, 100), repeat=2):
        points = np.floor(np.column_stack([east[site]+dx, north[site]+dy])/200).astype(int)
        occupied, cell = np.unique(points, axis=0, return_inverse=True)
        label = f"x{dx}_y{dy}"
        means = []
        for k, (i, j) in enumerate(occupied):
            use = cell == k
            v = data[use].mean(0)
            means.append(v)
            tables["cells"].append(dict(lead=lead, level=label, ix=i, iy=j, n=int(use.sum()),
                stations=np.unique(site[use]).size, frozen51=v[0], frozen11=v[1],
                fit51_full=v[2], fit11_reduced=v[3], expected_emp=v[4]))
        append("grid", label, len(site), np.unique(site).size, len(occupied), np.mean(means, axis=0))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="Restored research archive")
    ap.add_argument("output", type=Path, help="New output directory")
    args = ap.parse_args()
    root, dst = args.root.resolve(), args.output.resolve()
    if dst.exists():
        ap.error("Use a new output directory")
    sys.path[:0] = [str(root/"models"), str(root/"rank")]
    import csg
    from rank_weather import weather_weights
    w = np.vstack([np.ones(len(DATES)), weather_weights(DATES)])
    tables = {key: [] for key in ("summary", "contrasts", "sensitivity", "cells", "daily")}
    for h in (24, 48):
        scores, day, site, country, lat, lon = panel_scores(root, h, csg)
        daily = pd.DataFrame({"n": np.bincount(day), **{k: np.bincount(day, weights=v)
                                                        for k, v in scores.items()}})
        summarize(h, daily, w, tables)
        sensitivity(h, scores, day, site, country, lat, lon, csg.COUNTRIES, tables)
        daily.insert(0, "init", DATES.strftime("%Y-%m-%d"))
        daily.insert(0, "lead", h)
        tables["daily"].extend(daily.to_dict("records"))
    dst.mkdir(parents=True, exist_ok=False)
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(dst/f"{key}.csv", index=False, float_format="%.15g")


if __name__ == "__main__":
    main()
