#!/usr/bin/env python3
"""Independent fixed-fit CSG replay for EarthArXiv 15640, using NumPy and SciPy.

Usage (Python 3.9+, NumPy >= 1.22, SciPy >= 1.8):
    python3 m2_replay.py PROJECT_ROOT --out m2_replay.csv

Inputs: evidence/{country}_steps24_48.npz, evidence/official_reforecast_coordinates.npz,
inputs/outputs/models/step{24,48}_m2_summary.json (13 fitted parameters per lead),
results/step{24,48}_control10_subsets.json, results/model_scores.csv and
results/member_subset_scores.csv. The two CSVs are used only as score checks.
No project code is imported. Full-51 scores and each of 100 archived control + 10
draws per lead are evaluated with the original parameters, not newly fitted.
These draws do not provide an exact design mean or independent weather samples.

CRPS is in mm and Brier score is unitless. In the output, reference columns
and absolute errors are blank when no archived score for that target exists.
The script never overwrites an existing file.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaincc as Q, gammaln


COUNTRIES = ("austria", "belgium", "france", "germany", "netherlands")
SCORES = ("twcrps_mm", "crps_mm", "brier")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load_cases(root, lead, with_index=False):
    e = root / "evidence"
    with np.load(e / "official_reforecast_coordinates.npz", allow_pickle=False) as c:
        steps = c["step"][c["selected_step_indices"]]
        check(steps.tolist() == [24, 48] and c["valid_time_dims"].tolist() ==
              ["time", "year", "step"], "Unexpected time coordinates")
        n = steps.tolist().index(lead)
        year = c["valid_time"][:, :, n].astype("datetime64[Y]").astype(int) + 1970
        train = (year >= 1997) & (year <= 2016)
        lag = c["year"]
    expected = np.arange(np.datetime64("2017-01-01"), np.datetime64("2019-01-01"))
    blocks = []
    indices = []
    stations = training_count = 0
    for country, name in enumerate(COUNTRIES):
        with np.load(e / f"{name}_steps24_48.npz", allow_pickle=False) as c:
            check(np.array_equal(c["step_hours"], steps) and
                  np.array_equal(c["reforecast_lag_years"], lag), "Incompatible coordinates")
            check(c["forecast_dims"].tolist() == ["station_id", "number", "time", "step"]
                  and c["forecast_obs_dims"].tolist() == ["time", "step", "station_id"]
                  and c["reforecast_obs_dims"].tolist() == ["time", "year", "step", "station_id"],
                  "Unexpected data dimensions")
            dates = c["forecast_time_ns"].astype("datetime64[ns]").astype("datetime64[D]")
            check(np.array_equal(dates, expected), "Unexpected initialization dates")
            valid_days = dates + np.timedelta64(lead // 24, "D")
            doy = (valid_days - valid_days.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1
            historical = np.maximum(0, 1000 * c["reforecast_obs_tp_m"][:, :, n, :][train].astype(float))
            training_count += int(np.isfinite(historical).sum())
            u = np.array([np.quantile(t[np.isfinite(t)], 0.95, method="median_unbiased")
                          if np.isfinite(t).any() else np.nan for t in historical.T])
            stations += int(np.isfinite(u).sum())
            obs = np.maximum(0, c["forecast_obs_tp_m"][:, n, :].astype(float) * 1000)
            x = c["forecast_tp_m"][:, :, :, n].astype(float).transpose(2, 0, 1) * 1000
            x = np.where(x <= -0.1, np.nan, np.maximum(x, 0))
            i, j = np.where(np.isfinite(obs) & np.isfinite(u)[None, :] & np.isfinite(x).all(axis=2))
            indices.append(i)
            blocks.append((x[i, j], obs[i, j], u[j], doy[i], np.full(len(i), country)))
    out = tuple(np.concatenate(parts) for parts in zip(*blocks))
    check(stations == 116 and out[0].shape == (84111, 51)
          and training_count == {24: 463537, 48: 463536}[lead], "Panel does not match the preprint")
    return out + (np.concatenate(indices),) if with_index else out


def softplus(x):
    return np.logaddexp(0.0, x)


def csg_crps(y, d, k, theta, ratio):
    """Integrate the Gamma survival function and its square on [d, infinity).

    For X ~ Gamma(k,theta), the predictive variable is max(0,X-d).
    A(t) = integral_t^infty P(X>x) dx, B(t) = integral_t^infty P(X>x)^2 dx.
    CRPS = y - 2*[A(d)-A(d+y)] + B(d), for y >= 0. Quantities are in mm.
    """
    mean = k * theta
    z = d / theta
    q, q1 = Q(k, z), Q(k + 1, z)
    ad = mean * q1 - d * q
    bd = mean * (q1**2 - ratio * Q(2 * k + 1, 2 * z)) - d * q**2
    # A(d)-A(d+y) vanishes exactly on the point mass at y=0.
    integral = np.zeros_like(y)
    i = y > 0
    r = (d[i] + y[i]) / theta[i]
    integral[i] = ad[i] - mean[i] * Q(k[i] + 1, r) + (d[i] + y[i]) * Q(k[i], r)
    crps = y - 2 * integral + bd
    check(np.all(np.isfinite(crps)) and crps.min() >= -1e-10, "Non-finite or negative score")
    return crps, q


def evaluate(members, y, u, scale, intercept, params, tail_only=False):
    """Equations (1)-(4). The empirical predictors change, the fitted coefficients do not."""
    logm = np.log1p(members.mean(axis=1) / scale)
    logs = np.log1p(members.std(axis=1, ddof=1) / scale)
    p0 = (members == 0).mean(axis=1)
    b1, b2, g1, g2 = softplus(params[[7, 8, 10, 11]])
    mu = softplus(intercept + b1 * logm - b2 * p0) + 1e-6
    variance = softplus(params[9] + g1 * logm + g2 * logs) + 1e-6
    d = (softplus(params[12]) + 1e-6) * scale
    k = mu**2 / variance
    theta = (variance / mu) * scale
    ratio = np.exp(gammaln(k + 0.5) - gammaln(k + 1)) / np.sqrt(np.pi)
    tail, prob = csg_crps(np.maximum(y - u, 0), d + u, k, theta, ratio)
    if tail_only:
        return tail
    crps, _ = csg_crps(y, d, k, theta, ratio)
    brier = (prob - (y > u))**2
    return np.array([tail.mean(), crps.mean(), brier.mean()])


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def replay(root, lead):
    results = root / "results"
    fit = json.loads((root / "inputs" / "outputs" / "models" /
                      f"step{lead}_m2_summary.json").read_text(encoding="utf-8"))
    p = np.array(fit["final_fit"]["params"], dtype=float)
    check(fit["step_hour"] == lead and fit["final_fit"]["success"] and not fit["final_fit"]["topo"]
          and p.shape == (13,) and np.all(np.isfinite(p)), "Unexpected M2 fit")
    x, y, u, doy, countries = load_cases(root, lead)
    scale = np.maximum(u, 1)
    phase = 2 * np.pi * doy / 365.25
    intercept = p[countries] + p[5] * np.sin(phase) + p[6] * np.cos(phase)
    subsets = json.loads((results / f"step{lead}_control10_subsets.json").read_text(encoding="utf-8"))
    full, = [r for r in read_table(results / "model_scores.csv")
             if r["model"] == "M2" and int(r["lead"]) == lead]
    archive = sorted([r for r in read_table(results / "member_subset_scores.csv")
                      if r["design"] == "control10" and int(r["lead"]) == lead],
                     key=lambda r: int(r["replicate"]))
    check(len(subsets) == 100 and [int(r["replicate"]) for r in archive] == list(range(100)),
          "Unexpected archived draws")
    rows = []
    for i, indices in enumerate([list(range(51))] + subsets, start=-1):
        m = 51 if i == -1 else 11
        check(len(indices) == len(set(indices)) == m and min(indices) == 0 and max(indices) < 51,
              "Invalid control-member design")
        scores = evaluate(x[:, indices], y, u, scale, intercept, p)
        row = dict(lead_h=lead, design="full51" if i == -1 else "control10",
                   replicate="" if i == -1 else i, n_station_dates=len(y))
        reference = full if i == -1 else {"twcrps_mm": archive[i]["m2"]}
        for key, value in zip(SCORES, scores):
            row[key] = f"{value:.16f}"
            if key in reference:
                err = abs(value - float(reference[key]))
                row["archive_" + key] = reference[key]
                row["abs_error_" + key] = f"{err:.9g}"
                check(err < 1e-9, f"Score mismatch at {lead} h, draw {i}, {key}, error {err}")
        rows.append(row)
    print(f"+{lead} h, full-51 twCRPS {rows[0]['twcrps_mm']}, control+10 mean twCRPS "
          f"{np.mean([float(r['twcrps_mm']) for r in rows[1:]]):.12f}, max twCRPS error "
          f"{max(float(r['abs_error_twcrps_mm']) for r in rows):.3g} mm")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Recompute fixed-fit CSG scores using special functions.")
    parser.add_argument("root", type=Path, help="Project root with evidence/, inputs/ and results/")
    parser.add_argument("--out", type=Path, default=Path("m2_replay.csv"), help="New CSV path")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists. Use a fresh filename.")
    rows = [row for lead in (24, 48) for row in replay(args.root, lead)]
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified 2 full ensemble and 200 subset forecasts. Wrote {len(rows)} rows to {args.out}.")


if __name__ == "__main__":
    main()
