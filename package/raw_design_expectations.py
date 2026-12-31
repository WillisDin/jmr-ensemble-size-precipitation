#!/usr/bin/env python3
"""Audit EUPPBench 6 h precipitation RAW q95-twCRPS, in mm.

Usage (Python 3.9+, NumPy >=1.22):
    python3 raw_design_expectations.py PROJECT_ROOT --out raw_design_expectations.csv

Read only the five country archives and official valid dates under evidence/ for
the exact scores. The original results/member_subset_scores.csv and eight
results/step{lead}_{design}_subsets.json files are used ONLY for a posteriori
checks. This script does not import the project, fit M2 or score its predictions.
It is a retrospective calculation conditional on the archived weather cases
and uniform draws without replacement inside each design. It does not estimate
sampling uncertainty across years, stations or climate regimes. No private path
is needed. The output path must be a new file.

For each case set z_i=max(x_i,u), z_y=max(y,u). Write a_i for the case mean
of |z_i-z_y|, b_ij for the case mean of |z_i-z_j|. For fixed subset size m,
pi_i and pi_ij are the single and joint design inclusion probabilities.
The exact design expectation is
    sum_i pi_i a_i/m - sum_{i<j} pi_ij b_ij / denominator,
using m(m-1) for adjusted RAW and m^2 for empirical RAW. Linearity holds even
when members are statistically dependent. The interpretation of the adjusted
score as estimating a latent-distribution score requires additional assumptions.

CSV fields: exact_* are full or exact design means, delta_* subtract full-51,
archive_mean_* average the original 100 subset scores. archive_minus_exact_*
measure finite draws versus design expectations. max_abs_replay_error_mm checks
both archived RAW columns one subset at a time. Empty cells are not applicable.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


COUNTRIES = ("austria", "belgium", "france", "germany", "netherlands")
DESIGNS = ("full51", "original_unrestricted", "control10", "perturbed11", "control5pairs")
LEADS = (24, 48)
SCORES = ("adjusted", "empirical")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def panel(evidence, lead):
    """Apply section II of the preprint to the untouched NPZ archives."""
    k = LEADS.index(lead)
    with np.load(evidence / "official_reforecast_coordinates.npz", allow_pickle=False) as c:
        require(np.array_equal(c["step"][c["selected_step_indices"]], LEADS),
                "Unexpected official steps")
        require(c["valid_time_dims"].tolist() == ["time", "year", "step"],
                "Unexpected valid-time dimensions")
        valid = c["valid_time"][:, :, k].astype("datetime64[D]")
        lag = c["year"]
    train = (valid >= np.datetime64("1997-01-01")) & (valid < np.datetime64("2017-01-01"))
    expected_dates = np.arange(np.datetime64("2017-01-01"), np.datetime64("2019-01-01"))
    xs, ys, thresholds, ntrain = [], [], [], 0
    for country in COUNTRIES:
        with np.load(evidence / (country + "_steps24_48.npz"), allow_pickle=False) as c:
            require(np.array_equal(c["step_hours"], LEADS) and
                    np.array_equal(c["reforecast_lag_years"], lag), "Coordinate mismatch")
            require(c["forecast_dims"].tolist() == ["station_id", "number", "time", "step"]
                    and c["forecast_obs_dims"].tolist() == ["time", "step", "station_id"]
                    and c["reforecast_obs_dims"].tolist() == ["time", "year", "step", "station_id"],
                    "Unexpected array dimensions")
            dates = c["forecast_time_ns"].astype("datetime64[ns]").astype("datetime64[D]")
            require(np.array_equal(dates, expected_dates), "Unexpected initialization dates")
            t = c["reforecast_obs_tp_m"][:, :, k, :][train].astype(float) * 1000
            t = np.maximum(t, 0.0)
            # All thresholds use observed amounts and actual valid years, never the test set.
            ntrain += int(np.isfinite(t).sum())
            u = np.array([np.quantile(a[np.isfinite(a)], 0.95, method="median_unbiased")
                          if np.isfinite(a).any() else np.nan for a in t.T])  # Hyndman-Fan type 8
            v = np.maximum(c["forecast_obs_tp_m"][:, k, :].astype(float) * 1000, 0.0)
            x = c["forecast_tp_m"][:, :, :, k].transpose(2, 0, 1).astype(float) * 1000
            x = np.where(x <= -0.1, np.nan, np.maximum(x, 0.0))
            keep = np.isfinite(u)[None, :] & np.isfinite(v) & np.isfinite(x).all(axis=2)
            xs.append(np.maximum(x, u[None, :, None])[keep])
            ys.append(np.maximum(v, u[None, :])[keep])
            thresholds.extend(u[np.isfinite(u)])
    x, y = np.vstack(xs), np.concatenate(ys)
    require(ntrain == (463537, 463536)[k] and len(thresholds) == 116
            and x.shape == (84111, 51) and y.shape == (84111,), "Panel differs from section II")
    return x, y, ntrain, len(thresholds)


def inclusion(design):
    """Return m, pi_i and pi_ij. Member 0 is control, pairs are (1,2),...,(49,50)."""
    m = 51 if design == "full51" else 11
    if design in ("full51", "original_unrestricted"):
        pi = np.full(51, m / 51)
        joint = np.full((51, 51), m * (m - 1) / (51 * 50))
    else:
        control = int(design in ("control10", "control5pairs"))
        n = m - control
        pi = np.full(51, n / 50)
        pi[0] = control
        joint = np.full((51, 51), n * (n - 1) / (50 * 49))
        joint[0, :] = joint[:, 0] = control * n / 50
        if design == "control5pairs":
            pair = np.arange(50) // 2
            joint[1:, 1:] = np.where(pair[:, None] == pair[None, :], 5 / 25, 5 * 4 / (25 * 24))
    np.fill_diagonal(joint, 0.0)
    require(np.isclose(pi.sum(), m) and np.allclose(joint.sum(axis=1), (m - 1) * pi),
            "Inclusion probabilities inconsistent")
    return m, pi, joint


def components(x, y):
    """Mean member and pair terms. One row at a time limits memory."""
    a = np.abs(x - y[:, None]).mean(axis=0)
    v = np.ascontiguousarray(x.T)
    b = np.zeros((len(a), len(a)))
    for i in range(len(a) - 1):
        b[i, i+1:] = np.abs(v[i+1:] - v[i]).mean(axis=1)
    return a, b  # strict upper triangle, each unordered pair counted once


def scores(first, pairs, m):
    return first / m - pairs / np.array([m * (m - 1), m * m])


def check_archive(results, lead, design, a, b, rows):
    """Replay all archived subsets, independent of the design-expectation calculation."""
    path = results / f"step{lead}_{design}_subsets.json"
    subsets = json.loads(path.read_text(encoding="utf-8"))
    entries = [r for r in rows if int(r["lead"]) == lead and r["design"] == design]
    entries.sort(key=lambda r: int(r["replicate"]))
    require(len(subsets) == 100 and [int(r["replicate"]) for r in entries] == list(range(100)),
            f"Unexpected archived draws for {lead}, {design}")
    original = np.array([[float(r["raw_" + name]) for name in SCORES] for r in entries])
    replay = []
    for subset in subsets:
        idx = np.sort(np.asarray(subset))
        require(idx.shape == (11,) and np.issubdtype(idx.dtype, np.integer)
                and idx[0] >= 0 and idx[-1] < 51 and np.all(np.diff(idx) > 0), "Invalid subset")
        if design in ("control10", "control5pairs"):
            require(idx[0] == 0, "Missing control")
        elif design == "perturbed11":
            require(idx[0] > 0, "Unexpected control")
        if design == "control5pairs":
            require(np.all(idx[1::2] % 2 == 1) and np.all(idx[1::2] + 1 == idx[2::2]),
                    "Incomplete perturbation pair")
        replay.append(scores(a[idx].sum(), b[np.ix_(idx, idx)].sum(), len(idx)))
    err = float(np.max(np.abs(np.asarray(replay) - original)))
    require(err < 1e-10, f"Subset replay failed for {lead}, {design}, error {err} mm")
    return original.mean(axis=0), err, len(entries)


def audit(root):
    output = []
    results = root / "results"
    with (results / "member_subset_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for lead in LEADS:
        x, y, ntrain, nstations = panel(root / "evidence", lead)
        a, b = components(x, y)
        # Independent sorted-value identity for full-ensemble pair distances.
        full = scores(np.abs(x - y[:, None]).sum(axis=1).mean(),
                      (np.sort(x, axis=1) * (2 * np.arange(51) - 50)).sum(axis=1).mean(), 51)
        for design in DESIGNS:
            m, pi, joint = inclusion(design)
            exact = scores(np.dot(pi, a), (joint * b).sum(), m)
            if design == "full51":
                np.testing.assert_allclose(exact, full, rtol=0, atol=1e-12)
                full = exact
            if design == "original_unrestricted":
                expected = [full[0], full[0] + 51 / 11 * (full[1] - full[0])]
                np.testing.assert_allclose(exact, expected, rtol=0, atol=1e-12)
            row = dict(lead_h=lead, design=design, members=m, n_train_obs=ntrain,
                       n_stations=nstations, n_station_dates=len(y))
            for j, name in enumerate(SCORES):
                row[f"exact_{name}_mm"] = f"{exact[j]:.15f}"
                delta = exact[j] - full[j]
                row[f"delta_{name}_mm"] = f"{0 if abs(delta) < 1e-14 else delta:.15f}"
            if m != 51:
                means, err, n = check_archive(results, lead, design, a, b, rows)
                row["archive_draws"] = n
                for j, name in enumerate(SCORES):
                    row[f"archive_mean_{name}_mm"] = f"{means[j]:.15f}"
                    row[f"archive_minus_exact_{name}_mm"] = f"{means[j] - exact[j]:.15f}"
                row["max_abs_replay_error_mm"] = f"{err:.6g}"
            output.append(row)
    return output


def main():
    p = argparse.ArgumentParser(description="Independent RAW q95-twCRPS design-expectation check.")
    p.add_argument("root", type=Path, help="Project directory containing evidence/ and results/")
    p.add_argument("--out", type=Path, default=Path("raw_design_expectations.csv"),
                   help="New UTF-8 CSV file (existing files are never replaced)")
    args = p.parse_args()
    output = audit(args.root)
    fields = list(dict.fromkeys(key for row in output for key in row))
    with args.out.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(output)
    print(f"Wrote {len(output)} rows to {args.out}. Verified 800 subsets and 1,600 RAW scores.")


if __name__ == "__main__":
    main()
