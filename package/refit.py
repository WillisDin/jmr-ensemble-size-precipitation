#!/usr/bin/env python3
"""Retrospective M2 re-fit, removing stations with a training zero run >=300 observations.

python3 refit.py PROJECT_ROOT ZERO_RUNS_CSV --out refit.csv
Requires Python 3.9+, NumPy >=1.22 and SciPy >=1.8. Reads the original project
NPZ evidence and the archived 13 parameter initial values. No original source code
is imported. The station table supplies only country, station ID and the training
zero-run flag. Held-out performance is never used in fitting. The cutoff is a
sensitivity scenario, not proof of a recording fault. No lambda reselection.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
from scipy.special import gammaincc as Q, gammaln, expit
from scipy.optimize import minimize

COUNTRIES = ("austria", "belgium", "france", "germany", "netherlands")
LAMBDA = 0.1


def check(condition, message):
    if not condition:
        raise ValueError(message)


def panel(root, flags, lead):
    source = root / "evidence"
    n = (24, 48).index(lead)
    with np.load(source / "official_reforecast_coordinates.npz", allow_pickle=False) as f:
        check(f["step"][f["selected_step_indices"]].tolist() == [24, 48], "Unexpected lead order")
        dates = f["valid_time"][:, :, n].astype("datetime64[D]")
        hist = (dates >= np.datetime64("1997-01-01")) & (dates < np.datetime64("2017-01-01"))
    fit, test, limits = [], [], []
    for c, name in enumerate(COUNTRIES):
        with np.load(source / f"{name}_steps24_48.npz", allow_pickle=False) as f:
            check(f["step_hours"].tolist() == [24, 48], "Unexpected steps")
            y = np.maximum(f["reforecast_obs_tp_m"][:, :, n, :][hist] * 1000, 0.)
            u = np.array([np.quantile(t[np.isfinite(t)], .95, method="median_unbiased")
                          if np.isfinite(t).any() else np.nan for t in y.T])
            limits.extend(u)
            retain = np.array([flags[(name, int(s))] if np.isfinite(v) else False
                               for s, v in zip(f["station_id"], u)])
            raw = f["reforecast_tp_m"][:, :, :, :, n].transpose(1, 3, 0, 2)[hist] * 1000.
            verify = f["forecast_tp_m"][:, :, :, n].transpose(2, 0, 1) * 1000.
            verify_y = np.maximum(f["forecast_obs_tp_m"][:, n, :] * 1000, 0.)
            days = f["forecast_time_ns"].astype("datetime64[ns]").astype("datetime64[D]")
            check(np.array_equal(days, np.arange(np.datetime64("2017-01-01"),
                                                  np.datetime64("2019-01-01"))), "Unexpected dates")
            for target, values, obs, valid in [(fit, raw, y, dates[hist]),
                                               (test, verify, verify_y, days + np.timedelta64(lead // 24, "D"))]:
                values[values <= -0.1] = np.nan
                np.maximum(values, 0, out=values)
                i, j = np.where(np.isfinite(obs) & np.isfinite(u)[None, :] & np.isfinite(values).all(axis=2))
                w = 2 * np.pi * ((valid - valid.astype("datetime64[Y]").astype("datetime64[D]")).astype(int) + 1) / 365.25
                target.append((values[i, j], obs[i, j], u[j], np.full(len(i), c), w[i], retain[j]))
    return [tuple(np.concatenate(t) for t in zip(*parts)) for parts in (fit, test)], limits


def features(data, reduced):
    x, obs, u, country, w, keep = data
    if reduced:
        x, obs, u, country, w = [v[keep] for v in (x, obs, u, country, w)]
    scale = np.maximum(u, 1.)
    return (obs / scale, country, np.sin(w), np.cos(w), np.log1p(x.mean(axis=1) / scale),
            np.log1p(x.std(axis=1, ddof=1) / scale), (x <= 0).mean(axis=1))


def positive(x):
    return np.logaddexp(0., x)


def predict(p, data):
    y, c, sn, cs, lm, ls, dry = data
    a, b, g, h = positive(p[[7, 8, 10, 11]])
    m = p[c] + p[5] * sn + p[6] * cs + a * lm - b * dry
    v = p[9] + g * lm + h * ls
    mu, var = positive(m) + 1e-6, positive(v) + 1e-6
    return mu**2 / var, var / mu, positive(p[12]) + 1e-6, expit(m), expit(v)


def crps(k, theta, d, y, nonzero, grad=False):
    # A(t) is the integrated gamma survival function above t, B its integrated square.
    # Score = y - 2[A(d)-A(d+y)] + B(d). Q(k+1,z) uses the recurrence.
    z = d / theta
    gl = gammaln(k + 1)
    q = Q(k, z)
    q1 = q + np.exp(k * np.log(z) - z - gl)
    mean = k * theta
    ratio = np.exp(gammaln(k + .5) - gl) / np.sqrt(np.pi)
    s = mean * (q1**2 - ratio * Q(2 * k + 1, 2 * z)) - d * q**2
    i = nonzero
    kd = k[i]
    obs = y[i]
    upper = d + obs
    end = upper / theta[i]
    qt = Q(kd, end)
    qt1 = qt + np.exp(kd * np.log(end) - end - gl[i])
    s[i] += obs - 2 * (mean[i] * (q1[i] - qt1) - d * q[i] + upper * qt)
    if not grad:
        return s
    # Derivative with respect to d. Euler homogeneity in (theta,d,y)
    # gives theta*dS/dtheta = S - d*dS/dd - y*dS/dy.
    gd = -q**2
    gd[i] += 2 * (q[i] - qt)
    gt = s - d * gd
    gt[i] -= obs * (1 - 2 * qt)
    return s, gd, gt


def loss(p, inputs, wet):
    y, c, sn, cs, lm, ls, dry = inputs
    k, theta, d, sm, sv = predict(p, inputs)
    score, gd, gt = crps(k, theta, d, y, wet, True)
    # Log-shape derivative by symmetric finite difference only.
    eps = 1e-5
    gk = (crps(k * (1 + eps), theta, d, y, wet) -
          crps(k * (1 - eps), theta, d, y, wet)) / (2 * eps)
    gm = (2 * gk - gt) * sm / (k * theta)
    gv = (gt - gk) * sv / (k * theta**2)
    g = np.r_[np.bincount(c, weights=gm, minlength=5), gm @ sn, gm @ cs, gm @ lm, -(gm @ dry),
              gv.sum(), gv @ lm, gv @ ls, gd.sum()] / len(y)
    g[[7, 8, 10, 11, 12]] *= expit(p[[7, 8, 10, 11, 12]])
    dev = p[:5] - p[:5].mean()
    g[:5] += 2 * LAMBDA * dev / 5
    return score.mean() + LAMBDA * (dev @ dev) / 5, g


def verify(p, test):
    x, y, u, c, w, keep = test
    x, y, u = x[keep].astype(float), y[keep], u[keep]
    scale = np.maximum(u, 1.)
    k, theta, d, _, _ = predict(p, features(test, True))
    ans = {"test_n": len(y)}
    for label, limit in (("twcrps", u), ("crps", np.zeros_like(u))):
        yt = np.maximum(y - limit, 0)
        # Work in units of (shift + limit), so the score routine receives scalar d=1.
        norm = d * scale + limit
        m2 = (crps(k, theta * scale / norm, 1., yt / norm, np.flatnonzero(yt)) * norm).mean()
        a = np.maximum(x, limit[:, None])
        pair = np.mean(np.sort(a, axis=1) @ (2 * np.arange(51) - 50))
        first = np.abs(a - np.maximum(y, limit)[:, None]).mean()
        raw = first - pair / (51 * 50)
        emp = first - pair / (51 * 51)
        for key, val in (("m2", m2), ("raw_adj", raw), ("raw_emp", emp),
                         ("delta_adj", m2 - raw), ("delta_emp", m2 - emp)):
            ans[f"{label}_{key}_mm"] = float(val)
    return ans


def run(root, source, lead):
    tic = time.monotonic()
    with source.open(encoding="utf-8-sig", newline="") as f:
        flags = {(r["country"], int(r["station_id"])): int(r["longest_zero_run"]) < 300
                 for r in csv.DictReader(f) if int(r["lead"]) == lead}
    check(len(flags) == 116 and sum(flags.values()) == 99, "Expected 99 retained stations")
    (fit, test), limits = panel(root, flags, lead)
    model = json.loads((root / f"inputs/outputs/models/step{lead}_m2_summary.json").read_text())
    np.testing.assert_allclose(model["q95_mm"], limits, rtol=0, atol=1e-12, equal_nan=True)
    record = model["final_fit"]
    check(record["lambda_l2"] == LAMBDA and record["success"], "Unexpected starting fit")
    p = np.array(record["params"])
    full = features(fit, False)
    base, gb = loss(p, full, np.flatnonzero(full[0]))
    print(lead, "full", base, record["objective"], np.linalg.norm(gb), record["gradient_norm"], flush=True)
    check(abs(base - record["objective"]) < 1e-8 and np.linalg.norm(gb) < 1e-5, "Historical fit check failed")
    reduced = features(fit, True)
    wet = np.flatnonzero(reduced[0])
    before, _ = loss(p, reduced, wet)
    step = [0]
    def obj(q):
        step[0] += 1
        val, g = loss(q, reduced, wet)
        if step[0] % 20 == 0:
            print(lead, step[0], val, np.linalg.norm(g), time.monotonic() - tic, flush=True)
        return val, g
    opt = minimize(obj, p, method="L-BFGS-B", jac=True, options=dict(maxiter=250, ftol=1e-10, gtol=1e-6))
    check(opt.success and opt.fun <= before, f"Fit failed {opt.message}")
    out = dict(lead_h=lead, stations=99, removed=17, train_full_n=len(full[0]), train_n=len(reduced[0]),
               fixed_lambda=LAMBDA, full_loss=base, archived_full_loss=record["objective"],
               full_grad_l2=np.linalg.norm(gb), archived_full_grad_l2=record["gradient_norm"],
               restricted_loss_before=before, restricted_loss_after=opt.fun,
               success=opt.success, iterations=opt.nit, evaluations=opt.nfev, grad_l2=np.linalg.norm(opt.jac),
               grad_inf=np.max(abs(opt.jac)), stop=opt.message)
    out.update(verify(opt.x, test))
    out.update({"before_" + key: v for key, v in verify(p, test).items() if "delta" in key})
    out.update({f"param_{j}": v for j, v in enumerate(opt.x)})
    print(lead, "completed", out, time.monotonic() - tic, flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description="Refit M2 on the 99-station sensitivity panel.")
    ap.add_argument("root", type=Path)
    ap.add_argument("zero_runs", type=Path)
    ap.add_argument("--out", type=Path, default=Path("refit.csv"))
    args = ap.parse_args()
    if args.out.exists():
        ap.error("Specify a new output filename")
    rows = [run(args.root, args.zero_runs, h) for h in (24, 48)]
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
