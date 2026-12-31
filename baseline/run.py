"""Rebuild the full-ensemble CSG rows of Table 1 from the six station inputs and two fits."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import gammaincc, gammaln


FILES = ("austria", "belgium", "france", "germany", "netherlands")
EPSILON = 1e-6
INITIAL = np.arange(np.datetime64("2017-01-01"), np.datetime64("2019-01-01"))
FIELDS = ("Lead (h)", "Forecast", "twCRPS (mm)", "CRPS (mm)", "Brier score")


def parameter_rows(lead, p):
    terms = [(1, f"alpha_{i}", name, "mean intercept", "identity")
             for i, name in enumerate(FILES, start=1)]
    terms.extend([(1, "beta_1", "all", "sin(t)", "identity"),
                  (1, "beta_2", "all", "cos(t)", "identity"),
                  (1, "beta_3", "all", "x in mean", "g"),
                  (1, "beta_4", "all", "z in mean", "-g"),
                  (2, "gamma_0", "all", "variance intercept", "identity"),
                  (2, "gamma_1", "all", "x in variance", "g"),
                  (2, "gamma_2", "all", "w in variance", "g"),
                  (3, "delta", "all", "shift d", "g + epsilon")])
    for i, (eq, symbol, group, term, transform) in enumerate(terms):
        raw = float(p[i])
        g = math.log1p(math.exp(raw))
        value = {"identity": raw, "g": g, "-g": -g, "g + epsilon": g+EPSILON}[transform]
        yield dict(lead_h=lead, equation=eq, json_index=i, symbol=symbol, source_file=group,
                   term=term, transform=transform, parameter=raw, effective_value=value)


def station_panel(src, lead, fit):
    """Recompute the type-8 thresholds from dates in the official coordinate array."""
    evidence = src/"evidence"
    step = lead//24-1
    with np.load(evidence/"official_reforecast_coordinates.npz") as ref:
        hours = ref["step"][ref["selected_step_indices"]]
        assert hours.tolist() == [24, 48] and hours[step] == lead
        assert ref["valid_time_dims"].tolist() == ["time", "year", "step"]
        dates = ref["valid_time"][:, :, step].astype("datetime64[D]")
        training = (dates >= np.datetime64("1997-01-01")) & (dates < np.datetime64("2017-01-01"))
        assert training.sum() == np.unique(dates[training]).size == 4074
        lags = ref["year"]
    x, y, countries, limits = [], [], [], []
    training_count = 0
    for k, name in enumerate(FILES):
        with np.load(evidence/f"{name}_steps24_48.npz") as f:
            np.testing.assert_array_equal(f["step_hours"], hours)
            np.testing.assert_array_equal(f["reforecast_lag_years"], lags)
            np.testing.assert_array_equal(f["forecast_time_ns"].astype("datetime64[ns]"), INITIAL)
            assert f["forecast_dims"].tolist() == ["station_id", "number", "time", "step"]
            assert f["forecast_obs_dims"].tolist() == ["time", "step", "station_id"]
            assert f["reforecast_obs_dims"].tolist() == ["time", "year", "step", "station_id"]
            history = np.maximum(f["reforecast_obs_tp_m"][:, :, step, :][training].astype(float)*1000., 0.)
            training_count += np.isfinite(history).sum()
            u = np.full(history.shape[1], np.nan)
            for j, series in enumerate(history.T):
                keep = np.isfinite(series)
                if keep.any():
                    u[j] = np.quantile(series[keep], .95, method="median_unbiased")
            assert np.isfinite(u).sum() == (4, 29, 8, 47, 28)[k]
            limits.extend(u)
            countries.extend([k]*len(u))
            forecasts = f["forecast_tp_m"]
            assert forecasts.dtype == np.float32
            x.append(forecasts[:, :, :, step].transpose(2, 0, 1).astype(float)*1000.)
            y.append(f["forecast_obs_tp_m"][:, step, :].astype(float)*1000.)
    assert training_count == {24: 463537, 48: 463536}[lead]
    limits = np.asarray(limits)
    np.testing.assert_allclose(limits, fit["q95_mm"], atol=1e-12, rtol=0, equal_nan=True)
    x, y = np.concatenate(x, axis=1), np.concatenate(y, axis=1)
    assert x.shape == (730, 122, 51) and y.shape == (730, 122)
    good = np.isfinite(x).all(axis=2) & (x.min(axis=2) > -.1)
    assert good.all()
    day, site = np.nonzero(good & np.isfinite(y) & np.isfinite(limits))
    assert len(day) == 84111 and np.unique(site).size == 116
    # Preserve the archived reduction order. All 51 members are contiguous.
    members = np.ascontiguousarray(np.maximum(x[day, site], 0.), dtype=np.float32)
    return day, np.asarray(countries)[site], members, np.maximum(y[day, site], 0.), limits[site]


def score_cases(p, phase, country, members, y, u):
    """Apply Eqs. (1)–(3) once and score both censoring thresholds in millimetres."""
    g = lambda v: np.logaddexp(0., v)
    r = np.maximum(1., u)
    x = np.log1p(members.mean(axis=1)/r)
    w = np.log1p(members.std(axis=1, ddof=1)/r)
    z = (members == 0).mean(axis=1)
    intercept = p[country]+p[5]*np.sin(phase)+p[6]*np.cos(phase)
    mu = g(intercept+g(p[7])*x-g(p[8])*z)+EPSILON
    v = g(p[9]+g(p[10])*x+g(p[11])*w)+EPSILON
    d = g(p[12])+EPSILON
    k, theta = mu**2/v, r*v/mu
    mean = k*theta
    ratio = np.exp(gammaln(k+.5)-gammaln(k+1))/np.sqrt(np.pi)

    def crps(edge, excess):
        # Q is the gamma survival function. A and B integrate Q and Q squared
        # from the censoring edge to infinity. Only positive excesses need A.
        a = edge/theta
        q = gammaincc(k, a)
        q1 = gammaincc(k+1, a)
        b = mean*(q1*q1-ratio*gammaincc(2*k+1, 2*a))-edge*q*q
        ix = excess > 0
        start = mean[ix]*q1[ix]-edge[ix]*q[ix]
        end = edge[ix]+excess[ix]
        t = end/theta[ix]
        stop = mean[ix]*gammaincc(k[ix]+1, t)-end*gammaincc(k[ix], t)
        b[ix] += excess[ix]-2*(start-stop)
        return b, q

    tail, prob = crps(r*d+u, np.maximum(y-u, 0.))
    full, _ = crps(r*d, y)
    brier = (prob-(y > u))**2
    losses = np.column_stack((tail, full, brier))
    assert np.isfinite(losses).all() and losses.min() >= -1e-10 and brier.max() <= 1.
    return losses


def calculate(src, lead, tables):
    info = json.loads((src/f"inputs/outputs/models/step{lead}_m2_summary.json").read_text())
    assert info["step_hour"] == lead and info["years"] == list(range(1997, 2017))
    fit = info["final_fit"]
    assert fit["success"] and not fit["topo"] and fit["lambda_l2"] == .1
    p = np.asarray(fit["params"])
    assert p.shape == (13,) and np.isfinite(p).all()
    tables["parameters"].extend(parameter_rows(lead, p))
    day, country, members, y, u = station_panel(src, lead, info)
    valid = INITIAL+np.timedelta64(lead, "h")
    year_start = valid.astype("datetime64[Y]").astype("datetime64[D]")
    doy = (valid.astype("datetime64[D]")-year_start).astype(int)+1
    losses = score_cases(p, 2*np.pi*doy[day]/365.25, country, members, y, u)
    n = np.bincount(day, minlength=730)
    assert n.min() > 0 and n.max() <= 116
    totals = np.column_stack([np.bincount(day, weights=a) for a in losses.T])
    for i, (tw, cr, bs) in enumerate(totals):
        tables["daily"].append(dict(lead_h=lead, initialization_utc=str(INITIAL[i]),
                                    valid_utc=str(valid[i].astype("datetime64[D]")), n=int(n[i]),
                                    twcrps_sum_mm=float(tw), crps_sum_mm=float(cr), brier_sum=float(bs)))
    means = [math.fsum(a)/len(day) for a in totals.T]
    tables["scores"].append(dict(lead_h=lead, n=len(day), twcrps_mm=means[0], crps_mm=means[1], brier=means[2]))
    row = [str(lead), "CSG", *(f"{v:.6f}" for v in means)]
    tables["table1"].append(dict(zip(FIELDS, row)))
    print(", ".join(row))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Restored research archive")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory.")
    src = args.root/"package/inputs_local"
    if not (src/"evidence/official_reforecast_coordinates.npz").is_file():
        parser.error("Restore the six EUPPBench inputs as described in data_access/README.md.")
    tables = {name: [] for name in ("parameters", "daily", "scores", "table1")}
    for lead in (24, 48):
        calculate(src, lead, tables)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        with (args.output/f"{name}.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
