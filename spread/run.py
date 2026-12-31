"""Retrospective leave-one-quarter-out location correction for the log spread predictor."""
from pathlib import Path
import argparse
import json
import os
import sys

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
             'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.special import gammaln

RULES = ('original', 'add', 'bounded')
NDAYS = 730
METRICS = ('loss', 'total', 'spread', 'last', 'bias', 'mse', 'limited')


def compute(root, h, dates, weights):
    from m2_replay import load_cases, csg_crps, softplus

    data = root/'package/inputs_local'
    raw, y, u, doy, c, day = load_cases(data, h, with_index=True)
    par = np.asarray(json.loads((data/f'inputs/outputs/models/step{h}_m2_summary.json')
                                .read_text())['final_fit']['params'])
    draws = np.asarray(json.loads((data/f'results/step{h}_original_unrestricted_subsets.json')
                                  .read_text()))
    assert draws.shape == (100, 11) and draws.min() == 0 and draws.max() == 50
    assert all(np.unique(ids).size == 11 for ids in draws)
    n = np.bincount(day, minlength=NDAYS)
    assert len(n) == NDAYS and n.min() > 0 and n.sum() == 84111
    quarter = dates.to_period('Q')
    r = np.maximum(1., u)
    phi = 2 * np.pi * doy / 365.25
    intercept = par[c] + par[5]*np.sin(phi) + par[6]*np.cos(phi)
    b1, b2, g1, g2 = softplus(par[[7, 8, 10, 11]])
    d = (softplus(par[12]) + 1e-6)*r + u
    excess = np.maximum(0., y-u)

    def scores(x, z, w):
        mu = softplus(intercept + b1*x - b2*z) + 1e-6
        var = softplus(par[9] + g1*x + g2*w) + 1e-6
        k = mu**2 / var
        theta = var*r / mu
        ratio = np.exp(gammaln(k+0.5)-gammaln(k+1))/np.sqrt(np.pi)
        return csg_crps(excess, d, k, theta, ratio)[0]

    def inputs(a):
        return np.log1p(a.mean(1)/r), (a == 0).mean(1), np.log1p(a.std(1, ddof=1)/r)

    xf, zf, wf = inputs(raw)
    full = scores(xf, zf, wf)
    # Learn one constant from all paired forecast cases in the other seven quarters.
    # No verifying amount or score enters the fit.
    gap = wf - sum(inputs(raw[:, ids])[2] for ids in draws)/len(draws)
    delta = np.full(len(y), np.nan)
    for q in quarter.unique():
        test = quarter[day] == q
        delta[test] = gap[~test].mean()
    assert np.isfinite(delta).all() and delta.min() > 0
    print(f'+{h} h. Additive offsets {delta.min():.7g} to {delta.max():.7g}', flush=True)

    # The four possible combinations of x and z are 51/51, 11/51, 51/11, 11/11.
    # Spread enters first and last in two orders each, and second in the other two.
    daily = np.zeros((len(RULES), NDAYS, len(METRICS)))
    raw_draws = []
    for i, ids in enumerate(draws):
        a = raw[:, ids]
        x, z, w = inputs(a)
        pairs = ((xf, zf), (x, zf), (xf, z), (x, z))
        fixed = np.stack([full] + [scores(m, p, wf) for m, p in pairs[1:]])
        candidate = np.maximum(0., w + delta)
        cap = np.log1p(np.sqrt(a.shape[1]) * a.mean(1)/r)
        assert np.max(w - cap) < 1.e-12
        bounded = np.minimum(candidate, cap)
        for j, wc in enumerate((w, candidate, bounded)):
            losses = np.stack([scores(m, p, wc) for m, p in pairs])
            loss = losses[3]
            total = loss - full
            marginal = losses - fixed
            spread = np.average(marginal, axis=0, weights=[2, 1, 1, 2])
            if j == 0:
                raw_draws.append([loss.mean(), total.mean(), spread.mean()])
            err = wc - wf
            values = (loss, total, spread, marginal[3], err, err**2,
                      (wc < candidate) if j == 2 else np.zeros_like(w))
            for k, v in enumerate(values):
                daily[j, :, k] += np.bincount(day, weights=v)/len(draws)
        if (i+1) % 25 == 0:
            print(f'+{h} h. {i+1} draws evaluated', flush=True)

    ref = pd.read_csv(root/'mechanism/by_draw.csv').query('h == @h').sort_values('k')
    size = pd.read_csv(root/'mechanism/trajectory.csv').query('lead == @h and n == 11').sort_values('draw')
    np.testing.assert_allclose(raw_draws, np.column_stack([size.csg, ref['all'], ref.sd]),
                               rtol=0., atol=1.e-12)
    summary, quarters = [], []
    counts = weights @ n
    # Row zero contains the observed sample. Other rows use identical block weights
    # for each lead, draw, rule, station and predictor combination.
    def sample(daily_totals):
        return np.vstack([daily_totals.sum(0)/n.sum(), (weights @ daily_totals)/counts[:, None]])

    for j, rule in enumerate(RULES):
        fields = dict(zip(METRICS, sample(daily[j]).T))
        if j == 0:
            base = fields.copy()
        for name in ('total', 'spread', 'last'):
            assert np.all(base[name] > 0)
            diff = base[name] - fields[name]
            fields[name + '_reduction'] = diff
            fields[name + '_fraction'] = diff / base[name]
        fields['rmse'] = np.sqrt(fields['mse'])
        for name, vector in fields.items():
            lo, hi = np.quantile(vector[1:], [0.025, 0.975])
            summary.append(dict(lead=h, rule=rule, metric=name, estimate=vector[0], lo=lo, hi=hi))
        for q in quarter.unique():
            sel = quarter == q
            nt = n[sel].sum()
            quarters.append(dict(lead=h, rule=rule, quarter=str(q), n=nt, n_train=n.sum()-nt,
                                 offset=delta[sel[day]][0] if j else 0.,
                                 **dict(zip(METRICS, daily[j, sel].sum(0)/nt))))
    return summary, quarters


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path, help='Restored archive directory')
    ap.add_argument('output', type=Path, help='New directory for CSV tables')
    args = ap.parse_args()
    root = args.root.resolve()
    if args.output.exists():
        raise FileExistsError(args.output)
    sys.path[:0] = [str(root/'package'), str(root/'rank')]
    from rank_weather import weather_weights
    dates = pd.date_range('2017-01-01', periods=NDAYS)
    weights = weather_weights(dates)
    assert weights.shape == (5000, NDAYS)
    summary, quarters = [], []
    for h in (24, 48):
        s, q = compute(root, h, dates, weights)
        summary.extend(s)
        quarters.extend(q)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (('summary', summary), ('quarter', quarters)):
        pd.DataFrame(rows).to_csv(args.output/f'{name}.csv', index=False, mode='x', float_format='%.16g')


if __name__ == '__main__':
    main()
