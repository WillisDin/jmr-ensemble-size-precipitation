"""Independent verification of paired, high-minus-remainder CSG contrasts.

Run from the unpacked numerical archive by invoking python weather7/check.py .
Pass --out file.csv to save the recomputed results in a separate, new file.
"""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def weights(initializations):
    # Count the circular blocks that cover each day, truncating the final block.
    rng = np.random.default_rng(20261027)
    wq = []
    for _, calendar in initializations.groupby(initializations.dt.to_period('Q')):
        n = len(calendar)
        complete, remainder = divmod(n, 7)
        start = rng.integers(n, size=(5000, complete + int(remainder > 0)))
        w = np.zeros((5000, n), dtype=np.int16)
        row = np.arange(5000)[:, None]
        for i in range(7):
            np.add.at(w, (row, (start[:, :complete + int(i < remainder)] + i) % n), 1)
        assert (w.sum(axis=1) == n).all()
        wq.append(w)
    return np.vstack([np.ones(len(initializations)), np.hstack(wq)])


def compute(root):
    flags = pd.read_csv(root / 'regimes/results/daily_flags.csv')
    previous = pd.read_csv(root / 'regimes/results/groups.csv')
    output = []
    for lead in [24, 48]:
        file = root / 'package/inputs_local/results' / f'step{lead}_member_daily_components.csv'
        df = pd.read_csv(file).query("design == 'original_unrestricted'")
        df = df.merge(flags.query('lead == @lead'), left_on='date', right_on='valid_utc',
                      validate='one_to_one').sort_values('date')
        start = pd.to_datetime(df.date) - pd.Timedelta(hours=lead)
        assert len(df) == 730 and (start == pd.date_range('2017-01-01', '2018-12-31')).all()
        assert (df.valid_n == df.valid_cases).all() and df.valid_n.sum() == 84111
        w = weights(start)
        daily = df[['m2_full', 'm2_reduced']].to_numpy()
        total = w @ daily
        for cut in (3, 5, 7):
            active = df.all_votes.to_numpy() >= 51 * cut
            high = w[:, active] @ daily[active]
            low = total - high
            change = lambda z: 100 * (z[:, 1] / z[:, 0] - 1)
            a, b = change(high), change(low)
            row = dict(lead=lead, cut=cut)
            ref = previous.query('lead == @lead and cut == @cut').iloc[0]
            for key, val in [('high_loss_fraction', a), ('low_loss_fraction', b),
                             ('fraction_contrast', a - b)]:
                estimates = np.r_[val[0], np.percentile(val[1:], [2.5, 97.5])]
                for suffix, est in zip(('', '_lo', '_hi'), estimates):
                    row[key + ('_pp' if key == 'fraction_contrast' else '_pct') + suffix] = est
                    assert abs(est - ref[key + suffix] * 100) < 0.0002
            output.append(row)
    return pd.DataFrame(output)


def verify(root=Path('.')):
    values = compute(Path(root))
    print(values.to_string(index=False))
    return values


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, default=Path('.'), nargs='?')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    results = verify(args.root)
    if args.out:
        results.to_csv(args.out, index=False, mode='x', float_format='%.9g')
