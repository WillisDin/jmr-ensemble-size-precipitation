"""Validate the published tables without the restricted forecast inputs."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd


def near(x, y):
    np.testing.assert_allclose(x, y, atol=1.e-12, rtol=0.)


def check(path):
    summary = pd.read_csv(path/'summary.csv')
    quarters = pd.read_csv(path/'quarter.csv')
    assert len(summary) == 84 and len(quarters) == 48
    assert np.isfinite(summary[['estimate', 'lo', 'hi']].values).all()
    assert (summary.lo <= summary.hi).all()
    refs = {24: (0.13609775844704464, 0.0013067758662583806, 0.0006756456816398634),
            48: (0.14356143992517093, 0.0015966688466423906, 0.0008775945299723625)}
    for h, (full, baseline, attribution) in refs.items():
        s = summary[summary.lead == h].pivot(index='rule', columns='metric', values='estimate')
        original = s.loc['original']
        near(original.total, baseline)
        near(original.spread, attribution)
        near(s.loss - s.total, full)
        near(s.rmse**2, s.mse)
        q = quarters[quarters.lead == h].set_index(['rule', 'quarter']).sort_index()
        ref = q.loc['original']
        assert list(ref.index) == list(pd.period_range('2017Q1', '2018Q4', freq='Q').astype(str))
        assert ref.n.sum() == 84111 and (ref.n > 0).all()
        assert (ref.offset == 0.).all() and (ref.n_train + ref.n == 84111).all()
        gaps = -ref.n * ref.bias
        offset = (gaps.sum()-gaps)/ref.n_train
        assert (offset > 0.).all()
        added = q.loc['add']
        bounded = q.loc['bounded']
        near(added.offset, offset)
        near(bounded.offset, offset)
        near(added.bias, ref.bias + offset)
        near(added.mse, ref.mse + 2*ref.bias*offset + offset**2)
        assert (bounded.bias <= added.bias).all() and (bounded.bias >= ref.bias).all()
        assert (bounded.limited.between(0., 1.)).all() and (bounded.limited > 0.).all()
        assert (ref.limited == 0.).all() and (added.limited == 0.).all()
        for rule in ('original', 'add', 'bounded'):
            t = q.loc[rule]
            row = s.loc[rule]
            near(t.n, ref.n)
            near(t.n_train, ref.n_train)
            near(t.loss - t.total, ref.loss - ref.total)
            near(t.loss - t['last'], ref.loss - ref['last'])
            fields = ['loss', 'total', 'spread', 'last', 'bias', 'mse', 'limited']
            near(row[fields], np.average(t[fields], axis=0, weights=ref.n))
            for key in ('total', 'spread', 'last'):
                reduction = original[key] - row[key]
                near(row[key+'_reduction'], reduction)
                near(row[key+'_fraction'], reduction/original[key])
            near(row.total_reduction, row.last_reduction)
    print('Verified both leads, quarterly offsets, predictor moments, score contrasts and ratios.')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('path', nargs='?', type=Path, default=Path(__file__).resolve().parent/'results')
    check(ap.parse_args().path)
