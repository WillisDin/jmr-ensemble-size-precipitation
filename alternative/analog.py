"""Historical forecast analogues for six-hour precipitation, in millimetres."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

COUNTRIES = ('austria', 'belgium', 'france', 'germany', 'netherlands')


def features(x, r, doy):
    t = 2 * np.pi / 365.25 * doy
    return np.column_stack((np.log1p(x.mean(1) / r), 0.5 * np.log1p(x.std(1, ddof=1) / r),
                            0.1 * np.sin(t), 0.1 * np.cos(t)))


def empirical_loss(x, y, u, adjusted=False):
    """CRPS of nonnegative excesses for an empirical forecast with equal masses."""
    m = x.shape[1]
    z = np.maximum(x - u[:, None], 0)
    absolute = np.abs(z - np.maximum(y - u, 0)[:, None]).mean(1)
    z.sort(axis=1)
    distance = (z * (2 * np.arange(m) - m + 1)).sum(1)
    loss = absolute - distance / (m * m)
    if adjusted:
        return loss, absolute - distance / (m * (m - 1)), distance / (m * (m - 1))
    return loss


class Analog:
    """Exact Euclidean analogues. The verification target enters only at scoring time."""
    def __init__(self, root, lead, workers=1):
        self.lead = lead
        self.workers = workers
        self.trees = []
        self.values = []
        self.priorities = []
        self.cache = {}
        self.thresholds = []
        e = Path(root) / 'package/inputs_local/evidence'
        k = (24, 48).index(lead)
        with np.load(e/'official_reforecast_coordinates.npz', allow_pickle=False) as f:
            assert f['step'][f['selected_step_indices']].tolist() == [24, 48]
            d = f['valid_time'][:, :, k].astype('datetime64[D]')
            mask = (d >= np.datetime64('1997-01-01')) & (d < np.datetime64('2017-01-01'))
        d = d[mask]
        assert len(d) == len(np.unique(d)) == 4074
        doy = (d - d.astype('datetime64[Y]').astype('datetime64[D]')).astype(int) + 1
        for c, name in enumerate(COUNTRIES):
            with np.load(e / (name + '_steps24_48.npz'), allow_pickle=False) as f:
                x = f['reforecast_tp_m'][..., k].transpose(1, 3, 0, 2)[mask].astype(float) * 1000.
                y = f['reforecast_obs_tp_m'][:, :, k, :][mask].astype(float) * 1000.
            y = np.maximum(0., y)
            u = np.array([np.quantile(z[np.isfinite(z)], .95, method='median_unbiased')
                          if np.isfinite(z).any() else np.nan for z in y.T])
            self.thresholds.append(u)
            i, j = np.where(np.isfinite(y) & np.isfinite(x).all(2) & (x.min(2) > -.1))
            r = np.maximum(1., u[j])
            x = np.maximum(x[i, j], 0.)
            assert x.shape == (len(r), 11) and np.isfinite(r).all()
            coords = features(x, r, doy[i])
            self.trees.append(cKDTree(coords, leafsize=32))
            self.values.append(y[i, j] / r)
            self.priorities.append(np.random.default_rng(20261229 + lead + c).permutation(len(r)))
        assert sum(map(len, self.values)) == {24:463537, 48:463536}[lead]

    def nearest(self, c, q, ks):
        tree = self.trees[c]
        k = max(ks)
        distance, indices = tree.query(q, k=k+1, workers=self.workers)
        # A tied cutoff can occur even on non-dry days. Sort all tied candidates
        # by an outcome-independent fixed priority, preserving nesting across k.
        edge = np.logical_or.reduce([distance[:, n-1] == distance[:, n] for n in ks])
        for i in np.flatnonzero(edge):
            key = (c, ks, q[i].tobytes())
            ans = self.cache.get(key)
            if ans is None:
                possible = np.asarray(tree.query_ball_point(q[i], distance[i, k-1] + 1e-13))
                d2 = ((tree.data[possible] - q[i])**2).sum(1)
                ans = possible[np.lexsort((self.priorities[c][possible], d2))[:k]]
                if len(self.cache) < 50000:
                    self.cache[key] = ans
            indices[i, :k] = ans
        return indices[:, :k]

    def score(self, x, y, u, doy, country, ks=(100,)):
        """Return per-case twCRPS, or a (len(ks), cases) array for multiple k."""
        x, y, u, doy, country = [np.asarray(a, float) for a in (x, y, u, doy, country)]
        assert x.ndim == 2 and x.shape[1] >= 2 and all(z.shape == (len(x),) for z in (y,u,doy,country))
        assert np.isfinite(x).all() and np.isfinite(y+u+doy).all() and np.isin(country, range(5)).all()
        assert (x >= 0).all() and (y >= 0).all() and (u >= 0).all() and ((doy>=1)&(doy<=366)).all()
        r = np.maximum(1., u)
        z = features(x, r, doy)
        out = np.empty((len(ks), len(x)))
        for c in range(5):
            idc = np.flatnonzero(country == c)
            for start in range(0, len(idc), 16000):
                ids = idc[start:start+16000]
                # Group identical dry forecasts by day. Other coordinates remain unrounded.
                a = ids[z[ids, 0] == 0]
                b = ids[z[ids, 0] != 0]
                _, first, inverse = np.unique(doy[a], return_index=True, return_inverse=True)
                candidates = self.nearest(c, z[np.r_[a[first], b]], tuple(ks))
                xhat = self.values[c][np.vstack((candidates[inverse], candidates[len(first):]))]
                rows = np.r_[a, b]
                xhat *= r[rows, None]
                for j, k in enumerate(ks):
                    out[j, rows] = empirical_loss(xhat[:, :k], y[rows], u[rows])
        assert np.isfinite(out).all() and (out >= -1.e-10).all()
        return out[0] if len(ks)==1 else out
