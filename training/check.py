"""Verify the three training comparisons with CSV tables only. No fitting or station files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def close(a, b, tol=1e-10):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float),
                               atol=tol, rtol=0, equal_nan=False)


def triplet(row, key):
    return row[[key, key+"_lo", key+"_hi"]].to_numpy(dtype=float)


def check_interval(row, key, values):
    close(triplet(row, key), np.r_[values[0], np.percentile(values[1:], [2.5, 97.5])])


def resampled_dates(dates):
    """Generate index arrays independently of the replay's day-count weights."""
    rng = np.random.default_rng(20261027)
    chunks = []
    for indices in np.split(np.arange(730), np.flatnonzero(np.diff(dates.quarter))+1):
        n = len(indices)
        start = rng.integers(n, size=(5000, -(-n//7)))
        idx = (np.repeat(start, 7, axis=1)[:, :n]+np.arange(n) % 7) % n
        chunks.append(indices[idx])
    assert len(chunks) == 8
    return np.concatenate(chunks, axis=1)


def verify(root=Path("."), here=Path(__file__).resolve().parent, results=None):
    """Read summary tables in the extracted archive and optionally a new replay folder."""
    if isinstance(root, str):
        root = Path(root)
    folder = Path(results) if results is not None else Path(here)/"results"
    def read(name):
        with (root/name).open("rb") as f:
            return pd.read_csv(f)
    def supplied(name, n):
        frame = pd.read_csv(folder/(name+".csv"))
        assert len(frame) == n and set(frame.lead) == {24, 48} and not frame.isna().any().any()
        return frame
    summary = supplied("summary", 6)
    pairs = supplied("contrasts", 6)
    daily = supplied("daily", 1460)
    groups = supplied("sensitivity", 68)
    cells = supplied("cells", 130)
    hist = read("extra/ratios.csv")
    old = read("mechanism/size.csv")
    held = read("matched/results/summary.csv")
    quarters = read("matched/results/quarter.csv")
    grids = read("mechanism/spatial.csv")
    countries = read("package/tables/event_country.csv")
    sites = read("models/thresholds.csv")
    dates = pd.date_range("2017-01-01", periods=730)
    periods = dates.to_period("Q").astype(str).to_numpy()
    ids = resampled_dates(dates)
    for h in (24, 48):
        s = summary[summary.lead == h].set_index("training")
        assert s.index.is_unique and set(s.index) == {"frozen", "matched", "fixed51"} and s.n.eq(84111).all()
        d = daily[daily.lead == h]
        np.testing.assert_array_equal(d.init, dates.strftime("%Y-%m-%d"))
        raw = read(f"package/inputs_local/results/step{h}_member_daily_components.csv")
        raw = raw[raw.design == "original_unrestricted"].sort_values("date")
        np.testing.assert_array_equal(raw.date, (dates+pd.Timedelta(hours=h)).strftime("%Y-%m-%d"))
        np.testing.assert_array_equal(d.n, raw.valid_n)
        assert d.n.sum() == 84111
        counts = d.n.to_numpy()
        for key, source in (("frozen51", "m2_full"), ("frozen11", "m2_reduced"),
                            ("raw51", "raw_empirical_full"), ("raw11", "raw_empirical_reduced")):
            close(d[key].to_numpy()/counts, raw[source].to_numpy()/counts, 1e-7)
        close(d.expected_emp.to_numpy()/counts,
              (raw.raw_empirical_full-raw.raw_adjusted_full).to_numpy()*(51/11-1)/counts)
        def sample(col):
            v = d[col].to_numpy()
            return np.r_[v.sum(), v[ids].sum(1)]
        weights = sample("n")
        means = {key: sample(key)/weights for key in d.columns if key not in ("init", "lead", "n")}
        r, t, e = [means[k] for k in ("raw51", "raw11", "expected_emp")]
        assert min(r.min(), t.min(), e.min()) > 0
        estimates = {}
        plans = (("frozen", "frozen51", "frozen11"), ("matched", "fit51_full", "fit11_reduced"),
                 ("fixed51", "fit51_full", "fit51_reduced"))
        for name, full, reduced in plans:
            a, b = means[full], means[reduced]
            values = dict(L51_mm=a, L11_mm=b, dL_mm=b-a, expected_emp_mm=e, ratio=(b-a)/e,
                          raw51_mm=r, raw11_mm=t, D51_mm=a-r, D11_mm=b-t, D11_fixed_mm=b-r,
                          skill51_pct=100*(r-a)/r, skill11_pct=100*(t-b)/t,
                          skill11_fixed_pct=100*(r-b)/r,
                          change_pp=100*(a/r-b/t), change_fixed_pp=100*(a-b)/r)
            for key, value in values.items():
                check_interval(s.loc[name], key, value)
            estimates[name] = values
        pair = pairs[pairs.lead == h]
        assert len(pair) == 3 and set(zip(pair["first"], pair["second"])) == {
            ("matched", "frozen"), ("fixed51", "frozen"), ("fixed51", "matched")}
        for _, row in pair.iterrows():
            x, y = estimates[row["first"]], estimates[row["second"]]
            for key, label in (("dL_mm", "dL_difference_mm"), ("ratio", "ratio_difference_pp"),
                               ("change_pp", "change_difference_pp"),
                               ("change_fixed_pp", "change_fixed_difference_pp")):
                check_interval(row, label, (x[key]-y[key])*(100 if key == "ratio" else 1))

        # The historical and held-out benchmarks are independently archived.
        base = hist[(hist.archive == "EUPP1718") & (hist.lead == h) & (hist.m == 11)].iloc[0]
        close(triplet(s.loc["frozen"], "ratio"), base[["ratio", "lo", "hi"]])
        close(s.loc["frozen", ["dL_mm", "expected_emp_mm"]], base[["csg_change", "expected_emp_change"]])
        size = old[(old.lead == h) & (old.n == 11)].set_index("metric")
        for key, prefix in (("csg", "L"), ("emp", "raw")):
            close(s.loc["frozen", [prefix+"51_mm", prefix+"11_mm"]], size.loc[key, ["full", "mean"]])
        op = held[(held.lead == h) & (held.seed == 0)].set_index("metric")
        for name, key, metric in (("fixed51", "L51_mm", "L51_51"), ("fixed51", "L11_mm", "L51_11"),
                                  ("matched", "L11_mm", "L11_11"), ("matched", "dL_mm", "matched"),
                                  ("fixed51", "dL_mm", "fixed51")):
            close(triplet(s.loc[name], key), op.loc[metric, ["mean_mm", "lo_mm", "hi_mm"]])

        qref = quarters[quarters.lead == h].set_index("quarter")
        cref = countries[(countries.lead == h) & (countries.scope == "all")].set_index("country")
        stations = sites[(sites.lead == h) & (sites.rule == "original") & sites.used].groupby("country").size()
        gridref = grids[(grids.lead == h) & (grids.metric == "CSG") & (grids.km == 200)]
        selected = groups[groups.lead == h]
        assert len(selected) == 34 and set(selected.training) == {"frozen", "matched"}
        for name, full, reduced in plans[:2]:
            block = selected[selected.training == name]
            close(block.dL_mm, block.L11_mm-block.L51_mm)
            close(block.ratio, block.dL_mm/block.expected_emp_mm)
            cols = ["L51_mm", "L11_mm", "expected_emp_mm"]
            for kind, expected in (("country", set(cref.index)), ("quarter", set(qref.index))):
                sub = block[block.group == kind].set_index("level")
                assert sub.index.is_unique and set(sub.index) == expected and sub.n.sum() == 84111 and sub.cells.eq(0).all()
                close(np.average(sub[cols], weights=sub.n, axis=0), s.loc[name, cols])
                for label, row in sub.iterrows():
                    if kind == "country":
                        assert row.n == cref.loc[label, "n"] and row.stations == stations[label]
                    else:
                        part = d[periods == label]
                        assert row.n == qref.loc[label, "n"] == part.n.sum()
                        close(row[cols], part[[full, reduced, "expected_emp"]].sum()/row.n)
                        if name == "matched":
                            close(row.dL_mm, qref.loc[label, "matched"])
            grid = block[block.group == "grid"].set_index("level")
            assert grid.index.is_unique and len(grid) == len(gridref) == 4
            for row in gridref.itertuples():
                label = f"x{int(row.shift_x*200)}_y{int(row.shift_y*200)}"
                panel = cells[(cells.lead == h) & (cells.level == label)]
                assert not panel.duplicated(["ix", "iy"]).any()
                assert len(panel) == row.cells == grid.loc[label, "cells"]
                assert panel.stations.max() == row.max_cell
                assert panel.stations.sum() == grid.loc[label, "stations"] == 116
                assert panel.n.sum() == grid.loc[label, "n"] == 84111
                terms = panel[[full, reduced, "expected_emp"]]
                close(terms.mean(), grid.loc[label, cols])
                close(np.average(terms, weights=panel.n, axis=0), s.loc[name, cols])
    print("Verified all training intervals, paired differences, quarterly and national summaries, and equal-cell means.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."), help="Archive root")
    parser.add_argument("--results", type=Path, help="Optional directory from a fresh run")
    args = parser.parse_args()
    verify(args.root, results=args.results)
