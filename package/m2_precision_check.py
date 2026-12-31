#!/usr/bin/env python3
"""Optional precision check for m2_replay.py. Keep both scripts together.

Example: python3 m2_precision_check.py PROJECT_ROOT --out m2_precision_check.csv

Verify the archived input precision, reproduce the original order of the
member reductions, and compare against the independent double-precision
calculation in m2_replay.py. No source files from the original project are run.
Only the mean and sample spread of the member array are computed in float32
for the precision-matched calculation. Gamma functions use double precision.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from m2_replay import COUNTRIES, SCORES, check, evaluate, load_cases, read_table


def audit(root, lead):
    results = root / "results"
    for name in COUNTRIES:
        with np.load(root / "evidence" / f"{name}_steps24_48.npz", allow_pickle=False) as f:
            check(f["forecast_tp_m"].dtype == np.float32, "Unexpected forecast precision")
    fit = json.loads((root / "inputs" / "outputs" / "models" /
                      f"step{lead}_m2_summary.json").read_text(encoding="utf-8"))
    p = np.array(fit["final_fit"]["params"], dtype=float)
    x, y, u, doy, country = load_cases(root, lead)
    scale = np.maximum(u, 1)
    phase = 2 * np.pi * doy / 365.25
    intercept = p[country] + p[5] * np.sin(phase) + p[6] * np.cos(phase)
    subsets = json.loads((results / f"step{lead}_control10_subsets.json").read_text(encoding="utf-8"))
    full, = [r for r in read_table(results / "model_scores.csv")
             if r["model"] == "M2" and int(r["lead"]) == lead]
    archive = sorted([r for r in read_table(results / "member_subset_scores.csv")
                      if r["design"] == "control10" and int(r["lead"]) == lead],
                     key=lambda r: int(r["replicate"]))
    check(len(subsets) == 100 and [int(r["replicate"]) for r in archive] == list(range(100)),
          "Unexpected archived draws")
    for i, indices in enumerate([list(range(51))] + subsets, start=-1):
        m = 51 if i == -1 else 11
        check(len(indices) == len(set(indices)) == m and min(indices) == 0 and max(indices) < 51,
              "Invalid control-member design")
        reference = full if i == -1 else {"twcrps_mm": archive[i]["m2"]}
        # Original full-ensemble reduction has member as the contiguous dimension.
        # Integer-array indexing of the selected members makes cases contiguous.
        original_order = "C" if i == -1 else "F"
        z = np.asarray(x[:, indices], dtype=np.float32, order=original_order)
        matched = evaluate(z, y, u, scale, intercept, p)
        higher = evaluate(x[:, indices], y, u, scale, intercept, p)
        for key, v32, v64 in zip(SCORES, matched, higher):
            if key not in reference:
                continue
            ref = float(reference[key])
            err = abs(v32 - ref)
            check(err < 1e-9, f"Error for {lead} h draw {i}, {key}, {err}")
            yield dict(lead_h=lead, design="full51" if i == -1 else "control10",
                       replicate="" if i == -1 else i, score=key, archive=reference[key],
                       matched_float32=f"{v32:.17g}", replay_float64=f"{v64:.17g}",
                       abs_error_matched=f"{err:.9g}", abs_error_float64=f"{abs(v64-ref):.9g}")


def main():
    parser = argparse.ArgumentParser(description="Check input precision of M2 member summaries.")
    parser.add_argument("root", type=Path, help="Project directory with evidence/, inputs/ and results/")
    parser.add_argument("--out", type=Path, default=Path("m2_precision_check.csv"), help="New CSV path")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output exists. Select a fresh filename.")
    rows = [r for lead in (24, 48) for r in audit(args.root, lead)]
    with args.out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for score in SCORES:
        selected = [r for r in rows if r["score"] == score]
        print(score, len(selected), "maximum absolute errors for matched and double precision",
              max(float(r["abs_error_matched"]) for r in selected),
              max(float(r["abs_error_float64"]) for r in selected))


if __name__ == "__main__":
    main()
