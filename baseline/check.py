"""Rebuild the CSG rows of Table 1 from daily sums using only the standard library."""
import argparse
import csv
from datetime import date, timedelta
import json
import math
from pathlib import Path


SYMBOLS = ("alpha_1", "alpha_2", "alpha_3", "alpha_4", "alpha_5", "beta_1", "beta_2",
           "beta_3", "beta_4", "gamma_0", "gamma_1", "gamma_2", "delta")
COUNTRIES = ("austria", "belgium", "france", "germany", "netherlands")
TERMS = ("mean intercept",)*5+("sin(t)", "cos(t)", "x in mean", "z in mean",
                             "variance intercept", "x in variance", "w in variance", "shift d")
KEYS = ("twcrps_mm", "crps_mm", "brier")
SUMS = ("twcrps_sum_mm", "crps_sum_mm", "brier_sum")
HEADERS = ("Lead (h)", "Forecast", "twCRPS (mm)", "CRPS (mm)", "Brier score")


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def require(ok, explanation):
    if not ok:
        raise ValueError(explanation)


def parameter_check(src, lead, parameters):
    with (src/f"inputs/outputs/models/step{lead}_m2_summary.json").open("r", encoding="utf-8") as f:
        fit = json.load(f)
    p = fit["final_fit"]["params"]
    require(fit["step_hour"] == lead and len(parameters) == len(p) == 13, "Unexpected coefficient count")
    for i, (record, raw) in enumerate(zip(parameters, p)):
        require(raw == float(record["parameter"]) and math.isfinite(raw), f"Value mismatch at {lead} h, {i}")
        symbol = SYMBOLS[i]
        file = COUNTRIES[i] if i < 5 else "all"
        equation = 1 if i < 9 else 2 if i < 12 else 3
        link = {7: "g", 8: "-g", 10: "g", 11: "g", 12: "g + epsilon"}.get(i, "identity")
        metadata = (str(lead), str(equation), str(i), symbol, file, TERMS[i], link)
        fields = ("lead_h", "equation", "json_index", "symbol", "source_file", "term", "transform")
        require(tuple(record[k] for k in fields) == metadata, f"Label mismatch at {lead} h, {symbol}")
        value = math.log(1+math.exp(raw)) if i in (7, 8, 10, 11, 12) else raw
        if i == 8:
            value = -value
        if i == 12:
            value += 1e-6
        require(abs(value-float(record["effective_value"])) < 1e-13, f"Transform mismatch for {symbol}")


def reconstruct(day_rows, lead):
    require(len(day_rows) == 730, f"Expected 730 dates at {lead} h")
    for i, row in enumerate(day_rows):
        init = date(2017, 1, 1)+timedelta(days=i)
        valid = init+timedelta(days=lead//24)
        require(int(row["lead_h"]) == lead and row["initialization_utc"] == init.isoformat()
                and row["valid_utc"] == valid.isoformat(), f"Date mismatch at {lead} h, {init}")
        n = int(row["n"])
        tw, cr, bs = (float(row[k]) for k in SUMS)
        require(0 < n <= 116 and 0 <= tw <= cr+1e-10 and math.isfinite(cr) and 0 <= bs <= n,
                f"Invalid daily totals at {lead} h, {init}")
    total_n = sum(int(row["n"]) for row in day_rows)
    require(total_n == 84111, f"Unexpected sample size at {lead} h")
    return [math.fsum(float(row[k]) for row in day_rows)/total_n for k in SUMS]


def verify(root=Path("."), here=Path(__file__).resolve().parent, results=None):
    """Compare calculated rows with the stored outputs and available archive references."""
    if isinstance(root, str):
        root = Path(root)
    folder = Path(results) if results is not None else Path(here)/"results"
    src = root/"package/inputs_local"
    coefficients = rows(folder/"parameters.csv")
    daily = rows(folder/"daily.csv")
    require(len(coefficients) == 26 and len(daily) == 1460, "Wrong number of rows")
    reconstructed = []
    estimates = {}
    for position, h in enumerate((24, 48)):
        parameter_check(src, h, coefficients[position*13:(position+1)*13])
        chunk = daily[position*730:(position+1)*730]
        values = reconstruct(chunk, h)
        estimates[h] = values
        fields = [str(h), "CSG", *(f"{v:.6f}" for v in values)]
        reconstructed.append(dict(zip(HEADERS, fields)))
        # Older versions of the archive also contain an independent daily tail series.
        reference = src/f"results/step{h}_member_daily_components.csv"
        if reference.is_file():
            stored = sorted((r for r in rows(reference) if r["design"] == "original_unrestricted"),
                            key=lambda r: r["date"])
            require(len(stored) == 730, f"Wrong daily reference count at {h} h")
            for row, old in zip(chunk, stored):
                require(row["valid_utc"] == old["date"] and row["n"] == old["valid_n"],
                        f"Archived date or count mismatch at {h} h")
                diff = abs(float(row["twcrps_sum_mm"])-float(old["m2_full"]))/int(row["n"])
                require(diff < 1e-9, f"Archived daily mean mismatch on {old['date']}")
    # These checks follow reconstruction. No archived score enters the calculation.
    supplied = rows(folder/"scores.csv")
    require(len(supplied) == 2, "Wrong number of aggregate results")
    for h, row in zip((24, 48), supplied):
        require(int(row["lead_h"]) == h and int(row["n"]) == 84111, "Wrong aggregate label")
        require(all(abs(float(row[k])-v) < 1e-13 for k, v in zip(KEYS, estimates[h])),
                f"Stored aggregate mismatch at {h} h")
    require(rows(folder/"table1.csv") == reconstructed, "Formatted output mismatch")
    model_scores = src/"results/model_scores.csv"
    if model_scores.is_file():
        old = [r for r in rows(model_scores) if r["model"] == "M2"]
        require(sorted(int(r["lead"]) for r in old) == [24, 48], "Incorrect archived M2 rows")
        errors = [abs(float(r[k])-v) for r in old for k, v in zip(KEYS, estimates[int(r["lead"])])]
        require(all(d < 1e-9 for d in errors), "Archived M2 score mismatch")
        print(f"Maximum absolute difference from archived scores = {max(errors):.3g}")
    article = root/"article_tables/Table_1.csv"
    if article.is_file():
        original = [r for r in rows(article) if r["Forecast"] == "CSG"]
        require(original == reconstructed, "Table 1 CSG row mismatch")
    print("Verified 26 coefficients and 730 daily sums per lead.")
    print(", ".join(HEADERS))
    for record in reconstructed:
        print(", ".join(record[k] for k in HEADERS))
    return reconstructed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("."), help="Archive root")
    parser.add_argument("--results", type=Path, help="Optional fresh output directory")
    args = parser.parse_args()
    verify(args.root, results=args.results)
