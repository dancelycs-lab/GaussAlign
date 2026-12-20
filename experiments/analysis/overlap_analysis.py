"""Reproduce Table X from the archived ScanNet-GSReg pair records."""
import argparse
from collections import Counter
import csv
import math
import statistics
import sys
from pathlib import Path


def load(root, file, column, value):
    with (root / file).open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r[column] == value]
    indexed = {r["pair"]: r for r in rows}
    if len(indexed) != 82 or len(rows) != len(indexed):
        raise ValueError(f"Expected 82 unique {value} pairs in {file}")
    return indexed


def successes(rows):
    result = set()
    for pair, row in rows.items():
        errors = [float(row[k]) for k in ("official_rre_deg", "official_rte", "official_rse")]
        if not all(math.isfinite(x) and x >= 0 for x in errors):
            raise ValueError(f"Invalid errors for {pair}")
        ok = all(x < t for x, t in zip(errors, (15, 0.30, 0.20)))
        if int(row["source_threshold_success"]) != ok:
            raise ValueError(f"Inconsistent success flag for {pair}")
        if ok:
            result.add(pair)
    return result


def analyze(root, branches=False):
    meta = load(root, "scannet.csv", "variant", "full")
    full = load(root, "components.csv", "method", "full")
    center = load(root, "components.csv", "method", "center_only")
    coarse = load(root, "gaussreg_sampled.csv", "method", "gaussreg_sampled")
    for rows in (full, center, coarse):
        if rows.keys() != meta.keys() or any(rows[i]["seed"] != meta[i]["seed"] for i in meta):
            raise ValueError("Pair IDs and sample seeds must match across methods")
    a, b, c = map(successes, (full, center, coarse))
    outside, final_outside = set(), set()
    for i, r in meta.items():
        if (not 0 <= float(r["overlap"]) <= 1 or int(r["success"]) != (i in a)
                or full[i]["branch"] != r["branch"]):
            raise ValueError(f"Inconsistent metadata for {i}")
        if int(r["source_n"]) != 4500 or int(r["target_n"]) != 4500:
            raise ValueError(f"Unexpected sample size for {i}")
        s0 = float(r["s0"])
        bias = abs(math.log(float(r["gt_scale"]) / s0))
        if not math.isclose(bias, float(r["abs_log_bias"]), abs_tol=1e-6):
            raise ValueError(f"Inconsistent extent bias for {i}")
        if bias > 0.32:
            outside.add(i)
        if abs(math.log(float(full[i]["estimated_scale"]) / s0)) > 0.32:
            final_outside.add(i)
    if branches:
        order = ("local_icp", "single_gaussian", "k16_geometry", "k24_gaussian_2k", "k24_gaussian_5k")
        selected = Counter(r["branch"] for r in meta.values())
        successful = Counter(meta[i]["branch"] for i in a)
        if set(selected) - set(order):
            raise ValueError("Unknown branch name")
        for branch in order:
            yield dict(branch=branch, selected=selected[branch], successful=successful[branch])
        return

    low = {i for i in meta if float(meta[i]["overlap"]) < 0.30}
    high = {i for i in meta if float(meta[i]["overlap"]) >= 0.50}
    pairs = set(meta)
    for label, group in [("<0.30", low), ("[0.30,0.50)", pairs - low - high),
                         (">=0.50", high), ("all", pairs)]:
        def rre(rows):
            return round(statistics.median(float(rows[i]["official_rre_deg"]) for i in group), 3)

        yield dict(overlap=label, pairs=len(group), no_quartiles=len(group & b),
                   gained=len(group & (a - b)), lost=len(group & (b - a)),
                   full=len(group & a), gaussreg_matched=len(group & c),
                   both=len(group & a & c), full_only=len(group & (a - c)),
                   gaussreg_only=len(group & (c - a)), median_rre_no_quartiles=rre(center),
                   median_rre_full=rre(full), reference_outside=len(group & outside),
                   success_outside=len(group & outside & a), success_inside=len((group - outside) & a),
                   success_both_scales_outside=len(group & outside & a & final_outside))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[2] / "reference")
    parser.add_argument("--branches", action="store_true", help="Report selected poses for Supplementary Table XI")
    args = parser.parse_args()
    results = list(analyze(args.root, args.branches))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(results)
