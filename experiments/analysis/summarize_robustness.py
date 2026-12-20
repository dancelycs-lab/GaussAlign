"""Validate the six controlled sweeps and print the rows of Supplementary Table IV."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

LEVELS = {
    "outlier_ratio": (0, .1, .2, .3),
    "position_noise_ratio": (0, .08, .16, .24),
    "attribute_noise": (0, .025, .05, .10),
    "max_points": (1000, 2000, 3500, 5000),
    "descriptor_k": (8, 12, 16, 24, 32),
    "color_gain": (1, .8, .6, .4),
}
DEFAULTS = dict(zip(LEVELS, (.08, .08, .025, 3500, 16, 1)))
TRIALS = {(scene, seed) for scene in ("lego", "robot") for seed in (11, 23, 37, 51, 79)}


def read(path, method):
    data = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] != method:
                continue
            factor, level = row["factor"], float(row["level"])
            key = row["scene"], int(row["seed"])
            if level not in LEVELS.get(factor, ()) or key not in TRIALS:
                raise ValueError(f"Unknown trial {factor} {level} {key}")
            values = {k: float(row[k]) for k in LEVELS}
            if float(row["overlap"]) != .5 or values != {**DEFAULTS, factor: level}:
                raise ValueError(f"Unexpected setting {factor} {level} {key}")
            errors = tuple(float(row[k]) for k in ("rre_deg", "rte", "rse_percent"))
            seconds = float(row["runtime_seconds"])
            if not all(math.isfinite(v) and v >= 0 for v in (*errors, seconds)):
                raise ValueError(f"Invalid value in {key}")
            ok = int(all(v < bound for v, bound in zip(errors, (5, .05, 5))))
            if ok != int(row["success"]):
                raise ValueError(f"Inconsistent decision at {factor} {level} {key}")
            group = data[factor, level]
            if key in group:
                raise ValueError(f"Duplicate {factor} {level} {key}")
            group[key] = (ok, *errors, seconds)
    for factor, levels in LEVELS.items():
        for level in levels:
            if set(data[factor, level]) != TRIALS:
                raise ValueError(f"Incomplete {method} sweep for {factor} {level}")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--method", choices=("ours", "fpfh_ransac"), default="ours")
    parser.add_argument("--compare", type=Path, help="Count decision changes relative to this file")
    parser.add_argument("--timings", type=Path, help="Read serial wall times from a separate matched run")
    args = parser.parse_args()
    data = read(args.csv, args.method)
    ref = read(args.compare, args.method) if args.compare else None
    timing = read(args.timings, args.method) if args.timings else None
    print("factor,level,success_pct,RRE_deg,RTE,RSE_pct,mean_ms" +
          (",decision_changes" if ref else ""))
    for factor, levels in LEVELS.items():
        for level in levels:
            group = data[factor, level]
            ok, r, t, s, seconds = zip(*group.values())
            if timing:
                measured = timing[factor, level]
                if any(group[k][0] != measured[k][0] for k in group):
                    raise ValueError(f"Timing decisions differ for {factor} {level}")
                seconds = [measured[k][-1] for k in group]
            result = (f"{factor},{level},{100 * mean(ok):.0f},{median(r):.3f},"
                      f"{median(t):.5f},{median(s):.3f},{1000 * mean(seconds):.0f}")
            if ref:
                changes = sum(group[k][0] != ref[factor, level][k][0] for k in group)
                result += f",{changes}"
            print(result)


if __name__ == "__main__":
    main()
