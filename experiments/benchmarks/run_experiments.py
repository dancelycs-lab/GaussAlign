#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from gaussalign.geometry import registration_errors
from gaussalign.io import load_pair
from gaussalign.registration import (
    register_fpfh_ransac,
    register_gaussian_aware,
    register_gaussian_aware_gravity,
    register_geometry_ransac,
    register_icp,
)


def run_method(name, source, target, seed):
    if name == "icp":
        return register_icp(source, target)
    if name == "geometry_ransac":
        return register_geometry_ransac(source, target, seed=seed)
    if name == "fpfh_ransac":
        return register_fpfh_ransac(source, target, seed=seed)
    if name == "ours_gravity":
        return register_gaussian_aware_gravity(source, target, seed=seed)
    kwargs = {
        "ours_single_scale": {"multiscale_ensemble": False},
        "ours_no_color": {"use_color": False, "multiscale_ensemble": False},
        "ours_no_opacity": {"use_opacity": False, "multiscale_ensemble": False},
        "ours_no_covariance": {"use_covariance": False, "multiscale_ensemble": False},
        "ours_no_compatibility": {"use_compatibility": False, "multiscale_ensemble": False},
        "ours_no_hough": {"use_hough": False, "multiscale_ensemble": False},
        "ours_no_gaussian_refine": {"gaussian_refine": False, "multiscale_ensemble": False},
        "ours_four": {"high_coverage_threshold": 2.0, "include_single_candidate": False},
        "ours_ungated": {"high_coverage_threshold": 2.0},
        "ours": {},
    }[name]
    return register_gaussian_aware(source, target, seed=seed, **kwargs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--data", default="object_pairs/stress")
    parser.add_argument("--out", default="results")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    files = sorted(Path(args.data).glob("*.npz"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        parser.error(f"No NPZ pairs found in {args.data}")
    output = Path(args.out)
    if any((output / name).exists() for name in ("summary.json", "per_pair.csv")):
        parser.error(f"Results already exist in {output}")
    output.mkdir(parents=True, exist_ok=True)
    thresholds = config["evaluation"]
    rows = []
    for pair_index, path in enumerate(files):
        source, target, truth, metadata = load_pair(path)
        for method in config["methods"]:
            estimate, info = run_method(method, source, target, int(metadata["seed"]))
            errors = registration_errors(estimate, truth, float(metadata["scene_extent"]))
            success = (
                errors["rre_deg"] < thresholds["success_rotation_deg"]
                and errors["rte"] < thresholds["success_translation"]
                and errors["rse_percent"] < thresholds["success_scale_percent"]
            )
            row = {
                "pair": path.stem, "scene": metadata["scene"],
                "overlap": metadata["requested_overlap"], "seed": metadata["seed"],
                "method": method, **errors, "success": int(success), **info,
                "estimated_scale": float(estimate.scale),
                "estimated_rotation": json.dumps(np.asarray(estimate.rotation).tolist(), separators=(",", ":")),
                "estimated_translation": json.dumps(np.asarray(estimate.translation).tolist(), separators=(",", ":")),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "per_pair.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    summary = []
    for method in config["methods"]:
        subset = [r for r in rows if r["method"] == method]
        summary.append({
            "method": method,
            "pairs": len(subset),
            "success_rate": float(np.mean([r["success"] for r in subset])),
            "median_rre_deg": float(np.median([r["rre_deg"] for r in subset])),
            "median_rte": float(np.median([r["rte"] for r in subset])),
            "median_rse_percent": float(np.median([r["rse_percent"] for r in subset])),
            "mean_runtime_seconds": float(np.mean([r["runtime_seconds"] for r in subset])),
        })
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSUMMARY")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
