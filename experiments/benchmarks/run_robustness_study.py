#!/usr/bin/env python3
"""Run controlled robustness and hyperparameter studies for the supplement."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from gaussalign.benchmark import make_pair
from gaussalign.geometry import registration_errors
from gaussalign.io import GaussianCloud, load_gaussian_ply
from gaussalign.registration import register_fpfh_ransac, register_gaussian_aware
from experiments.analysis.summarize_robustness import DEFAULTS, LEVELS, TRIALS


def shifted_source(source: GaussianCloud, gain: float) -> GaussianCloud:
    return GaussianCloud(
        source.means.copy(), source.covariances.copy(),
        np.clip(source.colors * gain, 0, 1).astype(np.float32),
        source.opacities.copy(), source.scales.copy(), source.origin_ids,
    )


@lru_cache(maxsize=2)
def load_scene(inputs, scene):
    directory = 'robot_scene' if scene == 'robot' else scene
    return load_gaussian_ply(inputs / directory / 'point_cloud.ply')


def evaluate(job):
    inputs, factor, level, setting, scene, seed, methods = job
    cloud = load_scene(inputs, scene)
    rows = []
    source, target, truth, metadata = make_pair(
        cloud,
        seed,
        overlap=float(setting["overlap"]),
        max_points=int(setting["max_points"]),
        outlier_ratio=float(setting["outlier_ratio"]),
        position_noise_ratio=float(setting["position_noise_ratio"]),
        attribute_noise=float(setting["attribute_noise"]),
        max_rotation_deg=180.0,
        scale_range=(0.7, 1.45),
    )
    source = shifted_source(source, float(setting["color_gain"]))
    for method in methods:
        if method == "ours":
            estimate, info = register_gaussian_aware(
                source, target, seed=seed, multiscale_ensemble=False,
                descriptor_k=int(setting["descriptor_k"])
            )
        elif method == "fpfh_ransac":
            estimate, info = register_fpfh_ransac(source, target, seed=seed)
        else:
            raise ValueError(f"unsupported method: {method}")
        errors = registration_errors(estimate, truth, float(metadata["scene_extent"]))
        success = int(
            errors["rre_deg"] < 5.0
            and errors["rte"] < 0.05
            and errors["rse_percent"] < 5.0
        )
        row = {
            "factor": factor,
            "level": level,
            "scene": scene,
            "seed": seed,
            "method": method,
            **setting,
            **errors,
            "success": success,
            "runtime_seconds": info["runtime_seconds"],
        }
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Parent of lego/ and robot_scene/")
    parser.add_argument("out", type=Path, help="New per-run CSV")
    parser.add_argument("--methods", nargs="+", choices=["ours", "fpfh_ransac"],
                        default=["ours", "fpfh_ransac"])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output file. Reference results must be preserved.")
    if args.workers < 1 or len(set(args.methods)) != len(args.methods):
        parser.error("Use positive workers and distinct methods.")
    jobs = [(args.inputs, factor, level, {"overlap": .5, **DEFAULTS, factor: level}, scene, seed, args.methods)
            for factor, levels in LEVELS.items() for level in levels
            for scene, seed in sorted(TRIALS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for batch in pool.map(evaluate, jobs) for row in batch]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} runs to {args.out}")


if __name__ == "__main__":
    main()
