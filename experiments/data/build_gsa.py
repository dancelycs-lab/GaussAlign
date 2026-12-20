#!/usr/bin/env python3
"""Build the frozen same-object GSA/Objaverse development benchmark.

The GSA release stores two independently optimized 3DGS maps per object and a
world-frame transform for each view block.  With block 1 as source and block 0
as target, the source-to-target transform is T_0 @ inv(T_1).  Ground truth is
used only while serializing evaluation pairs; registration reads PLY fields.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from gaussalign.geometry import Sim3
from gaussalign.io import GaussianCloud, load_gaussian_ply, save_pair


PLY_SUFFIX = Path("point_cloud/iteration_7000/point_cloud.ply")


def stable_seed(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little")


def sample_cloud(cloud: GaussianCloud, count: int, seed: int) -> GaussianCloud:
    valid = np.isfinite(cloud.means).all(axis=1) & (cloud.opacities > 0.5)
    indices = np.flatnonzero(valid)
    points = cloud.means[indices]
    # Remove only gross optimizer outliers; retain view-dependent boundary
    # Gaussians because partial overlap is part of the development challenge.
    keep = np.ones(len(indices), dtype=bool)
    for axis in range(3):
        low, high = np.percentile(points[:, axis], [1, 99])
        keep &= (points[:, axis] >= low) & (points[:, axis] <= high)
    indices = indices[keep]
    rng = np.random.default_rng(seed)
    if len(indices) > count:
        indices = rng.choice(indices, count, replace=False)
    sampled = cloud.subset(np.sort(indices))
    sampled.origin_ids = None
    return sampled


def matrix_to_sim3(matrix: np.ndarray) -> Sim3:
    linear = np.asarray(matrix[:3, :3], dtype=np.float64)
    scale = float(np.cbrt(abs(np.linalg.det(linear))))
    rotation = linear / max(scale, 1e-12)
    u, _, vt = np.linalg.svd(rotation)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return Sim3(scale, rotation, np.asarray(matrix[:3, 3], dtype=np.float64))


def measured_overlap(source: GaussianCloud, target: GaussianCloud, truth: Sim3, extent: float) -> float:
    transformed = truth.apply(source.means)
    radius = 0.02 * max(extent, 1e-8)
    forward = cKDTree(target.means).query(transformed, workers=-1)[0]
    reverse = cKDTree(transformed).query(target.means, workers=-1)[0]
    return float(min(np.mean(forward < radius), np.mean(reverse < radius)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True,
                        help="Extracted directory containing objaverse/data and objaverse/models")
    parser.add_argument("--out", type=Path, default=Path("data/gsa"))
    parser.add_argument("--max-points", type=int, default=4500)
    args = parser.parse_args()

    root = args.root / "objaverse" if (args.root / "objaverse").is_dir() else args.root
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for gt_path in sorted((root / "data").glob("*/world_frame_transforms.json")):
        object_name = gt_path.parent.name
        target_path = root / "models" / f"{object_name}_block0" / PLY_SUFFIX
        source_path = root / "models" / f"{object_name}_block1" / PLY_SUFFIX
        if not target_path.is_file() or not source_path.is_file():
            print(f"skip {object_name}: missing one trained block")
            continue

        frames = json.loads(gt_path.read_text())
        target_world = np.asarray(frames["0"][0], dtype=np.float64)
        source_world = np.asarray(frames["1"][0], dtype=np.float64)
        truth = matrix_to_sim3(target_world @ np.linalg.inv(source_world))
        seed = stable_seed(object_name)
        source = sample_cloud(load_gaussian_ply(source_path), args.max_points, seed)
        target = sample_cloud(load_gaussian_ply(target_path), args.max_points, seed ^ 0xA5A5A5A5)
        extent = float(np.linalg.norm(
            np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0)
        ))
        transformed = truth.apply(source.means)
        gt_residual = float(np.median(cKDTree(target.means).query(transformed, workers=-1)[0]))
        overlap = measured_overlap(source, target, truth, extent)
        name = f"gsa_objaverse_{object_name}"
        metadata = {
            "scene": object_name,
            "dataset": "GSA-Objaverse",
            "split": "transfer_development",
            "seed": seed,
            "requested_overlap": overlap,
            "measured_overlap": overlap,
            "source_points": len(source),
            "target_points": len(target),
            "scene_extent": extent,
            "independent_optimizations": True,
            "same_object_disjoint_view_blocks": True,
            "ground_truth_source": "GSA world_frame_transforms.json: T0 @ inv(T1)",
            "gt_scale": truth.scale,
            "gt_median_nn_residual": gt_residual,
            "gt_normalized_median_nn_residual": gt_residual / max(extent, 1e-8),
        }
        save_pair(args.out / f"{name}.npz", source, target, truth, metadata)
        manifest.append({"pair": name, **metadata})
        print(f"wrote {name}: overlap={overlap:.3f}, GT residual={gt_residual / extent:.5f}")

    frozen = {
        "protocol": "gsa_objaverse_same_object_development_v1",
        "frozen_on": str(date.today()),
        "source_block": 1,
        "target_block": 0,
        "transform_convention": "T_target_world @ inverse(T_source_world)",
        "max_points_per_map": args.max_points,
        "registration_inputs": ["means", "covariances", "DC color", "opacity", "scales"],
        "forbidden_registration_inputs": ["images", "cameras", "object names", "ground truth"],
        "pairs": manifest,
    }
    (args.out / "manifest.json").write_text(json.dumps(frozen, indent=2) + "\n")
    print(f"complete frozen development pairs: {len(manifest)}")


if __name__ == "__main__":
    main()
