#!/usr/bin/env python3
"""Build frozen GaussAlign pairs from the official 82-scene ScanNet-GSReg test."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from gaussalign.geometry import Sim3
from gaussalign.io import GaussianCloud, load_gaussian_ply, save_pair


PLY_SUFFIX = Path("output/point_cloud/iteration_10000/point_cloud.ply")


def sim3_from_matrix(matrix: np.ndarray) -> Sim3:
    matrix = np.asarray(matrix, np.float64)
    scale = float(np.sqrt(np.trace(matrix[:3, :3] @ matrix[:3, :3].T) / 3.0))
    rotation = matrix[:3, :3] / scale
    u, _, vt = np.linalg.svd(rotation)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return Sim3(scale, rotation, matrix[:3, 3].copy())


def transform_cloud(cloud: GaussianCloud, transform: Sim3) -> GaussianCloud:
    return GaussianCloud(
        means=transform.apply(cloud.means).astype(np.float32),
        covariances=transform.transform_covariances(cloud.covariances).astype(np.float32),
        colors=cloud.colors,
        opacities=cloud.opacities,
        scales=(cloud.scales * transform.scale).astype(np.float32),
        origin_ids=cloud.origin_ids,
    )


def sample_cloud(cloud: GaussianCloud, count: int, seed: int) -> GaussianCloud:
    valid = (cloud.opacities > 0.7) & np.isfinite(cloud.means).all(axis=1)
    indices = np.flatnonzero(valid)
    points = cloud.means[indices]
    if len(points) < 100:
        raise ValueError(f"only {len(points)} valid high-opacity Gaussians")
    for axis in range(3):
        low, high = np.percentile(points[:, axis], [5, 95])
        mask = (points[:, axis] > low) & (points[:, axis] < high)
        indices = indices[mask]
        points = cloud.means[indices]
    rng = np.random.default_rng(seed)
    if len(indices) > count:
        indices = rng.choice(indices, count, replace=False)
    sampled = cloud.subset(np.sort(indices))
    sampled.origin_ids = None
    return sampled


def measured_overlap(source: GaussianCloud, target: GaussianCloud, truth: Sim3, extent: float) -> float:
    transformed = truth.apply(source.means)
    radius = 0.02 * max(extent, 1e-8)
    source_distance = cKDTree(target.means).query(transformed, k=1, workers=-1)[0]
    target_distance = cKDTree(transformed).query(target.means, k=1, workers=-1)[0]
    return float(min(np.mean(source_distance < radius), np.mean(target_distance < radius)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-points", type=int, default=4500)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    transformations_path = args.root / "test_transformations.npz"
    payload = np.load(transformations_path, allow_pickle=True)["transformations"].item()
    reference = payload["ref_transformations_list"]
    source = payload["src_transformations_list"]
    ground_truth = payload["gt_transformations_list"]
    scenes = sorted(ground_truth)
    if len(scenes) != 82:
        raise SystemExit(f"expected 82 official test transforms, found {len(scenes)}")
    if args.limit:
        scenes = scenes[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    records = []
    for index, scene in enumerate(scenes, 1):
        scene_root = args.root / "test" / scene
        target_ply = scene_root / "A" / PLY_SUFFIX
        source_ply = scene_root / "B" / PLY_SUFFIX
        if not target_ply.is_file() or not source_ply.is_file():
            raise FileNotFoundError(f"missing official A/B PLY for {scene}")
        ref_transform = sim3_from_matrix(reference[scene])
        src_transform = sim3_from_matrix(source[scene])
        truth = sim3_from_matrix(ground_truth[scene])
        derived_truth = ref_transform.compose(src_transform.inverse())
        algebra_error = float(np.max(np.abs(derived_truth.matrix() - truth.matrix())))
        if algebra_error > 2e-5:
            raise ValueError(f"official transform inconsistency for {scene}: {algebra_error}")

        target_full = load_gaussian_ply(target_ply)
        source_full = load_gaussian_ply(source_ply)
        target_count, source_count = len(target_full), len(source_full)
        target_full = transform_cloud(target_full, ref_transform)
        source_full = transform_cloud(source_full, src_transform)
        seed = int.from_bytes(hashlib.sha256(scene.encode()).digest()[:4], "little")
        target_sample = sample_cloud(target_full, args.max_points, seed ^ 0xA5A5A5A5)
        source_sample = sample_cloud(source_full, args.max_points, seed)
        extent = float(np.linalg.norm(
            np.percentile(target_sample.means, 95, axis=0) - np.percentile(target_sample.means, 5, axis=0)
        ))
        overlap = measured_overlap(source_sample, target_sample, truth, extent)
        # exFAT volumes mounted by macOS can expose AppleDouble ``._*``
        # sidecars.  Keep only actual image files in the benchmark metadata.
        image_suffixes = {".jpg", ".jpeg", ".png"}
        target_images = sorted(
            path for path in (scene_root / "A" / "images").glob("*")
            if not path.name.startswith("._") and path.suffix.lower() in image_suffixes
        )
        source_images = sorted(
            path for path in (scene_root / "B" / "images").glob("*")
            if not path.name.startswith("._") and path.suffix.lower() in image_suffixes
        )
        metadata = {
            "scene": scene,
            "split": "test",
            "seed": seed,
            "requested_overlap": overlap,
            "measured_overlap": overlap,
            "source_points": len(source_sample),
            "target_points": len(target_sample),
            "source_gaussians_full": source_count,
            "target_gaussians_full": target_count,
            "scene_extent": extent,
            "gt_scale": truth.scale,
            "ground_truth_source": "official_test_transformations.npz",
            "official_protocol": True,
            "held_out": True,
            "independent_optimizations": True,
            "sample_limit": args.max_points,
            "transform_algebra_error": algebra_error,
            "target_ply": str(target_ply),
            "source_ply": str(source_ply),
            "target_rgb": str(target_images[0]) if target_images else "",
            "source_rgb": str(source_images[0]) if source_images else "",
            "official_gt_matrix": np.asarray(ground_truth[scene]).tolist(),
            "official_ref_matrix": np.asarray(reference[scene]).tolist(),
            "official_src_matrix": np.asarray(source[scene]).tolist(),
        }
        pair_name = f"scannet_test_{scene}"
        save_pair(args.out / f"{pair_name}.npz", source_sample, target_sample, truth, metadata)
        records.append({"pair": pair_name, **metadata})
        print(
            f"[{index:02d}/{len(scenes)}] {scene}: full={target_count}/{source_count}, "
            f"sample={len(target_sample)}/{len(source_sample)}, overlap={overlap:.3f}, "
            f"scale={truth.scale:.3f}", flush=True,
        )

    manifest = {
        "schema_version": 1,
        "protocol": "official ScanNet-GSReg held-out test",
        "transformations": str(transformations_path),
        "pairs": len(records),
        "sample_limit": args.max_points,
        "records": records,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"official benchmark pairs: {len(records)}", flush=True)


if __name__ == "__main__":
    main()
