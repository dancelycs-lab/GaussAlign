"""Construction of controlled partial-overlap Gaussian registration pairs."""

from __future__ import annotations

import numpy as np

from .geometry import Sim3, random_rotation
from .io import GaussianCloud


def _jitter_cloud(cloud: GaussianCloud, rng, position_sigma: float, attribute_noise: float) -> GaussianCloud:
    means = cloud.means + rng.normal(0, position_sigma, cloud.means.shape)
    colors = np.clip(cloud.colors + rng.normal(0, attribute_noise, cloud.colors.shape), 0, 1)
    opacities = np.clip(cloud.opacities + rng.normal(0, attribute_noise * 0.5, len(cloud)), 0.01, 0.999)
    factors = np.exp(rng.normal(0, attribute_noise * 0.7, cloud.scales.shape))
    scales = cloud.scales * factors
    covariances = cloud.covariances * factors[:, :, None] * factors[:, None, :]
    return GaussianCloud(
        means.astype(np.float32), covariances.astype(np.float32), colors.astype(np.float32),
        opacities.astype(np.float32), scales.astype(np.float32),
        None if cloud.origin_ids is None else cloud.origin_ids.copy(),
    )


def _add_outliers(cloud: GaussianCloud, count: int, rng, bounds) -> GaussianCloud:
    if count <= 0:
        return cloud
    low, high = bounds
    means = rng.uniform(low, high, (count, 3)).astype(np.float32)
    base_scale = np.median(cloud.scales)
    scales = np.exp(rng.normal(np.log(base_scale), 0.6, (count, 3))).astype(np.float32)
    covariances = np.array([np.diag(s**2) for s in scales], np.float32)
    outliers = GaussianCloud(
        means, covariances, rng.random((count, 3), dtype=np.float32),
        rng.uniform(0.03, 0.6, count).astype(np.float32), scales,
        np.full(count, -1, dtype=np.int64),
    )
    return GaussianCloud(
        np.concatenate([cloud.means, outliers.means]),
        np.concatenate([cloud.covariances, outliers.covariances]),
        np.concatenate([cloud.colors, outliers.colors]),
        np.concatenate([cloud.opacities, outliers.opacities]),
        np.concatenate([cloud.scales, outliers.scales]),
        None if cloud.origin_ids is None else np.concatenate([cloud.origin_ids, outliers.origin_ids]),
    )


def make_pair(
    cloud: GaussianCloud,
    seed: int,
    overlap: float = 0.5,
    max_points: int = 4500,
    outlier_ratio: float = 0.08,
    position_noise_ratio: float = 0.08,
    attribute_noise: float = 0.025,
    max_rotation_deg: float = 180.0,
    scale_range=(0.7, 1.45),
) -> tuple[GaussianCloud, GaussianCloud, Sim3, dict]:
    rng = np.random.default_rng(seed)
    valid = (cloud.opacities > 0.08) & np.isfinite(cloud.means).all(axis=1)
    filtered = cloud.subset(np.flatnonzero(valid))
    center = np.median(filtered.means, axis=0)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    projection = (filtered.means - center) @ axis
    p = (1.0 - overlap) / (2.0 - overlap)
    low, high = np.quantile(projection, [p, 1 - p])
    source_ids = np.flatnonzero(projection >= low)
    target_ids = np.flatnonzero(projection <= high)
    if len(source_ids) > max_points:
        source_ids = rng.choice(source_ids, max_points, replace=False)
    if len(target_ids) > max_points:
        target_ids = rng.choice(target_ids, max_points, replace=False)
    source_world = filtered.subset(source_ids)
    target = filtered.subset(target_ids)

    extent = float(np.linalg.norm(np.percentile(filtered.means, 95, axis=0) - np.percentile(filtered.means, 5, axis=0)))
    median_scale = float(np.median(filtered.scales))
    target = _jitter_cloud(target, rng, position_noise_ratio * median_scale, attribute_noise)

    rotation = random_rotation(rng, max_rotation_deg)
    scale = float(rng.uniform(*scale_range))
    translation = rng.uniform(-0.35 * extent, 0.35 * extent, 3)
    truth = Sim3(scale, rotation, translation)
    inverse = truth.inverse()
    source_means = inverse.apply(source_world.means)
    source_covariances = inverse.transform_covariances(source_world.covariances)
    source_scales = source_world.scales / scale
    source = GaussianCloud(
        source_means.astype(np.float32), source_covariances.astype(np.float32),
        source_world.colors.copy(), source_world.opacities.copy(), source_scales.astype(np.float32),
        None if source_world.origin_ids is None else source_world.origin_ids.copy(),
    )
    source = _jitter_cloud(source, rng, position_noise_ratio * median_scale / scale, attribute_noise)

    bounds_target = (np.min(target.means, axis=0) - 0.2 * extent, np.max(target.means, axis=0) + 0.2 * extent)
    bounds_source = (np.min(source.means, axis=0) - 0.2 * extent / scale, np.max(source.means, axis=0) + 0.2 * extent / scale)
    source = _add_outliers(source, int(len(source) * outlier_ratio), rng, bounds_source)
    target = _add_outliers(target, int(len(target) * outlier_ratio), rng, bounds_target)
    metadata = {
        "seed": seed,
        "requested_overlap": overlap,
        "source_points": len(source),
        "target_points": len(target),
        "outlier_ratio": outlier_ratio,
        "position_noise_ratio": position_noise_ratio,
        "attribute_noise": attribute_noise,
        "scene_extent": extent,
    }
    return source, target, truth, metadata


def make_cross_model_pair(
    source_world: GaussianCloud,
    target_world: GaussianCloud,
    seed: int,
    overlap: float = 0.5,
    max_points: int = 4500,
    outlier_ratio: float = 0.05,
    max_rotation_deg: float = 180.0,
    scale_range=(0.7, 1.45),
) -> tuple[GaussianCloud, GaussianCloud, Sim3, dict]:
    """Build a pair from independently optimized 3DGS models.

    Unlike :func:`make_pair`, this function never creates shared points or
    audit IDs. The only known relation is the coordinate frame in which both
    submaps were trained.
    """
    rng = np.random.default_rng(seed)
    source_world = source_world.subset(np.flatnonzero(source_world.opacities > 0.08))
    target_world = target_world.subset(np.flatnonzero(target_world.opacities > 0.08))
    source_world.origin_ids = None
    target_world.origin_ids = None
    joint_center = np.median(np.concatenate([source_world.means, target_world.means]), axis=0)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    source_projection = (source_world.means - joint_center) @ axis
    target_projection = (target_world.means - joint_center) @ axis
    joint_projection = np.concatenate([source_projection, target_projection])
    p = (1.0 - overlap) / (2.0 - overlap)
    low, high = np.quantile(joint_projection, [p, 1 - p])
    source_ids = np.flatnonzero(source_projection >= low)
    target_ids = np.flatnonzero(target_projection <= high)
    if len(source_ids) > max_points:
        source_ids = rng.choice(source_ids, max_points, replace=False)
    if len(target_ids) > max_points:
        target_ids = rng.choice(target_ids, max_points, replace=False)
    source_world = source_world.subset(source_ids)
    target = target_world.subset(target_ids)

    all_means = np.concatenate([source_world.means, target.means])
    extent = float(np.linalg.norm(np.percentile(all_means, 95, axis=0) - np.percentile(all_means, 5, axis=0)))
    rotation = random_rotation(rng, max_rotation_deg)
    scale = float(rng.uniform(*scale_range))
    translation = rng.uniform(-0.35 * extent, 0.35 * extent, 3)
    truth = Sim3(scale, rotation, translation)
    inverse = truth.inverse()
    source = GaussianCloud(
        inverse.apply(source_world.means).astype(np.float32),
        inverse.transform_covariances(source_world.covariances).astype(np.float32),
        source_world.colors.copy(), source_world.opacities.copy(),
        (source_world.scales / scale).astype(np.float32), None,
    )
    source_bounds = (source.means.min(0) - 0.2 * extent / scale, source.means.max(0) + 0.2 * extent / scale)
    target_bounds = (target.means.min(0) - 0.2 * extent, target.means.max(0) + 0.2 * extent)
    source = _add_outliers(source, int(len(source) * outlier_ratio), rng, source_bounds)
    target = _add_outliers(target, int(len(target) * outlier_ratio), rng, target_bounds)
    return source, target, truth, {
        "seed": seed,
        "requested_overlap": overlap,
        "source_points": len(source),
        "target_points": len(target),
        "outlier_ratio": outlier_ratio,
        "scene_extent": extent,
        "independent_optimizations": True,
    }
