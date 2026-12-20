"""Registration baselines and the proposed Gaussian-aware pipeline."""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial import cKDTree

from .descriptors import build_descriptors, build_fpfh_descriptors, geometric_consistency_filter, mutual_matches
from .geometry import Sim3, weighted_umeyama
from .io import GaussianCloud
from .settings import Settings


def _ransac_sim3(source, target, source_ids, target_ids, rng, iterations=2500, threshold=0.04, weights=None, scale_limit=2.5):
    paired_s = source[source_ids]
    paired_t = target[target_ids]
    if len(paired_s) < 3:
        return Sim3.identity(), np.zeros(len(paired_s), dtype=bool)
    best_transform = Sim3.identity()
    best_inliers = np.zeros(len(paired_s), dtype=bool)
    best_score = -np.inf
    weights = np.ones(len(paired_s)) if weights is None else np.asarray(weights)
    for _ in range(iterations):
        sample = rng.choice(len(paired_s), 3, replace=False)
        try:
            transform = weighted_umeyama(paired_s[sample], paired_t[sample])
        except np.linalg.LinAlgError:
            continue
        if not (1 / scale_limit < transform.scale < scale_limit):
            continue
        residual = np.linalg.norm(transform.apply(paired_s) - paired_t, axis=1)
        inliers = residual < threshold
        score = float(np.sum(weights[inliers] * (1 - residual[inliers] / threshold)))
        if score > best_score:
            best_score, best_transform, best_inliers = score, transform, inliers
    if best_inliers.sum() >= 3:
        best_transform = weighted_umeyama(paired_s[best_inliers], paired_t[best_inliers], weights[best_inliers])
    return best_transform, best_inliers


def _fit_gravity_transform(source: np.ndarray, target: np.ndarray, weights=None) -> Sim3:
    """Fit yaw and XYZ translation with fixed unit scale and shared gravity."""
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if len(source) < 2 or source.shape != target.shape:
        raise ValueError("At least two paired 3D points are required")
    weights = np.ones(len(source), np.float64) if weights is None else np.asarray(weights, np.float64)
    weights = np.maximum(weights, 0)
    weights /= max(weights.sum(), 1e-12)
    source_center = np.sum(source * weights[:, None], axis=0)
    target_center = np.sum(target * weights[:, None], axis=0)
    source_xy = source[:, :2] - source_center[:2]
    target_xy = target[:, :2] - target_center[:2]
    cosine = np.sum(weights * np.sum(source_xy * target_xy, axis=1))
    sine = np.sum(weights * (source_xy[:, 0] * target_xy[:, 1] - source_xy[:, 1] * target_xy[:, 0]))
    yaw = np.arctan2(sine, cosine)
    rotation = np.array(
        [[np.cos(yaw), -np.sin(yaw), 0.0],
         [np.sin(yaw), np.cos(yaw), 0.0],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    translation = target_center - rotation @ source_center
    return Sim3(1.0, rotation, translation)


def _ransac_gravity(source, target, source_ids, target_ids, rng, iterations=5000, threshold=0.04, weights=None):
    paired_s = source[source_ids]
    paired_t = target[target_ids]
    if len(paired_s) < 2:
        return Sim3.identity(), np.zeros(len(paired_s), dtype=bool)
    weights = np.ones(len(paired_s)) if weights is None else np.asarray(weights)
    best_transform = Sim3.identity()
    best_inliers = np.zeros(len(paired_s), dtype=bool)
    best_score = -np.inf
    for _ in range(iterations):
        sample = rng.choice(len(paired_s), 2, replace=False)
        source_baseline = np.linalg.norm(paired_s[sample[1]] - paired_s[sample[0]])
        target_baseline = np.linalg.norm(paired_t[sample[1]] - paired_t[sample[0]])
        if source_baseline < 1e-8 or abs(target_baseline / source_baseline - 1.0) > 0.12:
            continue
        transform = _fit_gravity_transform(paired_s[sample], paired_t[sample])
        residual = np.linalg.norm(transform.apply(paired_s) - paired_t, axis=1)
        inliers = residual < threshold
        score = float(np.sum(weights[inliers] * (1 - residual[inliers] / threshold)))
        if score > best_score:
            best_score, best_transform, best_inliers = score, transform, inliers
    if best_inliers.sum() >= 2:
        best_transform = _fit_gravity_transform(
            paired_s[best_inliers], paired_t[best_inliers], weights[best_inliers]
        )
    return best_transform, best_inliers


def _refine_scale_translation(
    source: GaussianCloud,
    target: GaussianCloud,
    source_ids: np.ndarray,
    target_ids: np.ndarray,
    rotation: np.ndarray,
    confidence: np.ndarray,
    settings: Settings = Settings(),
):
    """Hough-vote for scale and translation while holding rotation fixed."""
    source_extent = np.linalg.norm(np.percentile(source.means, 95, axis=0) - np.percentile(source.means, 5, axis=0))
    target_extent = np.linalg.norm(np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0))
    center_scale = target_extent / max(source_extent, 1e-12)
    rotated = source.means[source_ids] @ rotation.T
    target_points = target.means[target_ids]
    radius = 0.025 * target_extent
    best_support = -np.inf
    best = None
    for scale in center_scale * np.exp(np.linspace(-settings.vote_width, settings.vote_width, settings.vote_steps)):
        votes = target_points - scale * rotated
        vote_tree = cKDTree(votes)
        neighborhoods = vote_tree.query_ball_point(votes, radius)
        supports = np.asarray([confidence[ids].sum() for ids in neighborhoods])
        center_id = int(np.argmax(supports))
        ids = np.asarray(neighborhoods[center_id], dtype=np.int64)
        if supports[center_id] > best_support and len(ids) >= 3:
            weights = confidence[ids]
            translation = np.average(votes[ids], axis=0, weights=weights)
            best_support = float(supports[center_id])
            best = Sim3(float(scale), rotation, translation)
    return best if best is not None else Sim3(center_scale, rotation, np.median(target_points - center_scale * rotated, axis=0))


def _robust_refine(
    source: GaussianCloud,
    target: GaussianCloud,
    initial: Sim3,
    gaussian_aware: bool,
    iterations=20,
    symmetric: bool = False,
    trim_quantile: float | None = None,
):
    transform = initial
    target_tree = cKDTree(target.means)
    extent = np.linalg.norm(np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0))
    max_distance = 0.08 * extent
    for _ in range(iterations):
        transformed = transform.apply(source.means)
        distances, ids = target_tree.query(transformed, workers=1)
        source_indices = np.arange(len(source))
        target_indices = ids
        pair_distances = distances
        if symmetric:
            reverse_distances, reverse_source_ids = cKDTree(transformed).query(target.means, workers=1)
            source_indices = np.concatenate([source_indices, reverse_source_ids])
            target_indices = np.concatenate([target_indices, np.arange(len(target))])
            pair_distances = np.concatenate([pair_distances, reverse_distances])
        quantile = trim_quantile if trim_quantile is not None else (0.55 if symmetric else 0.65)
        cutoff = min(max_distance, np.quantile(pair_distances, quantile))
        keep = pair_distances < max(cutoff, 1e-8)
        if keep.sum() < 6:
            break
        source_keep = source_indices[keep]
        target_keep = target_indices[keep]
        residual_weight = 1.0 / (1.0 + (pair_distances[keep] / max(cutoff * 0.5, 1e-8)) ** 2)
        weights = residual_weight
        if gaussian_aware:
            color_delta = np.linalg.norm(source.colors[source_keep] - target.colors[target_keep], axis=1)
            source_eigs = np.linalg.eigvalsh(source.covariances[source_keep])
            target_eigs = np.linalg.eigvalsh(target.covariances[target_keep])
            source_shape = np.log(np.maximum(source_eigs, 1e-12)); source_shape -= source_shape.mean(1, keepdims=True)
            target_shape = np.log(np.maximum(target_eigs, 1e-12)); target_shape -= target_shape.mean(1, keepdims=True)
            shape_delta = np.linalg.norm(source_shape - target_shape, axis=1)
            opacity_delta = np.abs(source.opacities[source_keep] - target.opacities[target_keep])
            attribute_weight = np.exp(-4 * color_delta**2 - 1.5 * shape_delta**2 - opacity_delta**2)
            uncertainty = np.trace(
                transform.transform_covariances(source.covariances[source_keep]), axis1=1, axis2=2
            )
            uncertainty += np.trace(target.covariances[target_keep], axis1=1, axis2=2)
            uncertainty /= max(np.median(uncertainty), 1e-12)
            weights *= attribute_weight / np.sqrt(np.maximum(uncertainty, 0.1))
        update = weighted_umeyama(source.means[source_keep], target.means[target_keep], weights)
        if abs(update.scale - transform.scale) < 1e-6 and np.linalg.norm(update.translation - transform.translation) < 1e-6:
            transform = update
            break
        transform = update
    return transform


def _robust_refine_gravity(
    source: GaussianCloud,
    target: GaussianCloud,
    initial: Sim3,
    gaussian_aware: bool = True,
    iterations: int = 20,
    trim_quantile: float = 0.30,
):
    """Bidirectional trimmed refinement constrained to yaw and translation."""
    transform = initial
    target_tree = cKDTree(target.means)
    extent = np.linalg.norm(np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0))
    max_distance = 0.08 * extent
    for _ in range(iterations):
        transformed = transform.apply(source.means)
        distances, target_ids = target_tree.query(transformed, workers=1)
        reverse_distances, reverse_source_ids = cKDTree(transformed).query(target.means, workers=1)
        source_ids = np.concatenate([np.arange(len(source)), reverse_source_ids])
        target_ids = np.concatenate([target_ids, np.arange(len(target))])
        pair_distances = np.concatenate([distances, reverse_distances])
        cutoff = min(max_distance, np.quantile(pair_distances, trim_quantile))
        keep = pair_distances < max(cutoff, 1e-8)
        if keep.sum() < 6:
            break
        source_keep = source_ids[keep]
        target_keep = target_ids[keep]
        weights = 1.0 / (1.0 + (pair_distances[keep] / max(cutoff * 0.5, 1e-8)) ** 2)
        if gaussian_aware:
            color_delta = np.linalg.norm(source.colors[source_keep] - target.colors[target_keep], axis=1)
            source_eigs = np.linalg.eigvalsh(source.covariances[source_keep])
            target_eigs = np.linalg.eigvalsh(target.covariances[target_keep])
            source_shape = np.log(np.maximum(source_eigs, 1e-12)); source_shape -= source_shape.mean(1, keepdims=True)
            target_shape = np.log(np.maximum(target_eigs, 1e-12)); target_shape -= target_shape.mean(1, keepdims=True)
            shape_delta = np.linalg.norm(source_shape - target_shape, axis=1)
            opacity_delta = np.abs(source.opacities[source_keep] - target.opacities[target_keep])
            weights *= np.exp(-4 * color_delta**2 - 1.5 * shape_delta**2 - opacity_delta**2)
        update = _fit_gravity_transform(source.means[source_keep], target.means[target_keep], weights)
        if (
            np.linalg.norm(update.rotation - transform.rotation) < 1e-7
            and np.linalg.norm(update.translation - transform.translation) < 1e-6
        ):
            transform = update
            break
        transform = update
    return transform


def register_icp(source: GaussianCloud, target: GaussianCloud, **kwargs):
    started = time.perf_counter()
    estimate = _robust_refine(source, target, Sim3.identity(), gaussian_aware=False, iterations=40)
    return estimate, {"runtime_seconds": time.perf_counter() - started, "matches": 0, "inliers": 0}


def _hypothesis_score(
    source: GaussianCloud,
    target: GaussianCloud,
    transform: Sim3,
    trim_quantile: float = 0.30,
):
    """Score a Sim(3) hypothesis without ground truth or known correspondences.

    The score is a symmetric, trimmed Chamfer residual normalized by target
    extent.  A weak scale-prior term prevents a small-scale hypothesis from
    winning merely by collapsing into a locally dense region; coverage is used
    only as a small tie breaker.  Lower is better.
    """
    transformed = transform.apply(source.means)
    extent = np.linalg.norm(
        np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0)
    )
    extent = max(float(extent), 1e-12)
    forward = cKDTree(target.means).query(transformed, workers=1)[0]
    reverse = cKDTree(transformed).query(target.means, workers=1)[0]
    forward_trim = forward[forward <= np.quantile(forward, trim_quantile)]
    reverse_trim = reverse[reverse <= np.quantile(reverse, trim_quantile)]
    spatial = 0.5 * (float(np.mean(forward_trim)) + float(np.mean(reverse_trim))) / extent
    coverage = 0.5 * (
        float(np.mean(forward < 0.03 * extent)) + float(np.mean(reverse < 0.03 * extent))
    )
    source_extent = np.linalg.norm(
        np.percentile(source.means, 95, axis=0) - np.percentile(source.means, 5, axis=0)
    )
    scale_prior = extent / max(float(source_extent), 1e-12)
    scale_penalty = abs(float(np.log(max(transform.scale, 1e-12) / scale_prior)))
    score = spatial + 0.002 * scale_penalty - 0.001 * coverage
    return float(score), {
        "verification_spatial": spatial,
        "verification_coverage": coverage,
        "verification_scale_penalty": scale_penalty,
    }


def _select_gaussalign_hypothesis(scored, high_coverage_threshold: float = 0.75):
    """Select a candidate using registration-time evidence only.

    At high bidirectional coverage the compact ``single_gaussian`` branch is the
    stable reference estimate; at lower coverage the minimum-score candidate
    bank handles partial indoor maps.  The frozen threshold uses neither
    correspondence labels nor ground truth.
    """
    best = min(scored, key=lambda item: item[0])
    if best[4]["verification_coverage"] >= high_coverage_threshold:
        return next(item for item in scored if item[1] == "single_gaussian"), "high_coverage_single"
    return best, "low_coverage_bank"


def _feature_registration(
    source, target, seed, use_color, use_opacity, use_covariance,
    gaussian_refine, ransac_iterations=2500, descriptor_kind="gaussian",
    use_compatibility=True, use_hough=True, descriptor_k=16,
    covariance_weight=1.4,
    symmetric_refine=False,
    refine_trim_quantile=None, settings=Settings(), external_descriptors=None,
):
    started = time.perf_counter()
    stage_started = started
    if external_descriptors is not None:
        source_desc, target_desc = external_descriptors
    elif descriptor_kind == "fpfh":
        source_desc, target_desc = build_fpfh_descriptors(source, target)
    else:
        source_desc, target_desc = build_descriptors(
            source, target, use_color=use_color, use_opacity=use_opacity,
            use_covariance=use_covariance, covariance_weight=covariance_weight,
            k=descriptor_k, rgb_weight=settings.rgb, patch_attributes=settings.patch_attributes,
        )
    descriptor_seconds = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    if external_descriptors is None:
        source_ids, target_ids, feature_score = mutual_matches(source_desc, target_desc, settings.cap, settings.fallback)
    else:
        si, ti = [np.flatnonzero(np.isfinite(d).all(1) & (np.linalg.norm(d,axis=1)>0))
                  for d in (source_desc, target_desc)]
        if min(len(si),len(ti)) < 3:
            raise ValueError("Too few valid descriptors")
        a, b, feature_score = mutual_matches(source_desc[si],target_desc[ti],settings.cap,settings.fallback)
        source_ids, target_ids = si[a], ti[b]
    raw_matches = len(source_ids)
    if use_compatibility:
        source_ids, target_ids, feature_score, scale_prior = geometric_consistency_filter(
            source, target, source_ids, target_ids, feature_score, settings=settings
        )
    else:
        source_extent = np.linalg.norm(
            np.percentile(source.means, 95, axis=0) - np.percentile(source.means, 5, axis=0)
        )
        target_extent = np.linalg.norm(
            np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0)
        )
        scale_prior = target_extent / max(source_extent, 1e-12)
    matching_seconds = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    extent = np.linalg.norm(np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0))
    confidence = np.exp(-feature_score / max(np.median(feature_score), 1e-8))
    estimate, inliers = _ransac_sim3(
        source.means, target.means, source_ids, target_ids, np.random.default_rng(seed),
        iterations=ransac_iterations, threshold=settings.inlier * extent, weights=confidence, scale_limit=settings.scale_limit
    )
    # Independent 3DGS optimizations often split the same surface into
    # different Gaussian sizes. Re-estimate global scale from geometric vote
    # consensus rather than inheriting the three-point sample's scale.
    if use_hough:
        estimate = _refine_scale_translation(
            source, target, source_ids, target_ids, estimate.rotation, confidence, settings=settings
        )
    coarse_seconds = time.perf_counter() - stage_started

    stage_started = time.perf_counter()
    estimate = _robust_refine(
        source, target, estimate, gaussian_aware=gaussian_refine,
        symmetric=symmetric_refine,
        trim_quantile=refine_trim_quantile,
    )
    refinement_seconds = time.perf_counter() - stage_started
    return estimate, {
        "runtime_seconds": time.perf_counter() - started,
        "descriptor_seconds": descriptor_seconds,
        "matching_seconds": matching_seconds,
        "coarse_seconds": coarse_seconds,
        "refinement_seconds": refinement_seconds,
        "matches": int(len(source_ids)),
        "raw_matches": int(raw_matches),
        "scale_prior": float(scale_prior),
        "inliers": int(inliers.sum()),
    }


def register_geometry_ransac(source: GaussianCloud, target: GaussianCloud, seed=0, **kwargs):
    return _feature_registration(source, target, seed, False, False, False, False, **kwargs)


def register_fpfh_ransac(source: GaussianCloud, target: GaussianCloud, seed=0, **kwargs):
    return _feature_registration(
        source, target, seed, False, False, False, False,
        descriptor_kind="fpfh", **kwargs,
    )


def _gravity_feature_registration(
    source: GaussianCloud,
    target: GaussianCloud,
    seed: int,
    descriptor_kind: str = "gaussian",
    descriptor_k: int = 16,
    covariance_weight: float = 0.5,
    ransac_iterations: int = 5000,
):
    started = time.perf_counter()
    stage_started = started
    if descriptor_kind == "fpfh":
        source_desc, target_desc = build_fpfh_descriptors(source, target)
    else:
        source_desc, target_desc = build_descriptors(
            source, target, use_color=True, use_opacity=True,
            use_covariance=True, covariance_weight=covariance_weight,
            k=descriptor_k,
        )
    descriptor_seconds = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    source_ids, target_ids, feature_score = mutual_matches(source_desc, target_desc)
    raw_matches = len(source_ids)
    source_ids, target_ids, feature_score, scale_prior = geometric_consistency_filter(
        source, target, source_ids, target_ids, feature_score
    )
    matching_seconds = time.perf_counter() - stage_started
    extent = np.linalg.norm(np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0))
    confidence = np.exp(-feature_score / max(np.median(feature_score), 1e-8))
    stage_started = time.perf_counter()
    estimate, inliers = _ransac_gravity(
        source.means, target.means, source_ids, target_ids,
        np.random.default_rng(seed), iterations=ransac_iterations,
        threshold=0.035 * extent, weights=confidence,
    )
    coarse_seconds = time.perf_counter() - stage_started
    stage_started = time.perf_counter()
    estimate = _robust_refine_gravity(source, target, estimate)
    refinement_seconds = time.perf_counter() - stage_started
    return estimate, {
        "runtime_seconds": time.perf_counter() - started,
        "descriptor_seconds": descriptor_seconds,
        "matching_seconds": matching_seconds,
        "coarse_seconds": coarse_seconds,
        "refinement_seconds": refinement_seconds,
        "matches": int(len(source_ids)),
        "raw_matches": int(raw_matches),
        "scale_prior": float(scale_prior),
        "inliers": int(inliers.sum()),
    }


def register_gaussian_aware_gravity(source: GaussianCloud, target: GaussianCloud, seed=0):
    """Gaussian-aware 4-DoF registration for maps sharing a gravity axis."""
    started = time.perf_counter()
    branches = [
        ("gravity_gaussian_k16", "gaussian", 16, 0.0, 5000),
        ("gravity_gaussian_k24", "gaussian", 24, 0.5, 5000),
        ("gravity_fpfh", "fpfh", 16, 0.0, 5000),
    ]
    candidates = []
    for name, descriptor_kind, descriptor_k, covariance_weight, iterations in branches:
        estimate, info = _gravity_feature_registration(
            source, target, seed, descriptor_kind=descriptor_kind,
            descriptor_k=descriptor_k, covariance_weight=covariance_weight,
            ransac_iterations=iterations,
        )
        candidates.append((name, estimate, info))
    scored = []
    for name, estimate, info in candidates:
        score, verification = _hypothesis_score(source, target, estimate)
        scored.append((score, name, estimate, info, verification))
    score, name, estimate, info, verification = min(scored, key=lambda item: item[0])
    details = dict(info)
    details.update(verification)
    details.update({
        "runtime_seconds": time.perf_counter() - started,
        "selected_hypothesis": name,
        "verification_score": score,
        "hypothesis_scores": ";".join(f"{item[1]}={item[0]:.8f}" for item in scored),
    })
    return estimate, details


def register_gaussian_aware(
    source: GaussianCloud,
    target: GaussianCloud,
    seed=0,
    use_color=True,
    use_opacity=True,
    use_covariance=True,
    gaussian_refine=True,
    multiscale_ensemble=True,
    high_coverage_threshold=0.75,
    include_single_candidate=True,
    **kwargs,
):
    if not multiscale_ensemble:
        return _feature_registration(
            source, target, seed, use_color, use_opacity, use_covariance, gaussian_refine, **kwargs
        )

    started = time.perf_counter()
    candidates: list[tuple[str, Sim3, dict]] = []
    icp_transform, icp_info = register_icp(source, target)
    candidates.append(("local_icp", icp_transform, icp_info))

    # Preserve the original compact pipeline as an explicit reliability
    # candidate.  It is intentionally not the same as the covariance-free,
    # symmetrically refined k=16 branch below.
    if include_single_candidate:
        single_transform, single_info = _feature_registration(
            source,
            target,
            seed,
            use_color,
            use_opacity,
            use_covariance,
            gaussian_refine,
            **kwargs,
        )
        candidates.append(("single_gaussian", single_transform, single_info))

    elif high_coverage_threshold <= 1:
        raise ValueError("The coverage gate requires the single-branch candidate")

    # Shape covariance is useful when two maps preserve similar splat scales,
    # but can be unstable across independently optimized 3DGS maps.  We retain
    # both a covariance-free hypothesis and covariance-aware hypotheses at a
    # larger neighborhood scale, and choose by correspondence-free geometry.
    branches = [
        ("k16_geometry", 16, 0.0, 2500),
        ("k24_gaussian_2k", 24, 0.5, 2500),
        ("k24_gaussian_5k", 24, 0.5, 5000),
    ]
    for name, descriptor_k, covariance_weight, ransac_iterations in branches:
        estimate, info = _feature_registration(
            source,
            target,
            seed,
            use_color,
            use_opacity,
            use_covariance,
            gaussian_refine,
            descriptor_k=descriptor_k,
            covariance_weight=covariance_weight,
            ransac_iterations=ransac_iterations,
            symmetric_refine=True,
            refine_trim_quantile=0.30,
            **kwargs,
        )
        candidates.append((name, estimate, info))

    scored = []
    for name, estimate, info in candidates:
        score, verification = _hypothesis_score(source, target, estimate)
        scored.append((score, name, estimate, info, verification))
    (score, name, estimate, info, verification), selection_regime = _select_gaussalign_hypothesis(scored, high_coverage_threshold)
    details = dict(info)
    details.update(verification)
    details.update({
        "runtime_seconds": time.perf_counter() - started,
        "selected_hypothesis": name,
        "selection_regime": selection_regime,
        "high_coverage_threshold": high_coverage_threshold,
        "verification_score": score,
        "hypothesis_scores": ";".join(f"{item[1]}={item[0]:.8f}" for item in scored),
    })
    return estimate, details
