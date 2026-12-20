"""Rotation/translation/scale-invariant local and Gaussian descriptors."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .io import GaussianCloud
from .settings import Settings


def local_geometry(cloud: GaussianCloud, k: int = 16):
    points = np.asarray(cloud.means, np.float64)
    k = min(k, len(points))
    distances, indices = cKDTree(points).query(points, k=k, workers=1)
    neighborhoods = points[indices] - points[:, None, :]
    covariance = np.einsum("nki,nkj->nij", neighborhoods, neighborhoods) / max(k - 1, 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1e-12)
    eigenvalues /= eigenvalues.sum(axis=1, keepdims=True)
    l1, l2, l3 = eigenvalues[:, 2], eigenvalues[:, 1], eigenvalues[:, 0]
    shape = np.stack(
        [(l1 - l2) / l1, (l2 - l3) / l1, l3 / l1, np.cbrt(l1 * l2 * l3)], axis=1
    )
    ranks = np.unique(np.clip(np.array([1, 2, 4, 8, k - 1]), 0, k - 1))
    radial = distances[:, ranks] / np.maximum(distances[:, -1:], 1e-12)
    return np.concatenate([shape, radial], axis=1), eigenvectors, indices


def _neighbor_quantiles(values: np.ndarray, neighborhoods: np.ndarray) -> np.ndarray:
    gathered = values[neighborhoods]
    quantiles = np.quantile(gathered, [0.25, 0.5, 0.75], axis=1)
    return np.transpose(quantiles, (1, 0, 2)).reshape(len(values), -1)


def gaussian_attributes(cloud: GaussianCloud, local_frames: np.ndarray, neighborhoods: np.ndarray) -> dict[str, np.ndarray]:
    eigenvalues = np.linalg.eigvalsh(cloud.covariances.astype(np.float64))
    eigenvalues = np.maximum(eigenvalues, 1e-14)
    log_std = 0.5 * np.log(eigenvalues)
    shape = log_std - log_std.mean(axis=1, keepdims=True)
    color = cloud.colors.astype(np.float64)
    opacity = cloud.opacities[:, None].astype(np.float64)
    return {
        # Patch statistics survive 3DGS densification/splitting much better
        # than assuming a one-to-one correspondence between Gaussian centers.
        "color": np.concatenate([color, _neighbor_quantiles(color, neighborhoods)], axis=1),
        "opacity": np.concatenate([opacity, _neighbor_quantiles(opacity, neighborhoods)], axis=1),
        "covariance": np.concatenate([shape, _neighbor_quantiles(shape, neighborhoods)], axis=1),
    }


def standardize_pair(source: np.ndarray, target: np.ndarray):
    both = np.concatenate([source, target], axis=0)
    center = np.median(both, axis=0)
    scale = np.median(np.abs(both - center), axis=0)
    scale = np.maximum(scale, 1e-5)
    return (source - center) / scale, (target - center) / scale


def build_descriptors(
    source: GaussianCloud,
    target: GaussianCloud,
    use_color=True,
    use_opacity=True,
    use_covariance=True,
    covariance_weight: float = 1.4,
    k: int = 16,
    rgb_weight: float = 2.5,
    patch_attributes: bool = True,
):
    source_geo, source_frames, source_neighbors = local_geometry(source, k=k)
    target_geo, target_frames, target_neighbors = local_geometry(target, k=k)
    source_parts = []
    target_parts = []
    weights = []
    source_parts.append(source_geo)
    target_parts.append(target_geo)
    weights.extend([0.35] * source_geo.shape[1])
    s_attr = gaussian_attributes(source, source_frames, source_neighbors)
    t_attr = gaussian_attributes(target, target_frames, target_neighbors)
    if not patch_attributes:
        # Keep center channels only. Neighborhood geometry stays fixed.
        for values in (s_attr, t_attr):
            for key, width in [('color',3),('opacity',1),('covariance',3)]:
                values[key] = values[key][:,:width]
    if use_color:
        source_parts.append(s_attr["color"])
        target_parts.append(t_attr["color"])
        weights.extend([rgb_weight] * s_attr["color"].shape[1])
    if use_opacity:
        source_parts.append(s_attr["opacity"])
        target_parts.append(t_attr["opacity"])
        weights.extend([0.6] * s_attr["opacity"].shape[1])
    if use_covariance:
        source_parts.append(s_attr["covariance"])
        target_parts.append(t_attr["covariance"])
        weights.extend([covariance_weight] * s_attr["covariance"].shape[1])
    source_desc = np.concatenate(source_parts, axis=1)
    target_desc = np.concatenate(target_parts, axis=1)
    source_desc, target_desc = standardize_pair(source_desc, target_desc)
    weights = np.asarray(weights, dtype=np.float64)
    return source_desc * weights, target_desc * weights


def mutual_matches(source_desc: np.ndarray, target_desc: np.ndarray, max_matches: int = 500, fallback: int = 20):
    target_tree = cKDTree(target_desc)
    distances, target_ids = target_tree.query(source_desc, k=2, workers=1)
    source_ids_back = cKDTree(source_desc).query(target_desc, k=1, workers=1)[1]
    source_ids = np.arange(len(source_desc))
    mutual = source_ids_back[target_ids[:, 0]] == source_ids
    ratio = distances[:, 0] / np.maximum(distances[:, 1], 1e-12)
    keep = np.flatnonzero(mutual & (ratio < 0.90))
    if len(keep) < fallback:
        keep = np.argsort(distances[:, 0])[: min(max_matches, len(source_desc))]
    score = distances[keep, 0] + 0.2 * ratio[keep]
    order = np.argsort(score)[:max_matches]
    keep = keep[order]
    return keep, target_ids[keep, 0], score[order]


def fpfh_descriptor(cloud: GaussianCloud, k: int = 24) -> np.ndarray:
    """Compute the classical 33-bin FPFH descriptor with k-NN support."""
    points = cloud.means.astype(np.float64)
    k = min(k, len(points))
    distances, neighbors = cKDTree(points).query(points, k=k, workers=1)
    offsets = points[neighbors] - points[:, None, :]
    covariance = np.einsum("nki,nkj->nij", offsets, offsets) / max(k - 1, 1)
    _, eigenvectors = np.linalg.eigh(covariance)
    normals = eigenvectors[:, :, 0]
    center = np.median(points, axis=0)
    flip = np.einsum("ni,ni->n", normals, points - center) < 0
    normals[flip] *= -1

    spfh = np.zeros((len(points), 33), dtype=np.float64)
    for i in range(len(points)):
        js = neighbors[i, 1:]
        delta = points[js] - points[i]
        norm = np.linalg.norm(delta, axis=1)
        direction = delta / np.maximum(norm[:, None], 1e-12)
        ni = np.repeat(normals[i][None, :], len(js), axis=0)
        nj = normals[js].copy()
        swap = np.einsum("ni,ni->n", ni, direction) > np.einsum("ni,ni->n", nj, direction)
        old_ni = ni[swap].copy()
        ni[swap] = nj[swap]
        nj[swap] = old_ni
        direction[swap] *= -1
        u = ni
        v = np.cross(direction, u)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        w = np.cross(u, v)
        alpha = np.einsum("ni,ni->n", v, nj)
        phi = np.einsum("ni,ni->n", u, direction)
        theta = np.arctan2(np.einsum("ni,ni->n", w, nj), np.einsum("ni,ni->n", u, nj))
        for block, values, value_range in (
            (0, alpha, (-1, 1)), (11, phi, (-1, 1)), (22, theta, (-np.pi, np.pi))
        ):
            hist, _ = np.histogram(values, bins=11, range=value_range)
            spfh[i, block:block + 11] = hist / max(len(values), 1)

    inverse_distance = 1.0 / np.maximum(distances[:, 1:], 1e-12)
    aggregated = np.einsum("nk,nkd->nd", inverse_distance, spfh[neighbors[:, 1:]])
    aggregated /= np.maximum(inverse_distance.sum(axis=1, keepdims=True), 1e-12)
    descriptor = spfh + aggregated
    descriptor /= np.maximum(np.linalg.norm(descriptor, axis=1, keepdims=True), 1e-12)
    return descriptor


def build_fpfh_descriptors(source: GaussianCloud, target: GaussianCloud):
    return fpfh_descriptor(source), fpfh_descriptor(target)


def geometric_consistency_filter(
    source: GaussianCloud,
    target: GaussianCloud,
    source_ids: np.ndarray,
    target_ids: np.ndarray,
    feature_score: np.ndarray,
    max_matches: int = 160,
    log_tolerance: float = 0.10,
    settings: Settings = Settings(),
):
    """Retain matches supported by a common pairwise distance scale.

    Sim(3) preserves every distance ratio up to one global scale.  A true match
    therefore agrees with many other true matches, while an accidental match
    usually does not.  No pose or benchmark ID is used here.
    """
    if len(source_ids) <= 3:
        return source_ids, target_ids, feature_score, 1.0

    confidence = np.exp(-feature_score / max(np.median(feature_score), 1e-8))

    ps = source.means[source_ids].astype(np.float64)
    pt = target.means[target_ids].astype(np.float64)
    ds = np.linalg.norm(ps[:, None, :] - ps[None, :, :], axis=2)
    dt = np.linalg.norm(pt[:, None, :] - pt[None, :, :], axis=2)
    valid = (ds > 1e-8) & (dt > 1e-8)
    log_ratio = np.zeros_like(ds)
    log_ratio[valid] = np.log(dt[valid] / ds[valid])

    # Search the global scale that induces the strongest compatibility graph.
    # The extent ratio is only a broad center; the graph selects the hypothesis.
    source_extent = np.linalg.norm(np.percentile(source.means, 95, axis=0) - np.percentile(source.means, 5, axis=0))
    target_extent = np.linalg.norm(np.percentile(target.means, 95, axis=0) - np.percentile(target.means, 5, axis=0))
    extent_prior = target_extent / max(source_extent, 1e-12)
    hypotheses = np.log(extent_prior) + np.linspace(-settings.graph_width, settings.graph_width, settings.graph_steps)
    best_objective = -np.inf
    best_compatibility = None
    scale_prior = extent_prior
    for log_scale in hypotheses:
        candidate = valid & (np.abs(log_ratio - log_scale) < log_tolerance)
        degree = candidate @ confidence
        objective = np.sort(degree)[-min(20, len(degree)):].sum()
        if objective > best_objective:
            best_objective = objective
            best_compatibility = candidate
            scale_prior = float(np.exp(log_scale))
    compatibility = best_compatibility

    # Weight support by descriptor confidence and prefer mutually compatible
    # matches. Diagonal entries are invalid by construction.
    support = compatibility @ confidence
    order = np.argsort(-(support + 0.05 * confidence))[: min(max_matches, len(source_ids))]
    return source_ids[order], target_ids[order], feature_score[order], scale_prior
