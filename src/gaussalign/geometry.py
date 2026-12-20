"""Sim(3) geometry and robust estimation utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Sim3:
    scale: float
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def identity(cls) -> "Sim3":
        return cls(1.0, np.eye(3), np.zeros(3))

    def apply(self, points: np.ndarray) -> np.ndarray:
        return self.scale * (points @ self.rotation.T) + self.translation

    def transform_covariances(self, covariances: np.ndarray) -> np.ndarray:
        return self.scale**2 * (self.rotation[None] @ covariances @ self.rotation.T[None])

    def inverse(self) -> "Sim3":
        rotation = self.rotation.T
        scale = 1.0 / self.scale
        translation = -scale * (rotation @ self.translation)
        return Sim3(scale, rotation, translation)

    def compose(self, other: "Sim3") -> "Sim3":
        return Sim3(
            self.scale * other.scale,
            self.rotation @ other.rotation,
            self.scale * (self.rotation @ other.translation) + self.translation,
        )

    def matrix(self) -> np.ndarray:
        matrix = np.eye(4)
        matrix[:3, :3] = self.scale * self.rotation
        matrix[:3, 3] = self.translation
        return matrix


def weighted_umeyama(source: np.ndarray, target: np.ndarray, weights=None, estimate_scale: bool = True) -> Sim3:
    source = np.asarray(source, np.float64)
    target = np.asarray(target, np.float64)
    if len(source) < 3 or source.shape != target.shape:
        raise ValueError("At least three paired 3D points are required")
    weights = np.ones(len(source), np.float64) if weights is None else np.asarray(weights, np.float64)
    weights = np.maximum(weights, 0)
    weights /= max(weights.sum(), 1e-12)
    mean_s = np.sum(source * weights[:, None], axis=0)
    mean_t = np.sum(target * weights[:, None], axis=0)
    xs = source - mean_s
    xt = target - mean_t
    covariance = (xt * weights[:, None]).T @ xs
    u, singular, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    correction[-1, -1] = np.sign(np.linalg.det(u @ vt))
    rotation = u @ correction @ vt
    if estimate_scale:
        variance = np.sum(weights * np.sum(xs**2, axis=1))
        scale = float(np.sum(singular * np.diag(correction)) / max(variance, 1e-12))
    else:
        scale = 1.0
    translation = mean_t - scale * (rotation @ mean_s)
    return Sim3(scale, rotation, translation)


def registration_errors(estimate: Sim3, truth: Sim3, scene_extent: float = 1.0) -> dict[str, float]:
    delta = estimate.rotation @ truth.rotation.T
    cosine = np.clip((np.trace(delta) - 1) / 2, -1, 1)
    rotation_deg = float(np.degrees(np.arccos(cosine)))
    translation = float(np.linalg.norm(estimate.translation - truth.translation) / max(scene_extent, 1e-12))
    scale_percent = float(abs(estimate.scale / truth.scale - 1.0) * 100)
    return {"rre_deg": rotation_deg, "rte": translation, "rse_percent": scale_percent}


def random_rotation(rng: np.random.Generator, max_angle_deg: float = 180.0) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    angle = rng.uniform(-np.radians(max_angle_deg), np.radians(max_angle_deg))
    x, y, z = axis
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
