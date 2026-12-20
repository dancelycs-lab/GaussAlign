"""Gaussian-aware registration of 3D Gaussian Splatting maps."""

from .geometry import Sim3, registration_errors, weighted_umeyama
from .io import GaussianCloud, load_gaussian_ply, transform_gaussian_ply
from .registration import register_fpfh_ransac, register_gaussian_aware, register_geometry_ransac, register_icp

__all__ = [
    "GaussianCloud",
    "Sim3",
    "load_gaussian_ply",
    "transform_gaussian_ply",
    "register_gaussian_aware",
    "register_fpfh_ransac",
    "register_geometry_ransac",
    "register_icp",
    "registration_errors",
    "weighted_umeyama",
]
